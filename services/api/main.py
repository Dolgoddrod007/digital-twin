import hashlib
import json
import logging
import re
from datetime import datetime, timedelta, timezone
from typing import Annotated

from fastapi import Depends, FastAPI, Header, HTTPException, Query, Request, Response
from pydantic import BaseModel, Field
from sqlalchemy import select, text
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from db.models import (
    ChatMessage,
    ClientOnboarding,
    TestTwinBinding,
    TestTwinTemplate,
    TwinProfile,
    WebAccount,
    WebChatOperation,
)
from services.api.web_auth import (
    AuthenticatedAccount,
    clear_session_cookies,
    clear_login_failures,
    get_authenticated_account,
    get_db,
    login_rate_limited,
    message_rate_limited,
    issue_session,
    registration_rate_limited,
    record_login_failure,
    require_csrf,
    hash_password,
    verify_password,
)
from services.core.decay import compute_state
from services.core.fading_policy import effective_config
from services.core.onboarding_service import (
    MAX_CONVERSATION_CHARACTERS,
    MAX_CONVERSATION_FILE_BYTES,
    QUESTIONS,
    _create_profile,
    _embedding,
    _question_block,
)
from services.core.test_twins import (
    TEST_TWINS,
    TestTwinResetConflict,
    is_test_user_allowed,
    reset_test_twin,
    select_test_twin,
)

logger = logging.getLogger(__name__)
WEB_CONSENT_VERSION = "web-consent-v1"
WEB_CONSENT_TEXT = (
    "Вы будете общаться с цифровым образом, созданным по профилю, а не с реальным "
    "человеком. Для ответов используются анкета и одобренная вами переписка (если "
    "загружена); эти данные сохраняются в базе проекта и обрабатываются. "
    "Сообщения веб-диалога также сохраняются и могут учитываться при формировании "
    "ответов, чтобы поддерживать контекст разговора. "
    "Ответы языковой модели могут содержать ошибки. "
    "Демо-профили Андрея, Михаила и Олега доступны всем зарегистрированным "
    "пользователям; для каждого аккаунта создается отдельная копия и история. "
    "Доступность каждого профиля в первой итерации ограничена семью сутками с момента "
    "его активации. Вы можете прекратить использование, выйдя из аккаунта. "
    "История диалогов не объединяется с созданными в клиентах Telegram или VK."
)
_BLOCK_TITLES = {
    0: "Общие сведения и контекст",
    1: "Манера общения и стиль речи",
    2: "Характер и реакции",
    3: "Мировоззрение и ценности",
    4: "Биография",
    5: "Границы диалога",
}
_TEST_NAMES = dict(TEST_TWINS)

app = FastAPI(title="Digital Twin Web API", debug=False)


@app.middleware("http")
async def set_security_headers(request: Request, call_next):
    response = await call_next(request)
    response.headers["Cache-Control"] = "no-store"
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["X-Frame-Options"] = "DENY"
    response.headers["Referrer-Policy"] = "no-referrer"
    return response


class LoginRequest(BaseModel):
    username: str = Field(min_length=3, max_length=64)
    password: str = Field(min_length=1, max_length=1024)


class RegistrationRequest(BaseModel):
    username: str = Field(min_length=3, max_length=64)
    password: str = Field(min_length=12, max_length=1024)


class ConsentRequest(BaseModel):
    version: str = Field(min_length=1, max_length=64)
    accepted: bool


class TestTwinSelectionRequest(BaseModel):
    key: str = Field(min_length=1, max_length=32)


class QuestionnaireAnswerRequest(BaseModel):
    field_id: str = Field(min_length=1, max_length=120)
    answer: str = Field(max_length=4000)


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=10_000)


def _web_user_key(account: WebAccount) -> str:
    return f"web:{account.id}"


def _get_onboarding(
    db: Session,
    account: WebAccount,
    *,
    create: bool = False,
) -> ClientOnboarding | None:
    user_key = _web_user_key(account)
    onboarding = db.get(ClientOnboarding, user_key)
    if onboarding is None and create:
        onboarding = ClientOnboarding(
            user_id=user_key,
            channel="web",
            status="new",
            step_index=0,
            answers_json="{}",
        )
        db.add(onboarding)
        db.flush()
    return onboarding


def _has_current_consent(onboarding: ClientOnboarding | None) -> bool:
    return bool(
        onboarding
        and onboarding.consent_signed_at
        and onboarding.consent_version == WEB_CONSENT_VERSION
    )


def _require_consent(account: WebAccount, db: Session) -> ClientOnboarding:
    onboarding = _get_onboarding(db, account)
    if not _has_current_consent(onboarding):
        raise HTTPException(
            status_code=403,
            detail={"code": "consent_required"},
        )
    return onboarding


def _owned_profile(
    db: Session,
    account: WebAccount,
    twin_id: int,
) -> TwinProfile:
    user_key = _web_user_key(account)
    owns_custom = db.execute(
        select(ClientOnboarding.twin_id).where(
            ClientOnboarding.user_id == user_key,
            ClientOnboarding.twin_id == twin_id,
            ClientOnboarding.status == "active",
        )
    ).scalar_one_or_none()
    owns_test = db.execute(
        select(TestTwinBinding.twin_id).where(
            TestTwinBinding.user_id == user_key,
            TestTwinBinding.twin_id == twin_id,
        )
    ).scalar_one_or_none()
    if not owns_custom and not owns_test:
        raise HTTPException(status_code=404, detail={"code": "twin_not_found"})
    if owns_test and not is_test_user_allowed(user_key):
        raise HTTPException(status_code=404, detail={"code": "twin_not_found"})
    twin = db.get(TwinProfile, twin_id)
    if twin is None or twin.status == "test_template":
        raise HTTPException(status_code=404, detail={"code": "twin_not_found"})
    return twin


def _twin_payload(twin: TwinProfile, kind: str) -> dict[str, object]:
    state = compute_state(twin.id)
    expires_at = None
    if twin.activated_at:
        max_days = 7.0
        if twin.fading_policy_json:
            policy = json.loads(twin.fading_policy_json)
            max_days = effective_config(policy).maximum_days
        expires_at = twin.activated_at + timedelta(days=max_days)
    return {
        "id": twin.id,
        "name": twin.name,
        "kind": kind,
        "state": state,
        "activated_at": twin.activated_at.isoformat() if twin.activated_at else None,
        "expires_at": expires_at.isoformat() if expires_at else None,
    }


def _answers(onboarding: ClientOnboarding) -> dict[str, str]:
    try:
        parsed = json.loads(onboarding.answers_json or "{}")
    except json.JSONDecodeError as error:
        logger.error("Stored onboarding answers are invalid JSON")
        raise HTTPException(
            status_code=500,
            detail={"code": "onboarding_data_invalid"},
        ) from error
    if not isinstance(parsed, dict):
        raise HTTPException(
            status_code=500,
            detail={"code": "onboarding_data_invalid"},
        )
    return {
        str(key): str(value)
        for key, value in parsed.items()
        if isinstance(key, str) and isinstance(value, str)
    }


def _questionnaire_payload(
    onboarding: ClientOnboarding | None,
) -> dict[str, object]:
    answers = _answers(onboarding) if onboarding else {}
    questions = []
    for index, question in enumerate(QUESTIONS):
        block_number, _ = _question_block(index)
        questions.append({
            "id": question["id"],
            "prompt": question["prompt"],
            "required": question["required"],
            "max_length": question["max_length"],
            "block": block_number,
            "block_title": _BLOCK_TITLES[block_number],
        })
    return {
        "questions": questions,
        "answers": answers,
        "step_index": min(
            onboarding.step_index if onboarding else 0,
            len(QUESTIONS),
        ),
        "status": onboarding.status if onboarding else "new",
        "has_unconfirmed_conversation": bool(
            onboarding
            and onboarding.conversation_text
            and not onboarding.conversation_approved
        ),
    }


def _activate_web_profile(
    db: Session,
    onboarding: ClientOnboarding,
) -> dict[str, object]:
    if onboarding.twin_id is not None:
        raise HTTPException(
            status_code=409,
            detail={"code": "profile_already_created"},
        )
    answers = _answers(onboarding)
    missing = [question["id"] for question in QUESTIONS if question["id"] not in answers]
    if missing:
        raise HTTPException(
            status_code=409,
            detail={"code": "questionnaire_incomplete", "missing_count": len(missing)},
        )
    conversation = (
        onboarding.conversation_text
        if onboarding.conversation_approved == 1
        else None
    )
    try:
        twin_id, embeddings_unavailable = _create_profile(
            db,
            answers,
            conversation,
            embedding_factory=_embedding,
        )
        onboarding.twin_id = twin_id
        onboarding.status = "active"
        db.commit()
    except Exception as error:
        db.rollback()
        logger.error(
            "Web profile creation failed (error_type=%s)",
            type(error).__name__,
        )
        raise HTTPException(
            status_code=503,
            detail={"code": "profile_creation_failed"},
        ) from error
    twin = db.get(TwinProfile, twin_id)
    if twin is None:
        raise HTTPException(
            status_code=500,
            detail={"code": "profile_creation_incomplete"},
        )
    return {
        "twin": _twin_payload(twin, "created"),
        "embeddings_available": not embeddings_unavailable,
    }


def _parse_txt_upload(request: Request, raw: bytes) -> str:
    filename = request.headers.get("X-Filename", "")
    if not filename.casefold().endswith(".txt"):
        raise HTTPException(status_code=415, detail={"code": "txt_only"})
    if len(raw) > MAX_CONVERSATION_FILE_BYTES:
        raise HTTPException(status_code=413, detail={"code": "file_too_large"})
    if b"\x00" in raw:
        raise HTTPException(status_code=400, detail={"code": "invalid_text_file"})
    try:
        content = raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        try:
            content = raw.decode("cp1251")
        except UnicodeDecodeError as error:
            raise HTTPException(
                status_code=400,
                detail={"code": "unsupported_text_encoding"},
            ) from error
    content = content.replace("\r\n", "\n").replace("\r", "\n").strip()
    if not content:
        raise HTTPException(status_code=400, detail={"code": "empty_text_file"})
    if len(content) > MAX_CONVERSATION_CHARACTERS:
        raise HTTPException(status_code=413, detail={"code": "text_too_long"})
    return content


async def _read_bounded_upload(request: Request) -> bytes:
    content_length = request.headers.get("content-length")
    if content_length:
        try:
            declared_length = int(content_length)
        except ValueError as error:
            raise HTTPException(
                status_code=400,
                detail={"code": "invalid_content_length"},
            ) from error
        if declared_length < 0 or declared_length > MAX_CONVERSATION_FILE_BYTES:
            raise HTTPException(status_code=413, detail={"code": "file_too_large"})
    chunks: list[bytes] = []
    total = 0
    async for chunk in request.stream():
        total += len(chunk)
        if total > MAX_CONVERSATION_FILE_BYTES:
            raise HTTPException(status_code=413, detail={"code": "file_too_large"})
        chunks.append(chunk)
    return b"".join(chunks)


@app.get("/health")
def health(db: Session = Depends(get_db)) -> dict[str, str]:
    try:
        db.execute(text("SELECT 1"))
    except Exception as error:
        logger.error("Health check failed (error_type=%s)", type(error).__name__)
        raise HTTPException(
            status_code=503,
            detail={"code": "database_unavailable"},
        ) from error
    return {"status": "ok", "database": "ok"}


@app.post("/auth/login")
def login(
    payload: LoginRequest,
    request: Request,
    response: Response,
    db: Session = Depends(get_db),
) -> dict[str, object]:
    if login_rate_limited(request):
        raise HTTPException(status_code=429, detail={"code": "login_rate_limited"})
    username = payload.username.strip().casefold()
    account = db.execute(
        select(WebAccount).where(WebAccount.username == username)
    ).scalar_one_or_none()
    if (
        account is None
        or not account.is_active
        or not verify_password(payload.password, account.password_hash)
    ):
        record_login_failure(request)
        raise HTTPException(status_code=401, detail={"code": "invalid_credentials"})
    clear_login_failures(request)
    issue_session(db, account, response)
    return {
        "id": account.id,
        "username": account.username,
    }


@app.post("/auth/register")
def register(
    payload: RegistrationRequest,
    request: Request,
    response: Response,
    db: Session = Depends(get_db),
) -> dict[str, object]:
    if registration_rate_limited(request):
        raise HTTPException(
            status_code=429,
            detail={"code": "registration_rate_limited"},
        )
    username = payload.username.strip().casefold()
    if not re.fullmatch(r"[a-z0-9][a-z0-9._-]{2,63}", username):
        raise HTTPException(status_code=422, detail={"code": "username_invalid"})
    existing = db.execute(
        select(WebAccount).where(WebAccount.username == username)
    ).scalar_one_or_none()
    if existing is not None:
        raise HTTPException(status_code=409, detail={"code": "username_taken"})
    account = WebAccount(
        username=username,
        password_hash=hash_password(payload.password),
        is_active=True,
    )
    db.add(account)
    try:
        db.commit()
    except IntegrityError:
        db.rollback()
        raise HTTPException(status_code=409, detail={"code": "username_taken"}) from None
    issue_session(db, account, response)
    return {
        "id": account.id,
        "username": account.username,
    }


@app.get("/auth/me")
def current_account(
    authenticated: AuthenticatedAccount = Depends(get_authenticated_account),
) -> dict[str, object]:
    return {
        "id": authenticated.account.id,
        "username": authenticated.account.username,
    }


@app.post("/auth/logout")
def logout(
    response: Response,
    db: Session = Depends(get_db),
    authenticated: AuthenticatedAccount = Depends(require_csrf),
) -> dict[str, str]:
    db.delete(authenticated.session)
    db.commit()
    clear_session_cookies(response)
    return {"status": "ok"}


@app.get("/consent")
def get_consent(
    authenticated: AuthenticatedAccount = Depends(get_authenticated_account),
    db: Session = Depends(get_db),
) -> dict[str, object]:
    onboarding = _get_onboarding(db, authenticated.account)
    return {
        "version": WEB_CONSENT_VERSION,
        "text": WEB_CONSENT_TEXT,
        "accepted": _has_current_consent(onboarding),
    }


@app.post("/consent")
def accept_consent(
    payload: ConsentRequest,
    db: Session = Depends(get_db),
    authenticated: AuthenticatedAccount = Depends(require_csrf),
) -> dict[str, str]:
    if payload.version != WEB_CONSENT_VERSION:
        raise HTTPException(status_code=409, detail={"code": "consent_version_changed"})
    onboarding = _get_onboarding(db, authenticated.account, create=True)
    if not payload.accepted:
        raise HTTPException(status_code=403, detail={"code": "consent_declined"})
    onboarding.consent_version = WEB_CONSENT_VERSION
    onboarding.consent_signed_at = datetime.now(timezone.utc)
    db.commit()
    return {"status": "accepted"}


@app.get("/twins")
def list_twins(
    authenticated: AuthenticatedAccount = Depends(get_authenticated_account),
    db: Session = Depends(get_db),
) -> dict[str, object]:
    onboarding = _require_consent(authenticated.account, db)
    user_key = _web_user_key(authenticated.account)
    owned_ids = set()
    if onboarding.twin_id is not None and onboarding.status == "active":
        owned_ids.add(onboarding.twin_id)
    if is_test_user_allowed(user_key):
        owned_ids.update(
            db.execute(
                select(TestTwinBinding.twin_id).where(
                    TestTwinBinding.user_id == user_key
                )
            ).scalars().all()
        )
    owned_profiles = (
        db.execute(
            select(TwinProfile).where(TwinProfile.id.in_(owned_ids))
        ).scalars().all()
        if owned_ids
        else []
    )
    test_templates = []
    if is_test_user_allowed(user_key):
        templates = db.execute(select(TestTwinTemplate)).scalars().all()
        for template in templates:
            test_templates.append({
                "key": template.key,
                "name": _TEST_NAMES.get(template.key, template.key),
            })
    return {
        "available_test_twins": test_templates,
        "my_twins": [
            _twin_payload(
                twin,
                "test" if any(
                    binding.twin_id == twin.id
                    for binding in db.execute(
                        select(TestTwinBinding).where(
                            TestTwinBinding.user_id == user_key
                        )
                    ).scalars().all()
                ) else "created",
            )
            for twin in owned_profiles
        ],
    }


@app.post("/twins/test/select")
def choose_test_twin(
    payload: TestTwinSelectionRequest,
    db: Session = Depends(get_db),
    authenticated: AuthenticatedAccount = Depends(require_csrf),
) -> dict[str, object]:
    onboarding = _require_consent(authenticated.account, db)
    if not is_test_user_allowed(_web_user_key(authenticated.account)):
        raise HTTPException(status_code=404, detail={"code": "twin_not_found"})
    try:
        twin_id = select_test_twin(db, onboarding, payload.key)
    except ValueError as error:
        raise HTTPException(status_code=403, detail={"code": "test_twin_forbidden"}) from error
    except LookupError as error:
        raise HTTPException(status_code=404, detail={"code": "test_twin_unavailable"}) from error
    twin = db.get(TwinProfile, twin_id)
    if twin is None:
        raise HTTPException(status_code=404, detail={"code": "twin_not_found"})
    return {"twin": _twin_payload(twin, "test")}


@app.post("/twins/{twin_id}/reset-test")
def reset_selected_test_twin(
    twin_id: int,
    db: Session = Depends(get_db),
    authenticated: AuthenticatedAccount = Depends(require_csrf),
) -> dict[str, object]:
    onboarding = _require_consent(authenticated.account, db)
    _owned_profile(db, authenticated.account, twin_id)
    try:
        new_id = reset_test_twin(db, onboarding, twin_id)
    except TestTwinResetConflict as error:
        db.rollback()
        raise HTTPException(status_code=409, detail={"code": "test_twin_reset_conflict"}) from error
    except ValueError as error:
        db.rollback()
        raise HTTPException(status_code=403, detail={"code": "test_twin_forbidden"}) from error
    except LookupError as error:
        db.rollback()
        raise HTTPException(status_code=404, detail={"code": "test_twin_unavailable"}) from error
    twin = db.get(TwinProfile, new_id)
    if twin is None:
        raise HTTPException(status_code=404, detail={"code": "twin_not_found"})
    return {"twin": _twin_payload(twin, "test")}


@app.get("/twins/{twin_id}/messages")
def list_messages(
    twin_id: int,
    limit: int = Query(default=50, ge=1, le=100),
    before_id: int | None = Query(default=None, ge=1),
    db: Session = Depends(get_db),
    authenticated: AuthenticatedAccount = Depends(get_authenticated_account),
) -> dict[str, object]:
    _require_consent(authenticated.account, db)
    _owned_profile(db, authenticated.account, twin_id)
    query = select(ChatMessage).where(
        ChatMessage.twin_id == twin_id,
        ChatMessage.user_id == _web_user_key(authenticated.account),
    )
    if before_id is not None:
        query = query.where(ChatMessage.id < before_id)
    rows = db.execute(
        query.order_by(ChatMessage.id.desc()).limit(limit + 1)
    ).scalars().all()
    has_more = len(rows) > limit
    rows = list(reversed(rows[:limit]))
    return {
        "messages": [
            {
                "id": row.id,
                "role": row.role,
                "content": row.content,
                "created_at": row.created_at.isoformat() if row.created_at else None,
            }
            for row in rows
        ],
        "has_more": has_more,
        "next_before_id": rows[0].id if has_more and rows else None,
    }


@app.post("/twins/{twin_id}/messages")
def send_message(
    twin_id: int,
    payload: ChatRequest,
    idempotency_key: Annotated[str, Header(alias="Idempotency-Key")],
    db: Session = Depends(get_db),
    authenticated: AuthenticatedAccount = Depends(require_csrf),
) -> dict[str, object]:
    _require_consent(authenticated.account, db)
    twin = _owned_profile(db, authenticated.account, twin_id)
    if not payload.message.strip():
        raise HTTPException(status_code=422, detail={"code": "empty_message"})
    if len(idempotency_key) > 128 or not idempotency_key.strip():
        raise HTTPException(status_code=422, detail={"code": "invalid_operation_key"})
    content_hash = hashlib.sha256(payload.message.encode("utf-8")).hexdigest()
    db.execute(
        select(WebAccount.id)
        .where(WebAccount.id == authenticated.account.id)
        .with_for_update()
    ).scalar_one()
    processing = db.execute(
        select(WebChatOperation.id).where(
            WebChatOperation.account_id == authenticated.account.id,
            WebChatOperation.status == "processing",
        ).limit(1)
    ).scalar_one_or_none()
    if processing is not None:
        raise HTTPException(
            status_code=409,
            detail={"code": "another_message_processing", "retry": False},
        )
    operation = db.execute(
        select(WebChatOperation).where(
            WebChatOperation.account_id == authenticated.account.id,
            WebChatOperation.twin_id == twin_id,
            WebChatOperation.operation_key == idempotency_key,
        )
    ).scalar_one_or_none()
    if operation is not None:
        if operation.request_hash != content_hash:
            raise HTTPException(status_code=409, detail={"code": "operation_key_conflict"})
        if operation.status == "completed" and operation.answer is not None:
            return {"twin_id": twin.id, "answer": operation.answer}
        raise HTTPException(
            status_code=409,
            detail={"code": "operation_not_completed", "retry": False},
        )
    if message_rate_limited(authenticated.account.id):
        raise HTTPException(status_code=429, detail={"code": "message_rate_limited"})
    if compute_state(twin.id) == "LOCKED":
        raise HTTPException(status_code=423, detail={"code": "twin_expired"})
    operation = WebChatOperation(
        account_id=authenticated.account.id,
        twin_id=twin_id,
        operation_key=idempotency_key,
        request_hash=content_hash,
        status="processing",
    )
    db.add(operation)
    try:
        db.commit()
    except IntegrityError:
        db.rollback()
        raise HTTPException(
            status_code=409,
            detail={"code": "operation_already_accepted", "retry": False},
        ) from None

    try:
        from services.core.chat_service import chat

        answer = chat(
            payload.message,
            twin_id,
            _web_user_key(authenticated.account),
        )
    except Exception as error:
        logger.error(
            "Web chat request failed (error_type=%s)",
            type(error).__name__,
        )
        operation.status = "failed"
        db.commit()
        raise HTTPException(
            status_code=503,
            detail={"code": "generation_unavailable", "retry": False},
        ) from error
    if not answer:
        operation.status = "failed"
        db.commit()
        raise HTTPException(status_code=423, detail={"code": "twin_expired"})
    operation.status = "completed"
    operation.answer = answer
    db.commit()
    return {"twin_id": twin.id, "answer": answer}


@app.get("/onboarding")
def get_onboarding(
    authenticated: AuthenticatedAccount = Depends(get_authenticated_account),
    db: Session = Depends(get_db),
) -> dict[str, object]:
    onboarding = _require_consent(authenticated.account, db)
    if onboarding.twin_id is not None:
        return {
            **_questionnaire_payload(onboarding),
            "status": "active",
            "twin_id": onboarding.twin_id,
        }
    return _questionnaire_payload(onboarding)


@app.put("/onboarding/answer")
def save_answer(
    payload: QuestionnaireAnswerRequest,
    db: Session = Depends(get_db),
    authenticated: AuthenticatedAccount = Depends(require_csrf),
) -> dict[str, object]:
    onboarding = _require_consent(authenticated.account, db)
    if onboarding.twin_id is not None:
        raise HTTPException(status_code=409, detail={"code": "profile_already_created"})
    question_index = next(
        (i for i, question in enumerate(QUESTIONS) if question["id"] == payload.field_id),
        None,
    )
    if question_index is None:
        raise HTTPException(status_code=404, detail={"code": "question_not_found"})
    question = QUESTIONS[question_index]
    if len(payload.answer) > question["max_length"]:
        raise HTTPException(status_code=422, detail={"code": "answer_too_long"})
    if question["required"] and not payload.answer.strip():
        raise HTTPException(status_code=422, detail={"code": "answer_required"})
    answers = _answers(onboarding)
    answers[payload.field_id] = payload.answer
    onboarding.answers_json = json.dumps(answers, ensure_ascii=False)
    onboarding.step_index = min(question_index + 1, len(QUESTIONS))
    onboarding.status = "form"
    db.commit()
    return _questionnaire_payload(onboarding)


@app.post("/onboarding/conversation/preview")
async def preview_conversation(
    request: Request,
    db: Session = Depends(get_db),
    authenticated: AuthenticatedAccount = Depends(require_csrf),
) -> dict[str, object]:
    onboarding = _require_consent(authenticated.account, db)
    if onboarding.twin_id is not None:
        raise HTTPException(status_code=409, detail={"code": "profile_already_created"})
    raw = await _read_bounded_upload(request)
    content = _parse_txt_upload(request, raw)
    missing = [
        question["id"]
        for question in QUESTIONS
        if question["id"] not in _answers(onboarding)
    ]
    if missing:
        raise HTTPException(
            status_code=409,
            detail={"code": "questionnaire_incomplete", "missing_count": len(missing)},
        )
    onboarding.conversation_text = content
    onboarding.conversation_approved = 0
    onboarding.status = "awaiting_conversation_confirmation"
    db.commit()
    return {
        "preview": content[:2500],
        "characters": len(content),
        "max_bytes": MAX_CONVERSATION_FILE_BYTES,
        "confirmation_required": True,
    }


@app.post("/onboarding/conversation/confirm")
def confirm_conversation(
    db: Session = Depends(get_db),
    authenticated: AuthenticatedAccount = Depends(require_csrf),
) -> dict[str, object]:
    onboarding = _require_consent(authenticated.account, db)
    if onboarding.twin_id is not None:
        raise HTTPException(status_code=409, detail={"code": "profile_already_created"})
    if not onboarding.conversation_text or onboarding.conversation_approved == 1:
        raise HTTPException(status_code=409, detail={"code": "no_pending_upload"})
    onboarding.conversation_approved = 1
    db.flush()
    result = _activate_web_profile(db, onboarding)
    return result


@app.post("/onboarding/conversation/skip")
def skip_conversation(
    db: Session = Depends(get_db),
    authenticated: AuthenticatedAccount = Depends(require_csrf),
) -> dict[str, object]:
    onboarding = _require_consent(authenticated.account, db)
    if onboarding.twin_id is not None:
        raise HTTPException(status_code=409, detail={"code": "profile_already_created"})
    onboarding.conversation_text = None
    onboarding.conversation_approved = 0
    onboarding.status = "awaiting_profile_creation"
    db.flush()
    return _activate_web_profile(db, onboarding)


@app.get("/onboarding/file-limits")
def upload_limits(
    authenticated: AuthenticatedAccount = Depends(get_authenticated_account),
    db: Session = Depends(get_db),
) -> dict[str, int]:
    _require_consent(authenticated.account, db)
    return {
        "max_bytes": MAX_CONVERSATION_FILE_BYTES,
        "max_characters": MAX_CONVERSATION_CHARACTERS,
    }


@app.post("/onboarding/conversation/cancel")
def cancel_conversation_upload(
    db: Session = Depends(get_db),
    authenticated: AuthenticatedAccount = Depends(require_csrf),
) -> dict[str, object]:
    onboarding = _require_consent(authenticated.account, db)
    if onboarding.twin_id is not None:
        raise HTTPException(status_code=409, detail={"code": "profile_already_created"})
    onboarding.conversation_text = None
    onboarding.conversation_approved = 0
    onboarding.status = "form"
    db.commit()
    return _questionnaire_payload(onboarding)
