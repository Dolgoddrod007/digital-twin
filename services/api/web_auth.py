import hashlib
import hmac
import os
import secrets
import threading
import time
from collections import defaultdict, deque
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

from fastapi import Depends, HTTPException, Request, Response
from sqlalchemy import select
from sqlalchemy.orm import Session

from db.connection import SessionLocal
from db.models import WebAccount, WebSession

SESSION_COOKIE = "dt_session"
CSRF_COOKIE = "dt_csrf"
SESSION_LIFETIME = timedelta(days=7)
PASSWORD_ITERATIONS = 600_000
_LOGIN_ATTEMPTS: dict[str, deque[float]] = defaultdict(deque)
_LOGIN_ATTEMPTS_LOCK = threading.Lock()
_LOGIN_WINDOW_SECONDS = 900
_LOGIN_FAILURE_LIMIT = 10
_REGISTRATION_ATTEMPTS: dict[str, deque[float]] = defaultdict(deque)
_REGISTRATION_WINDOW_SECONDS = 3600
_REGISTRATION_LIMIT = 5
_MESSAGE_ATTEMPTS: dict[int, deque[float]] = defaultdict(deque)
_MESSAGE_WINDOW_SECONDS = 60
_MESSAGE_LIMIT = 15


@dataclass(frozen=True)
class AuthenticatedAccount:
    account: WebAccount
    session: WebSession


def hash_password(password: str, salt: bytes | None = None) -> str:
    salt = salt or secrets.token_bytes(16)
    derived = hashlib.pbkdf2_hmac(
        "sha256",
        password.encode("utf-8"),
        salt,
        PASSWORD_ITERATIONS,
    )
    return (
        f"pbkdf2_sha256${PASSWORD_ITERATIONS}"
        f"${salt.hex()}${derived.hex()}"
    )


def verify_password(password: str, encoded_hash: str) -> bool:
    try:
        algorithm, iterations, salt_hex, expected = encoded_hash.split("$", 3)
        if algorithm != "pbkdf2_sha256":
            return False
        count = int(iterations)
        if not 100_000 <= count <= 2_000_000:
            return False
        candidate = hashlib.pbkdf2_hmac(
            "sha256",
            password.encode("utf-8"),
            bytes.fromhex(salt_hex),
            count,
        ).hex()
    except (ValueError, UnicodeEncodeError):
        return False
    return hmac.compare_digest(candidate, expected)


def hash_token(token: str) -> str:
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


def login_rate_limited(request: Request) -> bool:
    address = request.client.host if request.client else "unknown"
    now = time.monotonic()
    with _LOGIN_ATTEMPTS_LOCK:
        attempts = _LOGIN_ATTEMPTS[address]
        while attempts and now - attempts[0] > _LOGIN_WINDOW_SECONDS:
            attempts.popleft()
        return len(attempts) >= _LOGIN_FAILURE_LIMIT


def record_login_failure(request: Request) -> None:
    address = request.client.host if request.client else "unknown"
    now = time.monotonic()
    with _LOGIN_ATTEMPTS_LOCK:
        attempts = _LOGIN_ATTEMPTS[address]
        while attempts and now - attempts[0] > _LOGIN_WINDOW_SECONDS:
            attempts.popleft()
        attempts.append(now)


def clear_login_failures(request: Request) -> None:
    address = request.client.host if request.client else "unknown"
    with _LOGIN_ATTEMPTS_LOCK:
        _LOGIN_ATTEMPTS.pop(address, None)


def registration_rate_limited(request: Request) -> bool:
    address = request.client.host if request.client else "unknown"
    now = time.monotonic()
    with _LOGIN_ATTEMPTS_LOCK:
        attempts = _REGISTRATION_ATTEMPTS[address]
        while attempts and now - attempts[0] > _REGISTRATION_WINDOW_SECONDS:
            attempts.popleft()
        if len(attempts) >= _REGISTRATION_LIMIT:
            return True
        attempts.append(now)
        return False


def message_rate_limited(account_id: int) -> bool:
    now = time.monotonic()
    with _LOGIN_ATTEMPTS_LOCK:
        attempts = _MESSAGE_ATTEMPTS[account_id]
        while attempts and now - attempts[0] > _MESSAGE_WINDOW_SECONDS:
            attempts.popleft()
        if len(attempts) >= _MESSAGE_LIMIT:
            return True
        attempts.append(now)
        return False


def get_db():
    with SessionLocal() as session:
        yield session


def get_authenticated_account(
    request: Request,
    db: Session = Depends(get_db),
) -> AuthenticatedAccount:
    raw_token = request.cookies.get(SESSION_COOKIE)
    if not raw_token:
        raise HTTPException(status_code=401, detail={"code": "unauthenticated"})
    stored_session = db.execute(
        select(WebSession).where(WebSession.token_hash == hash_token(raw_token))
    ).scalar_one_or_none()
    if stored_session is None or stored_session.expires_at <= datetime.now(timezone.utc):
        if stored_session is not None:
            db.delete(stored_session)
            db.commit()
        raise HTTPException(status_code=401, detail={"code": "session_expired"})
    account = db.get(WebAccount, stored_session.account_id)
    if account is None or not account.is_active:
        raise HTTPException(status_code=401, detail={"code": "unauthenticated"})
    return AuthenticatedAccount(account=account, session=stored_session)


def require_csrf(
    request: Request,
    authenticated: AuthenticatedAccount = Depends(get_authenticated_account),
) -> AuthenticatedAccount:
    cookie_token = request.cookies.get(CSRF_COOKIE, "")
    header_token = request.headers.get("X-CSRF-Token", "")
    if (
        not cookie_token
        or not header_token
        or not hmac.compare_digest(cookie_token, header_token)
        or not hmac.compare_digest(
            hash_token(cookie_token),
            authenticated.session.csrf_hash,
        )
    ):
        raise HTTPException(status_code=403, detail={"code": "csrf_failed"})
    return authenticated


def issue_session(
    db: Session,
    account: WebAccount,
    response: Response,
) -> None:
    raw_token = secrets.token_urlsafe(48)
    csrf_token = secrets.token_urlsafe(32)
    expires_at = datetime.now(timezone.utc) + SESSION_LIFETIME
    db.add(
        WebSession(
            account_id=account.id,
            token_hash=hash_token(raw_token),
            csrf_hash=hash_token(csrf_token),
            expires_at=expires_at,
        )
    )
    db.commit()
    secure = os.getenv("WEB_COOKIE_SECURE", "true").strip().casefold() == "true"
    common = {
        "max_age": int(SESSION_LIFETIME.total_seconds()),
        "expires": expires_at,
        "secure": secure,
        "samesite": "lax",
        "path": "/",
    }
    response.set_cookie(
        SESSION_COOKIE,
        raw_token,
        httponly=True,
        **common,
    )
    response.set_cookie(
        CSRF_COOKIE,
        csrf_token,
        httponly=False,
        **common,
    )


def clear_session_cookies(response: Response) -> None:
    secure = os.getenv("WEB_COOKIE_SECURE", "true").strip().casefold() == "true"
    response.delete_cookie(SESSION_COOKIE, path="/", secure=secure, samesite="lax")
    response.delete_cookie(CSRF_COOKIE, path="/", secure=secure, samesite="lax")
