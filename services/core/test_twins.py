"""Private, per-user test profiles, selected independently of onboarding."""
import json
import os
import re
from datetime import datetime, timezone

from sqlalchemy import select, update

from db.models import (ClientOnboarding, OutboxMessage, TestTwinBinding,
                       TestTwinSelection, TestTwinTemplate, TwinAttribute, TwinMemory, TwinProfile, TwinValue)
from services.core.fading_policy import load_new_policy

TEST_TWINS = (("andrey", "Андрей"), ("mikhail", "Михаил"), ("oleg", "Олег"))
TEST_KEYS = dict(TEST_TWINS)


def is_test_user_allowed(user_id: str) -> bool:
    if re.fullmatch(r"(?:web|tg):[0-9]+", user_id):
        return True
    allowed = {value.strip() for value in os.getenv("TEST_TWIN_ALLOWED_USERS", "").split(",") if value.strip()}
    return user_id in allowed


def selected_test_twin(db, user_id: str) -> int | None:
    if not is_test_user_allowed(user_id):
        return None
    selection = db.get(TestTwinSelection, user_id)
    if not selection or selection.template_key not in TEST_KEYS:
        return None
    return db.execute(select(TestTwinBinding.twin_id).where(
        TestTwinBinding.user_id == user_id,
        TestTwinBinding.template_key == selection.template_key,
    )).scalar_one_or_none()


class TestTwinResetConflict(ValueError):
    """The selected copy changed since the reset was requested."""


def select_test_twin(db, onboarding: ClientOnboarding, key: str, *, reset_expected_id: int | None = None) -> int:
    if not is_test_user_allowed(onboarding.user_id) or key not in TEST_KEYS:
        raise ValueError("Тестовый профиль недоступен")
    if onboarding.consent_signed_at is None:
        raise ValueError("Сначала подтвердите условия использования")
    # Lock the existing user row so two simultaneous selections cannot create
    # duplicate clones for the same user.
    db.execute(select(ClientOnboarding.user_id).where(
        ClientOnboarding.user_id == onboarding.user_id).with_for_update()).scalar_one()
    template = db.get(TestTwinTemplate, key)
    if template is None:
        raise LookupError("Тестовые материалы ещё не загружены")
    binding = db.execute(select(TestTwinBinding).where(
        TestTwinBinding.user_id == onboarding.user_id,
        TestTwinBinding.template_key == key)).scalar_one_or_none()
    if reset_expected_id is not None and (binding is None or binding.twin_id != reset_expected_id):
        raise TestTwinResetConflict("Тестовый профиль уже изменился")
    if binding is None or reset_expected_id is not None:
        original = db.get(TwinProfile, template.twin_id)
        if original is None or original.status != "test_template":
            raise LookupError("Шаблон тестового профиля недоступен")
        profile = TwinProfile(name=original.name, status="active", current_state="ACTIVE",
                              activated_at=datetime.now(timezone.utc),
                              fading_policy_json=json.dumps(load_new_policy(), ensure_ascii=False))
        db.add(profile)
        db.flush()
        for attr in db.execute(select(TwinAttribute).where(TwinAttribute.twin_id == original.id)).scalars():
            db.add(TwinAttribute(twin_id=profile.id, block=attr.block, attribute_key=attr.attribute_key,
                                 raw_answer=attr.raw_answer, normalized_value=attr.normalized_value,
                                 prompt_fragment=attr.prompt_fragment))
        for value in db.execute(select(TwinValue).where(TwinValue.twin_id == original.id)).scalars():
            db.add(TwinValue(twin_id=profile.id, kind=value.kind, item=value.item, rank=value.rank))
        for memory in db.execute(select(TwinMemory).where(TwinMemory.twin_id == original.id)).scalars():
            db.add(TwinMemory(twin_id=profile.id, content=memory.content, embedding=memory.embedding,
                              embedding_model=memory.embedding_model, source_type=memory.source_type,
                              source_author=memory.source_author, source_date=memory.source_date,
                              trigger_topics=memory.trigger_topics))
        if binding is None:
            binding = TestTwinBinding(user_id=onboarding.user_id, template_key=key, twin_id=profile.id)
            db.add(binding)
        else:
            old_profile = db.get(TwinProfile, binding.twin_id)
            if old_profile:
                old_profile.status = "archived"
                old_profile.current_state = "LOCKED"
                old_profile.availability_effective = 0.0
            channel, recipient = onboarding.user_id.split(":", 1)
            channel = "telegram" if channel == "tg" else channel
            db.execute(update(OutboxMessage).where(
                OutboxMessage.twin_id == binding.twin_id, OutboxMessage.channel == channel,
                OutboxMessage.recipient_id == recipient, OutboxMessage.status == "pending",
                OutboxMessage.is_crisis.is_(False),
            ).values(status="cancelled", last_error="test_profile_reset"))
            binding.twin_id = profile.id
        db.flush()
    previous_id = selected_test_twin(db, onboarding.user_id) or onboarding.twin_id
    if previous_id and previous_id != binding.twin_id:
        channel, recipient = onboarding.user_id.split(":", 1)
        channel = "telegram" if channel == "tg" else channel
        db.execute(update(OutboxMessage).where(
            OutboxMessage.twin_id == previous_id, OutboxMessage.channel == channel,
            OutboxMessage.recipient_id == recipient, OutboxMessage.status == "pending",
            OutboxMessage.is_crisis.is_(False),
        ).values(status="cancelled", last_error="test_profile_switched"))
    selection = db.get(TestTwinSelection, onboarding.user_id)
    if selection is None:
        selection = TestTwinSelection(user_id=onboarding.user_id)
        db.add(selection)
    selection.template_key = key
    db.commit()
    return binding.twin_id


def reset_test_twin(db, onboarding: ClientOnboarding, twin_id: int) -> int:
    """Replace only this account's test copy; retain old data inaccessible to chat."""
    if not is_test_user_allowed(onboarding.user_id) or onboarding.consent_signed_at is None:
        raise ValueError("Тестовый профиль недоступен")
    # Serialize selection and reset for this account, including competing clicks.
    db.execute(select(ClientOnboarding.user_id).where(
        ClientOnboarding.user_id == onboarding.user_id).with_for_update()).scalar_one()
    binding = db.execute(select(TestTwinBinding).where(
        TestTwinBinding.user_id == onboarding.user_id,
        TestTwinBinding.twin_id == twin_id,
    )).scalar_one_or_none()
    if binding is None:
        raise TestTwinResetConflict("Тестовый профиль уже изменился или недоступен")
    return select_test_twin(db, onboarding, binding.template_key, reset_expected_id=twin_id)


def clear_selection(db, user_id: str) -> None:
    previous_id = selected_test_twin(db, user_id)
    if previous_id:
        channel, recipient = user_id.split(":", 1)
        channel = "telegram" if channel == "tg" else channel
        db.execute(update(OutboxMessage).where(
            OutboxMessage.twin_id == previous_id, OutboxMessage.channel == channel,
            OutboxMessage.recipient_id == recipient, OutboxMessage.status == "pending",
            OutboxMessage.is_crisis.is_(False),
        ).values(status="cancelled", last_error="test_profile_switched"))
    selection = db.get(TestTwinSelection, user_id)
    if selection:
        selection.template_key = None
    db.commit()


def source_for_test_twin(db, twin_id: int) -> str | None:
    return db.execute(select(TestTwinTemplate.source_text).join(
        TestTwinBinding, TestTwinBinding.template_key == TestTwinTemplate.key
    ).where(TestTwinBinding.twin_id == twin_id)).scalar_one_or_none()
