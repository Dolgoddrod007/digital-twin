import json
import os
import unittest
import asyncio
from datetime import datetime, timezone
from unittest.mock import AsyncMock, MagicMock, patch

from sqlalchemy import create_engine, select
from sqlalchemy.orm import sessionmaker

from db.models import (Base, ChatMessage, ClientOnboarding, OutboxMessage, TestTwinBinding, TestTwinSelection,
                       TestTwinTemplate, TwinAttribute, TwinMemory, TwinProfile)
from services.core import onboarding_service
from services.core.test_twins import (
    TestTwinResetConflict,
    is_test_user_allowed,
    reset_test_twin,
    select_test_twin,
    selected_test_twin,
    source_for_test_twin,
)
from scripts.import_test_twins import parse_profile


class TestTwinMenuTests(unittest.TestCase):
    def setUp(self):
        self.engine = create_engine("sqlite:///:memory:")
        Base.metadata.create_all(self.engine)
        self.Session = sessionmaker(bind=self.engine, expire_on_commit=False)
        self.env = patch.dict(os.environ, {"TEST_TWIN_ALLOWED_USERS": "tg:1,vk:2"})
        self.env.start()
        with self.Session() as s:
            for key, name in (("andrey", "Андрей"), ("mikhail", "Михаил"), ("oleg", "Олег")):
                t = TwinProfile(name=name, status="test_template", current_state="SETUP")
                s.add(t)
                s.flush()
                s.add(TestTwinTemplate(key=key, twin_id=t.id, source_text="Исходный тестовый текст" if key == "oleg" else None))
                s.add(TwinAttribute(twin_id=t.id, block="world", attribute_key="interests", raw_answer=f"{name}: тест"))
                s.add(TwinMemory(twin_id=t.id, content=f"{name}: воспоминание", source_type="uploaded_material"))
            for user, channel in (("tg:1", "telegram"), ("vk:2", "vk"), ("tg:3", "telegram")):
                s.add(ClientOnboarding(user_id=user, channel=channel, status="form", step_index=0,
                                       answers_json="{}", consent_signed_at=datetime.now(timezone.utc),
                                       consent_version=onboarding_service.CONSENT_VERSION))
            s.commit()

    def tearDown(self):
        self.env.stop()
        self.engine.dispose()

    def test_web_and_telegram_accounts_can_use_demo_twins(self):
        self.assertTrue(is_test_user_allowed("web:42"))
        self.assertTrue(is_test_user_allowed("tg:1"))
        self.assertTrue(is_test_user_allowed("tg:42"))
        self.assertFalse(is_test_user_allowed("vk:42"))
        self.assertFalse(is_test_user_allowed("tg:not-an-id"))

    def test_web_account_gets_its_own_demo_profile_copy(self):
        user_id = "web:42"
        with self.Session() as s:
            onboarding = ClientOnboarding(
                user_id=user_id,
                channel="web",
                status="form",
                step_index=0,
                answers_json="{}",
                consent_signed_at=datetime.now(timezone.utc),
                consent_version="web-consent-v1",
            )
            s.add(onboarding)
            s.commit()
            twin_id = select_test_twin(s, onboarding, "andrey")

            self.assertEqual(selected_test_twin(s, user_id), twin_id)
            self.assertEqual(s.get(TwinProfile, twin_id).status, "active")

    def test_select_switch_and_isolate_per_user(self):
        with self.Session() as s:
            first = select_test_twin(s, s.get(ClientOnboarding, "tg:1"), "oleg")
            second = select_test_twin(s, s.get(ClientOnboarding, "tg:1"), "mikhail")
            third = select_test_twin(s, s.get(ClientOnboarding, "vk:2"), "oleg")
            self.assertEqual(len({first, second, third}), 3)
            self.assertEqual(selected_test_twin(s, "tg:1"), second)
            self.assertEqual(selected_test_twin(s, "vk:2"), third)
            self.assertEqual(source_for_test_twin(s, first), "Исходный тестовый текст")
            self.assertIsNone(source_for_test_twin(s, second))
            self.assertEqual(select_test_twin(s, s.get(ClientOnboarding, "tg:1"), "oleg"), first)
            self.assertEqual(s.get(TwinProfile, first).status, "active")
            fourth = select_test_twin(s, s.get(ClientOnboarding, "tg:3"), "oleg")
            self.assertNotIn(fourth, {first, second, third})
            self.assertEqual(selected_test_twin(s, "tg:3"), fourth)

    def test_common_menu_in_both_channels_after_consent(self):
        with (patch.object(onboarding_service, "SessionLocal", self.Session),
              patch("services.core.decay.compute_state", return_value="ACTIVE")):
            for user, channel in (("tg:1", "telegram"), ("tg:3", "telegram"), ("vk:2", "vk")):
                reply = onboarding_service.handle_message(user, channel, "/twins")
                self.assertEqual([x[0] for x in reply.buttons], ["Андрей", "Михаил", "Олег"])
                selected = onboarding_service.handle_message(user, channel, "test_select_oleg")
                self.assertIn("Олег", selected.text)
                self.assertIsNone(onboarding_service.handle_message(user, channel, "Привет"))
                self.assertIsNotNone(onboarding_service.get_twin_id(user))


    def test_reset_starts_new_copy_retains_old_history_and_isolates_accounts(self):
        with self.Session() as s:
            first = s.get(ClientOnboarding, "tg:1")
            other = s.get(ClientOnboarding, "tg:3")
            old = select_test_twin(s, first, "oleg")
            other_id = select_test_twin(s, other, "oleg")
            s.add(ChatMessage(twin_id=old, user_id="tg:1", role="user", content="Личное сообщение"))
            queued = OutboxMessage(channel="telegram", recipient_id="1", content="Старый ответ",
                                   twin_id=old, profile_bound=True, is_crisis=False,
                                   status="pending", deliver_at=datetime.now(timezone.utc))
            s.add(queued); s.commit()
            new = reset_test_twin(s, first, old)
            self.assertNotEqual(new, old)
            self.assertEqual(selected_test_twin(s, "tg:1"), new)
            self.assertEqual(selected_test_twin(s, "tg:3"), other_id)
            self.assertEqual(s.get(TwinProfile, old).current_state, "LOCKED")
            self.assertEqual(s.get(TwinProfile, new).current_state, "ACTIVE")
            self.assertEqual(s.get(OutboxMessage, queued.id).status, "cancelled")
            self.assertEqual(len(s.execute(select(ChatMessage).where(ChatMessage.twin_id == old)).scalars().all()), 1)
            self.assertEqual(len(s.execute(select(ChatMessage).where(ChatMessage.twin_id == new)).scalars().all()), 0)
            self.assertEqual(source_for_test_twin(s, new), "Исходный тестовый текст")
            self.assertEqual(select_test_twin(s, first, "oleg"), new)
            with self.assertRaises(TestTwinResetConflict):
                reset_test_twin(s, first, old)
            with self.assertRaises(TestTwinResetConflict):
                reset_test_twin(s, first, other_id)

    def test_messenger_reset_confirmation_and_stale_button(self):
        with (patch.object(onboarding_service, "SessionLocal", self.Session),
              patch("services.core.decay.compute_state", return_value="ACTIVE")):
            for user, channel in (("tg:1", "telegram"), ("vk:2", "vk")):
                self.assertIn("выберите", onboarding_service.handle_message(user, channel, "/reset_twin").text.lower())
                onboarding_service.handle_message(user, channel, "test_select_oleg")
                with self.Session() as s:
                    old = selected_test_twin(s, user)
                confirmation = onboarding_service.handle_message(user, channel, "/reset_twin")
                action = confirmation.buttons[0][1]
                self.assertEqual(action, f"reset_test_confirm_{old}")
                reply = onboarding_service.handle_message(user, channel, action)
                self.assertIn("новый диалог", reply.text.lower())
                with self.Session() as s:
                    new = selected_test_twin(s, user)
                self.assertNotEqual(old, new)
                self.assertIn("изменился", onboarding_service.handle_message(user, channel, action).text)
                with self.Session() as s:
                    self.assertEqual(selected_test_twin(s, user), new)

    def test_late_old_answer_is_cancelled_after_reset(self):
        from services.core.outbox_service import claim_next_delivery
        with self.Session() as s:
            onboarding = s.get(ClientOnboarding, "tg:1")
            old = select_test_twin(s, onboarding, "oleg")
            reset_test_twin(s, onboarding, old)
            late = OutboxMessage(channel="telegram", recipient_id="1", content="Поздний ответ",
                                 twin_id=old, profile_bound=True, is_crisis=False,
                                 status="pending", deliver_at=datetime.now(timezone.utc))
            s.add(late); s.commit(); message_id = late.id
        with patch("services.core.outbox_service.SessionLocal", self.Session):
            self.assertIsNone(claim_next_delivery("telegram"))
        with self.Session() as s:
            self.assertEqual(s.get(OutboxMessage, message_id).status, "cancelled")

    def test_reset_requires_consent(self):
        with self.Session() as s:
            onboarding = s.get(ClientOnboarding, "tg:1")
            old = select_test_twin(s, onboarding, "oleg")
            onboarding.consent_signed_at = None
            s.commit()
            with self.assertRaises(ValueError):
                reset_test_twin(s, onboarding, old)
            self.assertEqual(selected_test_twin(s, "tg:1"), old)

    def test_web_reset_is_profile_scoped_and_requires_csrf_route(self):
        from fastapi import HTTPException
        from services.api.main import app, reset_selected_test_twin, WEB_CONSENT_VERSION
        from services.api.web_auth import AuthenticatedAccount, require_csrf
        from db.models import WebAccount, WebSession
        user_id = "web:42"
        account = WebAccount(id=42, username="test", password_hash="fake")
        auth = AuthenticatedAccount(account=account, session=WebSession(csrf_hash="fake"))
        with self.Session() as s:
            onboarding = ClientOnboarding(user_id=user_id, channel="web", status="form",
                step_index=0, answers_json="{}", consent_signed_at=datetime.now(timezone.utc),
                consent_version=WEB_CONSENT_VERSION)
            s.add(onboarding); s.commit()
            old = select_test_twin(s, onboarding, "andrey")
            other = select_test_twin(s, s.get(ClientOnboarding, "tg:1"), "andrey")
            with patch("services.api.main._twin_payload", side_effect=lambda twin, kind: {"id": twin.id, "kind": kind}):
                with self.assertRaises(HTTPException) as denied:
                    reset_selected_test_twin(other, db=s, authenticated=auth)
                self.assertEqual(denied.exception.status_code, 404)
                result = reset_selected_test_twin(old, db=s, authenticated=auth)
                self.assertNotEqual(result["twin"]["id"], old)
                with self.assertRaises(HTTPException):
                    reset_selected_test_twin(old, db=s, authenticated=auth)
                self.assertEqual(selected_test_twin(s, "tg:1"), other)
        route = next(route for route in app.routes if getattr(route, "path", None) == "/twins/{twin_id}/reset-test")
        self.assertIn("POST", route.methods)
        self.assertTrue(any(dep.call is require_csrf for dep in route.dependant.dependencies))

    def test_mapping_preserves_block_content(self):
        data = parse_profile(["ПРОФИЛЬ 1. Человек", "Пользователь: родственник.",
                              "БЛОК 1", "Стиль общения и темп: Коротко.",
                              "Запретные темы: музыка.", "БЛОК 4", "Триггер воспоминаний:",
                              "Детство: Жил у моря.", "Позже: Работал в мастерской."], "Тест")
        self.assertIn("Коротко", data["style.pace"])
        self.assertIn("музыка", data["boundaries.avoid"])
        self.assertIn("у моря", data["world.character_influence"])
        self.assertIn("мастерской", data["world.character_influence"])

    def test_answer_queued_after_switch_is_not_delivered(self):
        from services.core.outbox_service import claim_next_delivery
        with self.Session() as s:
            onboarding = s.get(ClientOnboarding, "tg:1")
            old_id = select_test_twin(s, onboarding, "andrey")
            select_test_twin(s, onboarding, "oleg")
            message = OutboxMessage(channel="telegram", recipient_id="1", content="Старый ответ",
                                    twin_id=old_id, profile_bound=True, is_crisis=False,
                                    status="pending", deliver_at=datetime.now(timezone.utc))
            s.add(message)
            s.commit()
            message_id = message.id
        with patch("services.core.outbox_service.SessionLocal", self.Session):
            self.assertIsNone(claim_next_delivery("telegram"))
        with self.Session() as s:
            self.assertEqual(s.get(OutboxMessage, message_id).status, "cancelled")

    def test_platform_keyboards_carry_selection_actions(self):
        from services.adapters.tg_adapter import TelegramAdapter
        from services.adapters.vk_adapter import VkAdapter
        with patch.object(onboarding_service, "SessionLocal", self.Session):
            reply = onboarding_service.handle_message("tg:1", "telegram", "/twins")
        vk = json.loads(VkAdapter._keyboard(reply))
        actions = [json.loads(row[0]["action"]["payload"])["action"] for row in vk["buttons"]]
        self.assertEqual(actions, ["test_select_andrey", "test_select_mikhail", "test_select_oleg"])
        message = MagicMock()
        message.answer = AsyncMock()
        asyncio.run(TelegramAdapter.send_reply(None, message, reply))
        markup = message.answer.call_args.kwargs["reply_markup"]
        self.assertEqual([row[0].callback_data for row in markup.inline_keyboard],
                         [f"onb:{action}" for action in actions])


if __name__ == "__main__":
    unittest.main()
