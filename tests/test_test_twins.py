import json
import os
import unittest
import asyncio
from datetime import datetime, timezone
from unittest.mock import AsyncMock, MagicMock, patch

from sqlalchemy import create_engine, select
from sqlalchemy.orm import sessionmaker

from db.models import (Base, ClientOnboarding, OutboxMessage, TestTwinBinding, TestTwinSelection,
                       TestTwinTemplate, TwinAttribute, TwinMemory, TwinProfile)
from services.core import onboarding_service
from services.core.test_twins import (
    is_test_user_allowed,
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
