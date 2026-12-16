from datetime import datetime, timedelta, timezone
import json
import unittest
from unittest.mock import MagicMock, patch

from services.core.fading_metrics import calculate_metrics
from services.core.fading_policy import effective_config, load_new_policy, validate_policy
from services.core.decay import compute_state, delivery_delay
from services.core.outbox_service import claim_next_delivery


class PolicyMetricsTests(unittest.TestCase):
    def setUp(self):
        self.policy = load_new_policy()
        self.cfg = self.policy["metrics"]
        self.now = datetime(2026, 1, 10, tzinfo=timezone.utc)

    def test_empty_and_insufficient_use_neutral_not_fake_orientation(self):
        result = calculate_metrics([], self.now, self.cfg)
        self.assertFalse(result.sufficient)
        self.assertEqual(result.w, self.cfg["neutral_w"])
        self.assertEqual(result.osc, 1.0)
        self.assertEqual(result.mode, "insufficient")

    def test_w_uses_content_not_just_lo_ro(self):
        positive = [(self.now - timedelta(hours=i), "Завтра планирую прогулку, получилось приятно.", "LO") for i in range(3)]
        negative = [(self.now - timedelta(hours=i), "Мне страшно, не справляюсь и скучаю.", "LO") for i in range(3)]
        self.assertGreater(calculate_metrics(positive, self.now, self.cfg).w,
                           calculate_metrics(negative, self.now, self.cfg).w)

    def test_sustained_lo_and_ro_avoidance_and_no_immediate_penalty(self):
        lo = [(self.now - timedelta(days=d), "Скучаю", "LO") for d in (3, 2, 0)]
        result = calculate_metrics(lo, self.now, self.cfg)
        self.assertEqual((result.mode, result.osc), ("steer_to_ro", self.cfg["osc_min"]))
        short = [(self.now - timedelta(hours=d), "Скучаю", "LO") for d in (3, 2, 1)]
        self.assertEqual(calculate_metrics(short, self.now, self.cfg).mode, "free")
        ro = [(self.now - timedelta(days=d), "Планирую прогулку", "RO") for d in (5, 3, 0)]
        result = calculate_metrics(ro, self.now, self.cfg)
        self.assertEqual((result.mode, result.osc), ("steer_to_lo_check", 1.0))

    def test_policy_rejects_lifetime_extension_over_cap(self):
        self.policy["maximum_days"] = 99
        with self.assertRaises(ValueError):
            validate_policy(self.policy)

    def test_existing_long_policy_is_scaled_without_rewriting_snapshot(self):
        self.policy.update(fade_start_days=42, maximum_days=84)
        effective = effective_config(self.policy)
        self.assertEqual((effective.fade_start_days, effective.maximum_days), (3.5, 7))
        self.assertEqual((self.policy["fade_start_days"], self.policy["maximum_days"]), (42, 84))

    def test_experimental_profile_and_legacy_are_separate(self):
        self.policy.update(fade_start_days=42, maximum_days=84)
        twin = MagicMock(id=42, current_state="ACTIVE", activated_at=self.now - timedelta(days=7),
                         schedule_position=0, fading_policy_json=json.dumps(self.policy))
        session_context = MagicMock()
        session = session_context.__enter__.return_value
        session.execute.side_effect = [MagicMock(scalar_one_or_none=lambda: twin), MagicMock(all=lambda: [])]
        with patch("services.core.decay.SessionLocal", return_value=session_context), \
             patch("services.core.decay.datetime") as clock:
            clock.now.return_value = self.now
            self.assertEqual(compute_state(42), "LOCKED")
        self.assertEqual(twin.availability_effective, 0)
        self.assertEqual(twin.schedule_position, 7)

        legacy = MagicMock(current_state="ACTIVE", activated_at=self.now - timedelta(days=7),
                           schedule_position=0, fading_policy_json=None)
        session.execute.side_effect = [MagicMock(scalar_one_or_none=lambda: legacy), MagicMock(scalars=lambda: MagicMock(all=lambda: []))]
        with patch("services.core.decay.SessionLocal", return_value=session_context), \
             patch("services.core.decay.datetime") as clock:
            clock.now.return_value = self.now
            self.assertEqual(compute_state(43), "LOCKED")

    def test_new_policy_delay_respects_active_phase(self):
        twin = MagicMock(availability_effective=0.8, fading_policy_json=json.dumps(self.policy),
                         activated_at=self.now - timedelta(days=1), current_state="ACTIVE")
        self.assertEqual(delivery_delay(twin, self.now), 0)
        twin.activated_at = self.now - timedelta(days=5)
        twin.current_state = "FADING"
        self.assertGreater(delivery_delay(twin, self.now), 0)

    def test_unknown_state_is_not_reactivated(self):
        twin = MagicMock(current_state="PAUSED", fading_policy_json=json.dumps(self.policy))
        ctx = MagicMock()
        ctx.__enter__.return_value.execute.return_value.scalar_one_or_none.return_value = twin
        with patch("services.core.decay.SessionLocal", return_value=ctx):
            with self.assertRaises(ValueError):
                compute_state(42)
        self.assertEqual(twin.current_state, "PAUSED")

    def test_expired_delivery_cancelled_but_crisis_delivered(self):
        self.policy.update(fade_start_days=42, maximum_days=84)
        twin = MagicMock(current_state="ACTIVE", activated_at=self.now - timedelta(days=7), fading_policy_json=json.dumps(self.policy))
        message = MagicMock(twin_id=42, is_crisis=False, profile_bound=True, status="pending")
        ctx = MagicMock()
        session = ctx.__enter__.return_value
        session.execute.return_value.scalar_one_or_none.return_value = message
        session.get.return_value = twin
        with patch("services.core.outbox_service.SessionLocal", return_value=ctx), \
             patch("services.core.outbox_service.datetime") as clock:
            clock.now.return_value = self.now
            self.assertIsNone(claim_next_delivery("telegram"))
        self.assertEqual(message.status, "cancelled")
        message.is_crisis = True
        message.attempts = 0
        with patch("services.core.outbox_service.SessionLocal", return_value=ctx), \
             patch("services.core.outbox_service.datetime") as clock:
            clock.now.return_value = self.now
            self.assertIsNotNone(claim_next_delivery("telegram"))


if __name__ == "__main__":
    unittest.main()
