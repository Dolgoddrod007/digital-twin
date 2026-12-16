import math
import unittest

from services.core.fading_formula import FormulaConfig, availability, phase_for, response_delay
from services.core.chat_service import _profile_terms, _term_overlap, should_search_memory


class FormulaTests(unittest.TestCase):
    def setUp(self):
        # Synthetic parameters used only in tests, not prescribed clinical values.
        self.cfg = FormulaConfig(42, 84, 0.6, 0.7, 0.35, 0, 3600, 2)

    def test_formula_boundaries_and_pre_fade_caveat(self):
        self.assertEqual(availability(84, 0.5, 1, self.cfg), 0)
        self.assertEqual(availability(100, 0.5, 1, self.cfg), 0)
        # The literal spec does not imply full availability before day 42.
        self.assertAlmostEqual(availability(0, 0.5, 1, self.cfg), 0.8)

    def test_monotonic_for_fixed_inputs_and_time_cap(self):
        values = [availability(day, 0.4, 0.8, self.cfg) for day in range(85)]
        self.assertTrue(all(0 <= value <= 1 for value in values))
        self.assertTrue(all(a >= b for a, b in zip(values, values[1:])))
        for day, value in enumerate(values):
            x = max(0, min(1, (day - 42) / 42))
            self.assertLessEqual(value, 1 - x * x * (3 - 2 * x) + 1e-12)

    def test_w_increase_cannot_increase_availability(self):
        self.assertGreaterEqual(availability(50, 0.1, 0.8, self.cfg), availability(50, 0.9, 0.8, self.cfg))

    def test_one_way_phase_and_delay_bounds(self):
        self.assertEqual(phase_for(0.95, 10, "FADING", self.cfg), "FADING")
        self.assertEqual(phase_for(0.95, 10, "FAREWELL", self.cfg), "FAREWELL")
        self.assertEqual(phase_for(0.95, 84, "ACTIVE", self.cfg), "LOCKED")
        self.assertEqual(response_delay(1, self.cfg), 0)
        self.assertEqual(response_delay(0, self.cfg), 3600)

    def test_missing_and_invalid_metrics_are_not_silently_interpreted(self):
        for w, osc in [(math.nan, 0.5), (0.5, 1.1)]:
            with self.assertRaises(ValueError):
                availability(1, w, osc, self.cfg)


class SearchRoutingTests(unittest.TestCase):
    def test_misspelled_mixed_recall_routes_to_search(self):
        self.assertTrue(should_search_memory("вот бы снова встретиться, но так много дел? рааскажи о своем дестве", []))
        self.assertTrue(should_search_memory("Привет", []))

    def test_one_missing_letter_can_match_questionnaire_terms(self):
        self.assertGreater(_term_overlap(_profile_terms("дестве"), _profile_terms("детстве")), 0)


if __name__ == "__main__":
    unittest.main()
