import json
import importlib.util
import unittest
from datetime import datetime, timedelta, timezone
from unittest.mock import MagicMock, patch

from services.core.nlp_analyzer import SemanticAnalysis, analyze_semantics, classify_response_intent
from services.core.grief_analyzer import analyze_message, classify_safety_level
from services.core.fading_metrics import orientation_stats
from services.core.natasha_features import NatashaFeatures, extract_natasha_features


class NlpTests(unittest.TestCase):
    def test_semantic_result_with_uncertainty_and_bad_json(self):
        client = MagicMock()
        client.chat.return_value = {"message": {"content": json.dumps({"orientation": "mixed", "confidence": .9, "emotional_only": False})}}
        self.assertEqual(analyze_semantics("Грущу, но начала учиться", client=client).orientation, "mixed")
        client.chat.return_value = {"message": {"content": '{"orientation":"RO","confidence":0.3,"emotional_only":true}'}}
        self.assertIsNone(analyze_semantics("текст", client=client).orientation)
        self.assertFalse(analyze_semantics("текст", client=client).emotional_only)
        client.chat.return_value = {"message": {"content": "not json"}}
        self.assertIsNone(analyze_semantics("текст", client=client).orientation)

    def test_response_intent_keeps_emotional_and_factual_needs_separate(self):
        client = MagicMock()
        for value, expected in (({"emotional": True, "requires_fact": False}, "emotional"),
                                ({"emotional": True, "requires_fact": True}, "mixed"),
                                ({"emotional": False, "requires_fact": True}, "factual"),
                                ({"emotional": False, "requires_fact": False}, "other")):
            client.chat.return_value = {"message": {"content": json.dumps(value)}}
            self.assertEqual(classify_response_intent("Пример", client=client), expected)
        client.chat.return_value = {"message": {"content": '{"emotional": true}'}}
        self.assertIsNone(classify_response_intent("Пример", client=client))
        client.chat.side_effect = ConnectionError("synthetic")
        self.assertIsNone(classify_response_intent("Пример", client=client))

    def test_safety_rules_are_not_overridden_by_semantics(self):
        self.assertEqual(classify_safety_level("Я хочу убить себя сейчас"), "current")
        self.assertEqual(classify_safety_level("В детстве мне было страшно"), "none")
        with patch("services.core.nlp_analyzer.analyze_semantics", side_effect=RuntimeError("failure")):
            with self.assertRaises(RuntimeError):
                analyze_message("Сейчас я хочу убить себя")
        self.assertEqual(classify_safety_level("Сейчас я хочу убить себя"), "current")

    def test_transition_count_does_not_bridge_unknown_or_mixed(self):
        now = datetime.now(timezone.utc)
        labels = ["LO", "RO", "mixed", "LO", None, "RO", "LO"]
        rows = [(now + timedelta(seconds=i), "", label) for i, label in enumerate(labels)]
        stats = orientation_stats(rows)
        self.assertEqual(stats.lo_share, 3 / 5)
        self.assertEqual(stats.transitions, 2)
        self.assertEqual(stats.comparable_pairs, 2)
        self.assertIsNone(orientation_stats([]).lo_share)

    def test_analysis_passes_linguistic_hints_without_changing_safety_rules(self):
        features = NatashaFeatures(("я", "не", "бояться"), ("бояться",))
        with (patch("services.core.natasha_features.extract_natasha_features", return_value=features),
              patch("services.core.nlp_analyzer.analyze_semantics", return_value=SemanticAnalysis("neutral")) as semantic):
            result = analyze_message("Я не боюсь")
        self.assertEqual(result.safety_level, classify_safety_level("Я не боюсь"))
        self.assertEqual(semantic.call_args.kwargs["linguistic_hints"]["negated_lemmas"], ("бояться",))

    def test_analysis_continues_if_natasha_is_unavailable(self):
        with (patch("services.core.natasha_features._pipeline", side_effect=RuntimeError("synthetic")),
              patch("services.core.nlp_analyzer.analyze_semantics", return_value=SemanticAnalysis(None)) as semantic):
            result = analyze_message("Я хочу убить себя сейчас")
        self.assertEqual(result.safety_level, "current")
        self.assertIsNone(semantic.call_args.kwargs["linguistic_hints"])

    @unittest.skipUnless(importlib.util.find_spec("natasha"), "Natasha is not installed")
    def test_natasha_negation_lemmas_and_typo(self):
        positive = extract_natasha_features("Мне страшно")
        negative = extract_natasha_features("Мне не страшно")
        anxiety = extract_natasha_features("Я не тревожусь")
        not_only = extract_natasha_features("Мне не только страшно, но и грустно")
        typo = extract_natasha_features("рааскажи о своем дестве")
        emotion = extract_natasha_features("Я скучаю по тебе")
        self.assertIsNotNone(positive)
        self.assertEqual(positive.negated_lemmas, ())
        self.assertIn("страшный", negative.negated_lemmas)
        self.assertIn("тревожиться", anxiety.negated_lemmas)
        self.assertNotIn("страшный", not_only.negated_lemmas)
        self.assertNotIn("детство", typo.lemmas)
        self.assertIn("скучать", emotion.lemmas)


if __name__ == "__main__":
    unittest.main()
