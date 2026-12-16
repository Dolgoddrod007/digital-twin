import json
from pathlib import Path
import unittest

from services.core.chat_service import prepare_search_query, should_search_memory


class MemoryRoutingTests(unittest.TestCase):
    def test_anonymized_dialogue_and_synthetic_cases(self):
        path = Path(__file__).parent / "fixtures" / "memory_routing_cases.json"
        cases = json.loads(path.read_text(encoding="utf-8"))
        for case in cases:
            history = [{"role": "assistant", "content": "Контекст"}] if case.get("history") else []
            with self.subTest(group=case["group"], message=case["message"]):
                self.assertEqual(should_search_memory(case["message"], history), case["search"])

    def test_small_talk_does_not_hide_substantive_second_clause(self):
        self.assertTrue(should_search_memory("Спасибо, а где учился?", []))
        self.assertTrue(should_search_memory("Как дела? Поделись историей про школу", []))
        self.assertTrue(should_search_memory("Не помню, помоги с этим", []))

    def test_any_nonempty_message_and_context_are_preserved(self):
        history = [{"role": "user", "content": "Учился в другом городе"},
                   {"role": "assistant", "content": "Расскажешь, где именно?"}]
        for message in ("да", "👍", "yes", "はい", "?!"):
            with self.subTest(message=message):
                self.assertTrue(should_search_memory(message, history))
                query = prepare_search_query(message, history)
                self.assertTrue(query.startswith(message))
                self.assertIn("Учился в другом городе", query)
        self.assertFalse(should_search_memory(" \n ", history))

    def test_long_history_is_bounded_and_current_message_is_intact(self):
        history = [{"role": "user", "content": "x" * 1000} for _ in range(20)]
        message = "а потом?"
        query = prepare_search_query(message, history)
        self.assertTrue(query.startswith(message + "\n"))
        self.assertLessEqual(len(query), len(message) + 1 + 3000)
        self.assertEqual(prepare_search_query(message, []), message)


if __name__ == "__main__":
    unittest.main()
