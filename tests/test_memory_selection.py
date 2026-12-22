import math
import os
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

os.environ.setdefault("DB_USER", "synthetic")
os.environ.setdefault("DB_PASSWORD", "synthetic")
os.environ.setdefault("DB_NAME", "synthetic")

from services.core.chat_service import (_select_vector_memories, _build_context_messages,
                                        retrieve)


def row(index, similarity):
    return SimpleNamespace(id=index, content=f"Тестовый фрагмент {index}",
        distance=1.0-similarity, embedding_model="model", source_type="uploaded_material",
        source_author=None, source_date=None)


class AdaptiveMemoryTests(unittest.TestCase):
    def test_selects_three_when_fourth_is_not_close(self):
        values = [row(i, score) for i, score in enumerate([.91, .82, .72, .60, .58], 1)]
        result = _select_vector_memories(values, 3, 5, .35, .05)
        self.assertEqual([m.memory_id for m in result], [1, 2, 3])

    def test_selects_up_to_five_near_ties_and_respects_threshold(self):
        values = [row(i, score) for i, score in enumerate([.9, .8, .70, .68, .66], 1)]
        self.assertEqual(len(_select_vector_memories(values, 3, 5, .35, .05)), 5)
        self.assertEqual(len(_select_vector_memories(values, 3, 5, .69, .05)), 3)
        self.assertEqual(len(_select_vector_memories(values, 3, 5, .67, .05)), 4)
        self.assertEqual(len(_select_vector_memories(values, 3, 5, .95, .05)), 0)

    def test_invalid_similarity_never_selected(self):
        values = [row(1, .9), row(2, float('nan')), row(3, .7)]
        selected = _select_vector_memories(values, 3, 5, .35, .05)
        self.assertEqual([m.memory_id for m in selected], [1, 3])

    def test_retrieve_uses_adaptive_default_and_explicit_fixed_cap(self):
        values = [row(i, score) for i, score in enumerate([.9, .8, .70, .68, .66], 1)]
        session = MagicMock()
        session.execute.side_effect = lambda _: MagicMock(all=lambda: values, first=lambda: (1,))
        context = MagicMock(); context.__enter__.return_value = session
        client = MagicMock(); client.embeddings.return_value = {"embedding": [1.0, 0.0]}
        with (patch.dict(os.environ, {"MEMORY_BASE_COUNT": "3", "MEMORY_MAX_COUNT": "5",
                                     "MEMORY_EXTRA_SIMILARITY_GAP": "0.05"}),
              patch("services.core.chat_service.SessionLocal", return_value=context),
              patch("services.core.chat_service.get_ollama_client", return_value=client)):
            self.assertEqual(len(retrieve("тест", 1).memories), 5)
            self.assertEqual(len(retrieve("тест", 1, k=2).memories), 2)
            self.assertEqual(len(retrieve("тест", 1, k=0).memories), 0)
            statements = [call.args[0] for call in session.execute.call_args_list]
            self.assertEqual(statements[0]._limit_clause.value, 5)
            self.assertEqual(statements[2]._limit_clause.value, 2)

    def test_five_small_memories_fit_default_memory_budget(self):
        values = [row(i, .70) for i in range(1, 6)]
        memories = _select_vector_memories(values, 3, 5, .35, .05)
        messages = _build_context_messages("Общие инструкции", [], "Вопрос", memories, None)
        system = "\n".join(m["content"] for m in messages if m["role"] == "system")
        for i in range(1, 6): self.assertIn(f"Тестовый фрагмент {i}", system)


if __name__ == "__main__": unittest.main()
