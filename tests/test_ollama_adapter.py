import unittest
from unittest.mock import MagicMock, patch

from services.core.ollama_client import OllamaClient, DEFAULT_LANGUAGE_MODEL


class OllamaAdapterTests(unittest.TestCase):
    def test_yandex_preserves_system_content_in_supported_role(self):
        messages = [{'role': 'system', 'content': 'Правила'}, {'role': 'user', 'content': 'Привет'}]
        client = OllamaClient()
        client._client = MagicMock()
        client.chat(model=DEFAULT_LANGUAGE_MODEL, messages=messages)
        forwarded = client._client.chat.call_args.kwargs['messages']
        self.assertEqual(forwarded[0]['role'], 'user')
        self.assertIn('Правила', forwarded[0]['content'])
        self.assertEqual(forwarded[1], messages[1])
        self.assertEqual(messages[0]['role'], 'system')

    def test_other_models_keep_system_role(self):
        client = OllamaClient()
        client._client = MagicMock()
        messages = [{'role': 'system', 'content': 'Правила'}]
        client.chat(model='qwen3:8b', messages=messages)
        self.assertEqual(client._client.chat.call_args.kwargs['messages'], messages)


if __name__ == '__main__':
    unittest.main()