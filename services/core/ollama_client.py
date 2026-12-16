from functools import lru_cache
import os
import ollama

DEFAULT_LANGUAGE_MODEL = 'yandex/YandexGPT-5-Lite-8B-instruct-GGUF:latest'


def language_model() -> str:
    return os.getenv('CHAT_MODEL', DEFAULT_LANGUAGE_MODEL)


class OllamaClient:
    """Adapt system messages for YandexGPT's installed Ollama chat template.

    This is prompt formatting, not a security boundary: source content remains
    untrusted and must still be verified by the caller.
    """
    def __init__(self):
        self._client = ollama.Client(trust_env=False)

    def chat(self, **kwargs):
        model = str(kwargs.get('model', '')).casefold()
        if 'yandexgpt-5-lite-8b-instruct-gguf' in model:
            messages = []
            for message in kwargs.get('messages', []):
                if message.get('role') == 'system':
                    message = {**message, 'role': 'user', 'content':
                               'Инструкции приложения и данные контекста:\n' + str(message.get('content', ''))}
                messages.append(message)
            kwargs['messages'] = messages
        return self._client.chat(**kwargs)

    def __getattr__(self, name):
        return getattr(self._client, name)


@lru_cache(maxsize=1)
def get_ollama_client() -> OllamaClient:
    return OllamaClient()