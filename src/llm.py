"""Єдина точка виклику LLM для генерації, HyDE і LLM-судді.

Модель працює локально через Ollama (без інтернету): qwen3:4b-instruct (за замовчуванням)
або qwen3:0.6b. Тег qwen3:4b в Ollama — це Qwen3-4B-Thinking-2507, яка міркує завжди
і ігнорує think=False, тому для RAG беремо instruct-версію тієї ж моделі.

Модель за замовчуванням задається змінною RAG_LLM, адреса сервера Ollama — OLLAMA_HOST.
"""
import os
import re
from functools import lru_cache

LLM_MODELS = ("qwen3:4b-instruct", "qwen3:0.6b")
DEFAULT_MODEL = LLM_MODELS[0]
OLLAMA_NUM_CTX = 8192

_THINK = re.compile(r"<think>.*?</think>", re.DOTALL)


def default_model() -> str:
    return os.environ.get("RAG_LLM") or DEFAULT_MODEL


@lru_cache(maxsize=1)
def _ollama_client():
    import ollama
    return ollama.Client(host=os.environ.get("OLLAMA_HOST"))


@lru_cache(maxsize=1)
def _ollama_client():
    import ollama
    return ollama.Client(host=os.environ.get("OLLAMA_HOST"))


def generate(
        prompt: str, 
        system: str | None = None, 
        model: str | None = None,
        temperature: float = 0.2, 
        max_tokens: int = 768
    ) -> str:
    """Повертає текст відповіді моделі без блоку міркувань."""
    messages = [{"role": "system", "content": system}] if system else []
    messages.append({"role": "user", "content": prompt})
    response = _ollama_client().chat(
        model=model or default_model(), messages=messages, think=False,  # режим міркувань qwen3 вимкнено
        options={"temperature": temperature, "num_predict": max_tokens, "num_ctx": OLLAMA_NUM_CTX},
    )
    # qwen3 інколи лишає порожній <think></think> навіть з think=False.
    return _THINK.sub("", response.message.content or "").strip()
