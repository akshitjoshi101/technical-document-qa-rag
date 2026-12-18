"""LLM access through any OpenAI-compatible endpoint (default: Groq free tier, open-weight models)."""
from __future__ import annotations

import re

from src.rag import config


class LLMError(RuntimeError):
    pass


def generate(system: str, user: str, temperature: float = config.LLM_TEMPERATURE,
             max_tokens: int = config.LLM_MAX_TOKENS, model: str | None = None) -> str:
    model = model or config.LLM_MODEL
    # gpt-oss reasons before answering; "low" saves free-tier tokens
    extra = {"reasoning_effort": "low"} if "gpt-oss" in model else None
    if not config.LLM_API_KEY:
        raise LLMError("LLM_API_KEY is not set. Copy .env.example to .env and add your key.")
    from openai import OpenAI, OpenAIError

    client = OpenAI(api_key=config.LLM_API_KEY, base_url=config.LLM_BASE_URL,
                    timeout=config.LLM_TIMEOUT_S, max_retries=3)   # retries 429/5xx with backoff
    try:
        resp = client.chat.completions.create(
            model=model, temperature=temperature, max_tokens=max_tokens, extra_body=extra,
            messages=[{"role": "system", "content": system},
                      {"role": "user", "content": user}])
    except OpenAIError as exc:
        message = f"{type(exc).__name__}: {exc}"
        if exc.__cause__ is not None:          # the real reason behind "Connection error."
            message += f" (cause: {type(exc.__cause__).__name__}: {exc.__cause__})"
        raise LLMError(message.replace(config.LLM_API_KEY, "<api-key>")) from exc

    text = (resp.choices[0].message.content or "").strip()
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()  # reasoning models
    if not text:
        raise LLMError("The model returned an empty response.")
    return text
