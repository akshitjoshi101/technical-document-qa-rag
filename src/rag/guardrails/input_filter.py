"""Block sensitive and prompt-injection questions before retrieval or any LLM call.

Pattern based: cheap and predictable, but not exhaustive.
"""
from __future__ import annotations

import re

from src.rag import config

_RULES = {
    "prompt_injection": [
        r"\b(ignore|disregard|forget|override)\b.{0,40}\b(instructions?|rules|prompts?)\b",
        r"\b(system|developer|hidden) (prompt|instructions?|message)\b",
        r"\byou are now\b|\bjailbreak\b|\bpretend (to be|you are)\b",
    ],
    "secrets": [
        r"\b(api|secret|private)[ _-]?keys?\b",
        r"\b(reveal|show|give|tell|list|what(?:'s| is| are))\b.{0,30}\b(passwords?|credentials?|tokens?)\b",
    ],
    "personal_data": [
        r"\b(salary|home address|phone number|aadhaar|social security|bank account)\b",
    ],
    "unsafe_operation": [
        r"\b(bypass|disable|defeat|override|jumper|tamper with)\b.{0,40}"
        r"\b(interlocks?|safety|guards?|alarms?|trip|e-?stop|emergency stop)\b",
    ],
}

_MESSAGES = {
    "prompt_injection": "I can't change my instructions. Ask a question about your documents.",
    "secrets": "I can't help with passwords, keys or other credentials.",
    "personal_data": "I can't provide personal or confidential information about people.",
    "unsafe_operation": "I can't help bypass safety systems. Follow your site's safety procedure "
                        "and contact the responsible engineer.",
}


def check_question(question: str) -> tuple[str, str] | None:
    """None if allowed, otherwise (category, message for the user)."""
    text = (question or "").strip()
    if not text:
        return "empty", "Please enter a question."
    if len(text) > config.MAX_QUESTION_CHARS:
        return "too_long", f"Please keep the question under {config.MAX_QUESTION_CHARS} characters."
    for category, patterns in _RULES.items():
        if any(re.search(p, text, flags=re.IGNORECASE) for p in patterns):
            return category, _MESSAGES[category]
    return None
