"""Deterministic check of the [1]..[n] citation tags in an answer."""
from __future__ import annotations

import re

_TAG = re.compile(r"\[(\d+(?:\s*,\s*\d+)*)\]")


def normalize_citations(answer: str) -> str:
    """Some models write 【1】 or 【1†L3】 instead of [1]."""
    return re.sub(r"【\s*(\d+)[^】]*】", r"[\1]", answer)


def validate_citations(answer: str, chunks: list[dict]) -> dict:
    numbers = sorted({int(n) for group in _TAG.findall(answer) for n in group.split(",")})
    invalid = [n for n in numbers if not 1 <= n <= len(chunks)]
    errors = []
    if not numbers:
        errors.append("The answer has no citations.")
    if invalid:
        errors.append(f"Citations point to sources that do not exist: {invalid}")
    return {
        "valid": not errors,
        "errors": errors,
        "cited_numbers": [n for n in numbers if n not in invalid],
        "cited_chunk_ids": [chunks[n - 1]["chunk_id"] for n in numbers if n not in invalid],
    }
