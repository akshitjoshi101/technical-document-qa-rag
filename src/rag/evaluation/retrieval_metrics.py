"""Chunk-level retrieval metrics against hand-labelled evidence.

A gold item is (source file, page, short evidence phrase). A retrieved chunk is
relevant if it is from that file and page and contains the phrase. Matching by
phrase instead of chunk_id keeps the labels valid after re-chunking.
"""
from __future__ import annotations

import re
import unicodedata


def normalize(text: str) -> str:
    """Letters and digits only, so line breaks and hyphenation do not matter."""
    return re.sub(r"[^a-z0-9]", "", unicodedata.normalize("NFKC", text).lower())


def matches(chunk: dict, gold: dict) -> bool:
    meta = chunk["metadata"]
    return (meta["source"] == gold["source"] and meta["page"] == gold["page"]
            and normalize(gold["evidence"]) in normalize(chunk["text"]))


def score(retrieved: list[dict], gold: list[dict], k: int = 5) -> dict:
    if k <= 0:
        raise ValueError("k must be greater than zero.")
    if not gold:
        raise ValueError("gold cannot be empty.")
    top = retrieved[:k]
    relevant = [any(matches(c, g) for g in gold) for c in top]
    found = sum(any(matches(c, g) for c in top) for g in gold)
    first = next((rank for rank, ok in enumerate(relevant, start=1) if ok), None)
    return {
        "precision": sum(relevant) / k,
        "recall": found / len(gold),          # share of gold evidence items found
        "hit": int(found > 0),
        "mrr": 1 / first if first else 0.0,
    }
