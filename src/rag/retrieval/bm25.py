"""Keyword (BM25) retrieval over one user's chunks.

Catches exact terms that embeddings can blur: part names, model numbers, tags
such as Cyclone_Inlet_Draft.
"""
from __future__ import annotations

import re

from rank_bm25 import BM25Okapi

from src.rag import config
from src.rag.vectorstore import chroma_store

_STOPWORDS = frozenset(
    "a an and are as at be by can do does for from how i in is it of on or "
    "should that the this to was what when where which why will with".split())


def tokenize(text: str) -> list[str]:
    """Lowercase words and numbers; underscores and hyphens split words."""
    return [t for t in re.findall(r"[a-z0-9]+", text.lower()) if t not in _STOPWORDS]


def bm25_search(query: str, user_id: str, k: int = config.RETRIEVE_K) -> list[dict]:
    # Built per query: simple and never stale. Fine for a few thousand chunks.
    chunks = chroma_store.list_chunks(user_id)
    terms = tokenize(query)
    if not chunks or not terms:
        return []
    corpus = [tokenize(f"{c['metadata']['title']} {c['text']}") for c in chunks]
    scores = BM25Okapi(corpus).get_scores(terms)

    wanted = set(terms)
    # keep only chunks that share a word (BM25 scores can be 0 or negative on tiny corpora)
    matches = [i for i, words in enumerate(corpus) if wanted.intersection(words)]
    matches.sort(key=lambda i: scores[i], reverse=True)
    return [{**chunks[i], "chunk_id": chunks[i]["metadata"]["chunk_id"],
             "bm25_score": float(scores[i])} for i in matches[:k]]
