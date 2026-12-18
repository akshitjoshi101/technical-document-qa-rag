"""The one retrieval entry point: dense + BM25 -> fusion -> rerank -> top k."""
from __future__ import annotations

from src.rag import config
from src.rag.retrieval.bm25 import bm25_search
from src.rag.retrieval.dense import dense_search
from src.rag.retrieval.fusion import reciprocal_rank_fusion
from src.rag.retrieval.reranker import rerank


def retrieve(query: str, user_id: str, k: int = config.TOP_K) -> list[dict]:
    if not query or not query.strip():
        raise ValueError("Query cannot be empty.")
    if k <= 0:
        raise ValueError("k must be greater than zero.")
    candidates = reciprocal_rank_fusion({
        "dense": dense_search(query, user_id, k=config.RETRIEVE_K),
        "bm25": bm25_search(query, user_id, k=config.RETRIEVE_K),
    })
    return rerank(query, candidates, k)
