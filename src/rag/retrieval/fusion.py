"""Reciprocal rank fusion: merge ranked lists using positions, not raw scores."""
from __future__ import annotations

from src.rag import config


def reciprocal_rank_fusion(rankings: dict[str, list[dict]], k: int = config.RRF_K) -> list[dict]:
    """rankings = {"dense": [...], "bm25": [...]}, each list best first.

    Every result gets <name>_rank (None if that retriever missed it) and rrf_score.
    """
    merged: dict[str, dict] = {}
    for name, hits in rankings.items():
        for rank, hit in enumerate(hits, start=1):
            item = merged.setdefault(
                hit["chunk_id"], {**{f"{n}_rank": None for n in rankings}, "rrf_score": 0.0})
            item.update({key: value for key, value in hit.items() if key not in item})
            item[f"{name}_rank"] = rank
            item["rrf_score"] += 1.0 / (k + rank)
    return sorted(merged.values(), key=lambda h: h["rrf_score"], reverse=True)
