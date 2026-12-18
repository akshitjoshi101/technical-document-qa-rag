"""Label-free indicators for a live question. They are ESTIMATES, not true precision@k or recall@k:
those need known correct chunks and are computed by the offline evaluation.

A chunk counts as "relevant" here when its rerank logit reaches MIN_RERANK_LOGIT.
"""
from __future__ import annotations

from src.rag import config


def live_metrics(chunks: list[dict], verdict: dict | None = None) -> dict:
    """faithfulness and answer_relevance come from the LLM judge and are None when it did
    not run (refused earlier, error, or GROUNDING_CHECK=false)."""
    verdict = verdict or {}
    faithfulness = verdict.get("faithfulness")
    flags = [c["rerank_logit"] >= config.MIN_RERANK_LOGIT for c in chunks]
    above = sum(flags)
    first = next((rank for rank, ok in enumerate(flags, start=1) if ok), None)

    pool_above = chunks[0].get("pool_above") if chunks else None
    recall = None                      # relevant-looking chunks in the top 5 / in all reranked candidates
    if pool_above is not None:
        recall = round(above / pool_above, 3) if pool_above else 0.0

    return {
        "chunks_retrieved": len(chunks),
        "chunks_cited": sum(c["cited"] for c in chunks),
        "chunks_above_relevance_threshold": above,
        "top_rerank_score": round(chunks[0]["rerank_score"], 3) if chunks else 0.0,
        "precision_estimate": round(above / len(chunks), 3) if chunks else 0.0,
        "recall_estimate": recall,
        "hit": bool(above),
        "mrr_estimate": round(1 / first, 3) if first else 0.0,
        "candidates_scored": chunks[0].get("pool_size") if chunks else None,
        "faithfulness": None if faithfulness is None else round(faithfulness, 3),
        "answer_relevance": verdict.get("answer_relevance"),
    }
