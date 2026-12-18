"""Cross-encoder reranking (local, ONNX). Reads question and chunk together."""
from __future__ import annotations

import math
from functools import lru_cache

from src.rag import config


@lru_cache(maxsize=1)
def _model():
    from fastembed.rerank.cross_encoder import TextCrossEncoder
    config.MODEL_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    return TextCrossEncoder(model_name=config.RERANK_MODEL,
                            cache_dir=str(config.MODEL_CACHE_DIR))


def score_pairs(query: str, texts: list[str]) -> list[float]:
    return [float(s) for s in _model().rerank(query, texts)]


def _sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-max(-50.0, min(50.0, x))))


def rerank(query: str, hits: list[dict], k: int = config.TOP_K) -> list[dict]:
    """Best k hits. rerank_score is squashed to 0..1 (not a calibrated probability)."""
    if not hits:
        return []
    scores = score_pairs(query, [f"{h['metadata']['title']}\n{h['text']}" for h in hits])
    scored = [{**h, "rerank_score": _sigmoid(s), "rerank_logit": s}
              for h, s in zip(hits, scores)]
    scored.sort(key=lambda h: h["rerank_logit"], reverse=True)
    pool_above = sum(h["rerank_logit"] >= config.MIN_RERANK_LOGIT for h in scored)
    # pool numbers let the live panel estimate recall without an answer key
    return [{**h, "pool_size": len(scored), "pool_above": pool_above} for h in scored[:k]]
