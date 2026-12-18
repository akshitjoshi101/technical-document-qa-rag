"""Local embeddings via fastembed (ONNX). Free, offline after the first download."""
from __future__ import annotations

from functools import lru_cache

from src.rag import config


@lru_cache(maxsize=1)
def _model():
    from fastembed import TextEmbedding
    config.MODEL_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    return TextEmbedding(model_name=config.EMBEDDING_MODEL,
                         cache_dir=str(config.MODEL_CACHE_DIR))


def embed_documents(texts: list[str]) -> list[list[float]]:
    if not texts:
        return []
    if any(not t or not t.strip() for t in texts):
        raise ValueError("Cannot embed empty text.")
    return [v.tolist() for v in _model().embed(texts, batch_size=config.EMBED_BATCH_SIZE)]


def embed_query(query: str) -> list[float]:
    if not query or not query.strip():
        raise ValueError("Query cannot be empty.")
    # BGE models retrieve better when the *query* (not the passages) has this prefix.
    return next(iter(_model().embed([config.BGE_QUERY_PREFIX + query]))).tolist()
