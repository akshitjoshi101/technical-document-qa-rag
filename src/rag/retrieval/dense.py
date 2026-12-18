"""Dense (embedding) retrieval, always scoped to one user."""
from __future__ import annotations

from src.rag import config
from src.rag.embeddings.embedder import embed_query
from src.rag.vectorstore import chroma_store


def dense_search(query: str, user_id: str, k: int = config.RETRIEVE_K,
                 document_ids: list[str] | None = None) -> list[dict]:
    hits = chroma_store.query(user_id, embed_query(query), k, document_ids)
    for h in hits:
        h["chunk_id"] = h["metadata"]["chunk_id"]
        h["dense_score"] = 1.0 - h["distance"]      # cosine similarity
    return hits
