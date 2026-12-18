"""ChromaDB wrapper. Every read/write is scoped by user_id: this is the isolation boundary."""
from __future__ import annotations

import chromadb
from chromadb.config import Settings

from src.rag import config

_clients: dict[str, chromadb.api.ClientAPI] = {}


def get_client():
    path = str(config.CHROMA_DIR)           # read at call time so tests can redirect it
    if path not in _clients:
        config.CHROMA_DIR.mkdir(parents=True, exist_ok=True)
        _clients[path] = chromadb.PersistentClient(
            path=path, settings=Settings(anonymized_telemetry=False))
    return _clients[path]


def get_collection():
    return get_client().get_or_create_collection(
        name=config.COLLECTION_NAME, metadata={"hnsw:space": "cosine"})


def _where(user_id: str, document_ids: list[str] | None = None) -> dict:
    if not user_id:
        raise ValueError("user_id is required.")      # never allow an unscoped query
    if document_ids:
        return {"$and": [{"user_id": user_id}, {"document_id": {"$in": document_ids}}]}
    return {"user_id": user_id}


def store_id(user_id: str, chunk_id: str) -> str:
    return f"{user_id}|{chunk_id}"


def document_exists(user_id: str, document_id: str) -> bool:
    got = get_collection().get(where=_where(user_id, [document_id]), limit=1, include=[])
    return bool(got["ids"])


def add_chunks(user_id: str, chunks: list[dict], embeddings: list[list[float]]) -> int:
    if len(chunks) != len(embeddings):
        raise ValueError("chunks and embeddings must have the same length.")
    if not chunks:
        return 0
    metas = []
    for c in chunks:
        m = dict(c["metadata"])
        m["user_id"] = user_id
        metas.append(m)
    get_collection().upsert(
        ids=[store_id(user_id, c["metadata"]["chunk_id"]) for c in chunks],
        embeddings=embeddings,
        documents=[c["text"] for c in chunks],
        metadatas=metas,
    )
    return len(chunks)


def query(user_id: str, embedding: list[float], n: int,
          document_ids: list[str] | None = None) -> list[dict]:
    where = _where(user_id, document_ids)        # validate scope BEFORE anything else
    col = get_collection()
    total = col.count()
    if total == 0:
        return []
    res = col.query(query_embeddings=[embedding], n_results=min(n, total),
                    where=where,
                    include=["documents", "metadatas", "distances"])
    out = []
    for i in range(len(res["ids"][0])):
        out.append({"text": res["documents"][0][i],
                    "metadata": res["metadatas"][0][i],
                    "distance": res["distances"][0][i]})
    return out


def list_chunks(user_id: str, document_ids: list[str] | None = None) -> list[dict]:
    """All of one user's chunks (used to build the per-user BM25 index)."""
    got = get_collection().get(where=_where(user_id, document_ids),
                               include=["documents", "metadatas"])
    return [{"text": t, "metadata": m} for t, m in zip(got["documents"], got["metadatas"])]


def list_documents(user_id: str) -> list[dict]:
    docs: dict[str, dict] = {}
    for c in list_chunks(user_id):
        m = c["metadata"]
        d = docs.setdefault(m["document_id"], {
            "document_id": m["document_id"], "title": m["title"],
            "source": m["source"], "page_count": m.get("page_count"), "chunks": 0})
        d["chunks"] += 1
    return sorted(docs.values(), key=lambda d: d["title"].lower())


def delete_document(user_id: str, document_id: str) -> None:
    get_collection().delete(where=_where(user_id, [document_id]))


def count(user_id: str) -> int:
    return len(get_collection().get(where=_where(user_id), include=[])["ids"])
