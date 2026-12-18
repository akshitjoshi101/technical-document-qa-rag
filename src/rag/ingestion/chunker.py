"""Chunking. Chunks never cross page boundaries so every chunk has an exact page citation."""
from __future__ import annotations

from langchain_text_splitters import RecursiveCharacterTextSplitter

from src.rag import config


def make_chunk_id(document_id: str, page: int, index: int) -> str:
    """Stable, human-readable, globally unique: <doc-slug>-<hash8>_p003_c002"""
    return f"{document_id}_p{page:03d}_c{index:02d}"


def chunk_documents(documents: list[dict],
                    chunk_size: int = config.CHUNK_SIZE,
                    chunk_overlap: int = config.CHUNK_OVERLAP,
                    min_chars: int = config.MIN_CHUNK_CHARS) -> list[dict]:
    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than zero.")
    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be non-negative and smaller than chunk_size.")

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
        add_start_index=True,
    )

    chunks: list[dict] = []
    for doc in documents:
        meta = doc["metadata"]
        pieces = [p for p in splitter.create_documents([doc["text"]])
                  if len(p.page_content.strip()) >= min_chars]
        for index, piece in enumerate(pieces, start=1):
            m = meta.copy()
            m["chunk_id"] = make_chunk_id(m["document_id"], m["page"], index)
            m["chunk_index"] = index
            m["start_index"] = piece.metadata["start_index"]
            m["char_count"] = len(piece.page_content)
            text = piece.page_content.strip()
            chunks.append({
                "text": text,
                # Embedding input carries the document title: it disambiguates
                # look-alike documents (dust cyclone vs. weather cyclone).
                "embed_text": f"{m['title']}\n{text}",
                "metadata": m,
            })
    return chunks
