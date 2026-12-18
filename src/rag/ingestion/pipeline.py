"""load -> clean -> chunk -> embed -> store, for one PDF and one user."""
from __future__ import annotations

from pathlib import Path
from typing import Callable

from src.rag import config
from src.rag.embeddings.embedder import embed_documents
from src.rag.ingestion.chunker import chunk_documents
from src.rag.ingestion.cleaner import clean_documents
from src.rag.ingestion.loader import load_pdf
from src.rag.vectorstore import chroma_store


def ingest_pdf(pdf_path: str | Path, user_id: str, display_name: str | None = None,
               on_progress: Callable[[str], None] | None = None) -> dict:
    """Returns {status, document_id, title, source, pages, chunks, detail}.

    status: indexed | already_indexed | no_text | failed
    """
    say = on_progress or (lambda _msg: None)
    name = display_name or Path(pdf_path).name
    try:
        say("reading")
        pages = load_pdf(pdf_path, display_name=name)
        if not pages:
            return {"status": "no_text", "source": name, "document_id": None, "title": name,
                    "pages": 0, "chunks": 0,
                    "detail": "No extractable text (scanned PDF? OCR is out of scope)."}

        doc_id = pages[0]["metadata"]["document_id"]
        title = pages[0]["metadata"]["title"]
        if chroma_store.document_exists(user_id, doc_id):
            return {"status": "already_indexed", "source": name, "document_id": doc_id,
                    "title": title, "pages": len(pages), "chunks": 0,
                    "detail": "Identical file already indexed for this user."}

        say("cleaning")
        cleaned = clean_documents(pages)
        say("chunking")
        chunks = chunk_documents(cleaned)
        if not chunks:
            return {"status": "no_text", "source": name, "document_id": doc_id, "title": title,
                    "pages": len(pages), "chunks": 0, "detail": "No usable text after cleaning."}

        stored = 0
        for i in range(0, len(chunks), config.EMBED_BATCH_SIZE):
            batch = chunks[i:i + config.EMBED_BATCH_SIZE]
            say(f"embedding {min(i + len(batch), len(chunks))}/{len(chunks)}")
            vectors = embed_documents([c["embed_text"] for c in batch])
            stored += chroma_store.add_chunks(user_id, batch, vectors)

        return {"status": "indexed", "source": name, "document_id": doc_id, "title": title,
                "pages": len(pages), "chunks": stored, "detail": ""}
    except Exception as exc:  # surfaced to the UI; never crash the caller
        return {"status": "failed", "source": name, "document_id": None, "title": name,
                "pages": 0, "chunks": 0, "detail": f"{type(exc).__name__}: {exc}"}


def ingest_folder(folder: str | Path, user_id: str,
                  on_progress: Callable[[str], None] | None = None) -> list[dict]:
    results = []
    for pdf in sorted(Path(folder).glob("*.pdf")):
        if on_progress:
            on_progress(f"== {pdf.name}")
        results.append(ingest_pdf(pdf, user_id, on_progress=on_progress))
    return results
