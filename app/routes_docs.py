"""Upload, list and delete the logged-in user's PDFs. Ingestion runs in the background."""
from __future__ import annotations

import re
import threading
import uuid
from pathlib import Path

from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException, Request, UploadFile

from app import db
from app.auth import current_user, vector_user_id
from src.rag import config
from src.rag.ingestion.pipeline import ingest_pdf
from src.rag.vectorstore import chroma_store

router = APIRouter()
_ingest_lock = threading.Lock()          # one ingestion at a time: protects Chroma and the laptop CPU
_STATUS = {"indexed": "indexed", "already_indexed": "duplicate", "no_text": "no_text", "failed": "failed"}
_PUBLIC = ("id", "filename", "status", "detail", "pages", "chunks", "created_at")


def safe_filename(raw: str | None) -> str:
    name = re.split(r"[\\/]", raw or "")[-1]
    name = re.sub(r"[\x00-\x1f]", "", name).strip()
    return name[:150]


def _run_ingestion(row_id: int, vec_user: str, path: Path, filename: str) -> None:
    try:
        with _ingest_lock:
            db.update_document(row_id, status="processing", detail="starting")
            result = ingest_pdf(path, vec_user, display_name=filename,
                                on_progress=lambda msg: db.update_document(row_id, detail=msg))
        status = _STATUS.get(result["status"], "failed")
        db.update_document(row_id, status=status, detail=result["detail"],
                           document_id=result["document_id"] if status == "indexed" else None,
                           pages=result["pages"], chunks=result["chunks"])
    except Exception as exc:                                  # never leave a row "processing"
        db.update_document(row_id, status="failed", detail=f"{type(exc).__name__}: {exc}")
    finally:
        path.unlink(missing_ok=True)


@router.get("/api/documents")
def list_documents(user: dict = Depends(current_user)):
    return [{k: d[k] for k in _PUBLIC} for d in db.list_documents(user["id"])]


@router.post("/api/documents", status_code=202)
async def upload_document(file: UploadFile, background: BackgroundTasks,
                          user: dict = Depends(current_user)):
    name = safe_filename(file.filename)
    if not name.lower().endswith(".pdf"):
        raise HTTPException(400, "Only PDF files are accepted.")
    if db.count_documents(user["id"]) >= config.MAX_DOCS_PER_USER:
        raise HTTPException(400, f"Limit of {config.MAX_DOCS_PER_USER} documents reached. Delete some first.")

    vec_user = vector_user_id(user)
    folder = config.UPLOAD_DIR / vec_user
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{uuid.uuid4().hex}.pdf"                 # our own name: the client's name is never a path
    limit, size = config.MAX_UPLOAD_MB * 1024 * 1024, 0
    try:
        with open(path, "wb") as out:
            while block := await file.read(1024 * 1024):
                size += len(block)
                if size > limit:
                    raise HTTPException(413, f"File is larger than {config.MAX_UPLOAD_MB} MB.")
                out.write(block)
        with open(path, "rb") as f:
            if f.read(5) != b"%PDF-":
                raise HTTPException(400, "This file is not a valid PDF.")
    except Exception:
        path.unlink(missing_ok=True)
        raise

    row_id = db.add_document(user["id"], name)
    background.add_task(_run_ingestion, row_id, vec_user, path, name)
    return {"id": row_id, "filename": name, "status": "queued"}


@router.delete("/api/documents/{row_id}")
def delete_document(row_id: int, user: dict = Depends(current_user)):
    row = db.get_document(user["id"], row_id)                 # scoped by user: someone else's id is a 404
    if row is None:
        raise HTTPException(404, "Document not found.")
    if row["status"] in ("queued", "processing"):
        raise HTTPException(409, "Wait until this document has finished processing.")
    if row["document_id"]:
        chroma_store.delete_document(vector_user_id(user), row["document_id"])
    db.delete_document(user["id"], row_id)
    return {"deleted": row_id}


@router.get("/documents")
def documents_page(request: Request, user: dict = Depends(current_user)):
    return request.app.state.templates.TemplateResponse(
        request, "documents.html", {"user": user, "max_mb": config.MAX_UPLOAD_MB})
