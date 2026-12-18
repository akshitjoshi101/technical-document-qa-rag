"""PDF loading. Produces page-level records and a stable, collision-free document id."""
from __future__ import annotations

import hashlib
import re
from pathlib import Path

import pymupdf


def file_sha256(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def slugify(text: str, max_len: int = 28) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")
    return slug[:max_len].strip("-") or "doc"


def _clean_meta_title(t: str) -> str:
    t = re.sub(r"^(microsoft (word|powerpoint|excel)\s*-\s*)", "", t.strip(), flags=re.IGNORECASE)
    t = re.sub(r"\.(docx?|pdf|indd|tmp|pptx?)$", "", t, flags=re.IGNORECASE)
    return re.sub(r"\s+", " ", t).strip()


def _weak_title(t: str) -> bool:
    """Too short, mostly digits (hash-like names), or a placeholder."""
    letters = sum(c.isalpha() for c in t)
    digits = sum(c.isdigit() for c in t)
    return (len(t) < 8 or letters < 5 or digits > 0.3 * len(t)
            or t.lower() in {"untitled", "title", "document"})


def _title_from_text(first_page_text: str) -> str | None:
    """First plausible heading-like line on page 1: mostly ASCII letters, 2+ words."""
    for line in first_page_text.split("\n")[:25]:
        line = re.sub(r"\s+", " ", line).strip()
        if not (8 <= len(line) <= 90) or "\u00a9" in line or "www." in line.lower():
            continue
        ascii_letters = sum(c.isascii() and c.isalpha() for c in line)
        if ascii_letters >= 0.7 * len(line) and len(line.split()) >= 2:
            return line.title() if line.isupper() else line
    return None


def pretty_title(path: Path, metadata_title: str | None, first_page_text: str = "") -> str:
    """Best human-readable title: PDF metadata -> file name -> first heading on page 1."""
    meta = _clean_meta_title(metadata_title or "")
    if meta and not _weak_title(meta):
        return meta
    stem = re.sub(r"[_\-]+", " ", path.stem).strip()
    if not _weak_title(stem):
        return stem
    return _title_from_text(first_page_text) or meta or stem


def make_doc_id(display_name: str, sha256: str) -> str:
    """slug of the file name + 8 hex of the content hash.

    Same bytes  -> same id (re-uploads are idempotent).
    Different bytes, same name -> different id (no silent overwrite).
    """
    return f"{slugify(Path(display_name).stem)}-{sha256[:8]}"


def load_pdf(pdf_path: str | Path, display_name: str | None = None) -> list[dict]:
    """Extract text page by page.

    Returns a list of {"text", "metadata"}; metadata has document_id, title,
    source (original file name), page (1-based), page_count.
    `display_name` lets uploads keep their original name even if stored under another.
    """
    pdf_path = Path(pdf_path)
    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF not found: {pdf_path}")

    name = display_name or pdf_path.name
    sha = file_sha256(pdf_path)
    doc_id = make_doc_id(name, sha)

    pages: list[dict] = []
    with pymupdf.open(pdf_path) as pdf:
        first_text = pdf[0].get_text("text") if len(pdf) else ""
        title = pretty_title(Path(name), (pdf.metadata or {}).get("title"), first_text)
        page_count = len(pdf)
        for page_number, page in enumerate(pdf, start=1):
            text = page.get_text("text").strip()
            if not text:
                continue
            pages.append(
                {
                    "text": text,
                    "metadata": {
                        "document_id": doc_id,
                        "title": title,
                        "source": name,
                        "page": page_number,
                        "page_count": page_count,
                        "sha256": sha,
                    },
                }
            )
    return pages
