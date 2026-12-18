"""Shared test helpers: tiny deterministic embedder + temp Chroma + synthetic PDFs."""
import hashlib
import math
import re

import pymupdf
import pytest

from src.rag import config
from src.rag.vectorstore import chroma_store

DIM = 128


def fake_vec(text: str) -> list[float]:
    """Bag-of-words hashing embedding: texts sharing words are close. No model needed."""
    v = [0.0] * DIM
    for tok in re.findall(r"[a-z0-9]+", text.lower()):
        v[int(hashlib.md5(tok.encode()).hexdigest(), 16) % DIM] += 1.0
    n = math.sqrt(sum(x * x for x in v)) or 1.0
    return [x / n for x in v]


def fake_scores(query: str, texts: list[str]) -> list[float]:
    """Stand-in for the cross-encoder: number of query words found in the text."""
    words = set(re.findall(r"[a-z0-9]+", query.lower()))
    return [float(len(words & set(re.findall(r"[a-z0-9]+", t.lower())))) for t in texts]


@pytest.fixture()
def temp_store(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "CHROMA_DIR", tmp_path / "chroma")
    chroma_store._clients.clear()
    monkeypatch.setattr("src.rag.ingestion.pipeline.embed_documents",
                        lambda texts: [fake_vec(t) for t in texts])
    monkeypatch.setattr("src.rag.retrieval.dense.embed_query", fake_vec)
    monkeypatch.setattr("src.rag.retrieval.reranker.score_pairs", fake_scores)
    yield tmp_path
    chroma_store._clients.clear()


def make_pdf(path, pages: list[str], title: str | None = None):
    doc = pymupdf.open()
    for text in pages:
        page = doc.new_page()
        page.insert_textbox(pymupdf.Rect(50, 50, 550, 780), text, fontsize=11)
    if title:
        doc.set_metadata({"title": title})
    doc.save(str(path))
    doc.close()
    return path
