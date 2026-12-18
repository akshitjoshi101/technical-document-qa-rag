import pytest

from src.rag.ingestion.chunker import chunk_documents, make_chunk_id


def doc(text, page=1, doc_id="manual-3fa9c21b", title="Cyclone Manual"):
    return {"text": text, "metadata": {"document_id": doc_id, "page": page, "title": title, "source": "m.pdf"}}


def test_chunk_id_format():
    assert make_chunk_id("manual-3fa9c21b", 3, 2) == "manual-3fa9c21b_p003_c02"


def test_chunk_ids_unique_and_sequential_per_page():
    text = " ".join(f"Sentence number {i} about cyclone separators." for i in range(80))
    chunks = chunk_documents([doc(text, 1), doc(text, 2)], chunk_size=300, chunk_overlap=40)
    ids = [c["metadata"]["chunk_id"] for c in chunks]
    assert len(ids) == len(set(ids)) > 4
    p1 = [c["metadata"]["chunk_index"] for c in chunks if c["metadata"]["page"] == 1]
    assert p1 == list(range(1, len(p1) + 1))


def test_chunks_respect_size_and_keep_page_and_title():
    text = "Dust enters the inlet tangentially. " * 100
    for c in chunk_documents([doc(text, page=7)], chunk_size=300, chunk_overlap=40):
        assert len(c["text"]) <= 300
        assert c["metadata"]["page"] == 7
        assert c["embed_text"].startswith("Cyclone Manual\n")


def test_tiny_fragments_dropped():
    assert chunk_documents([doc("tiny")]) == []


def test_same_filename_different_content_does_not_collide():
    a = chunk_documents([doc("Alpha " * 40, doc_id="d-aaaaaaaa")])
    b = chunk_documents([doc("Beta " * 40, doc_id="d-bbbbbbbb")])
    assert {c["metadata"]["chunk_id"] for c in a}.isdisjoint({c["metadata"]["chunk_id"] for c in b})


def test_invalid_params():
    with pytest.raises(ValueError):
        chunk_documents([doc("x" * 200)], chunk_size=100, chunk_overlap=100)
