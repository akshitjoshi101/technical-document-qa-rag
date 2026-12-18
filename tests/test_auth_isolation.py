"""The multi-user guarantee: one user can never see, search or delete another user's chunks."""
import pytest

from src.rag.ingestion.pipeline import ingest_pdf
from src.rag.retrieval.dense import dense_search
from src.rag.vectorstore import chroma_store
from tests.conftest import fake_vec, make_pdf

SECRET = "The confidential override passphrase for the baghouse controller is tangerine. " * 3


def test_search_is_scoped_to_user(temp_store):
    ingest_pdf(make_pdf(temp_store / "a.pdf", [SECRET]), "alice")
    assert dense_search("baghouse controller passphrase", "alice", k=5)
    assert dense_search("baghouse controller passphrase", "bob", k=5) == []


def test_same_file_two_users_independent_copies(temp_store):
    pdf = make_pdf(temp_store / "a.pdf", [SECRET])
    assert ingest_pdf(pdf, "alice")["status"] == "indexed"
    assert ingest_pdf(pdf, "bob")["status"] == "indexed"          # not "already_indexed"
    assert chroma_store.count("alice") == chroma_store.count("bob") > 0


def test_delete_only_affects_owner(temp_store):
    pdf = make_pdf(temp_store / "a.pdf", [SECRET])
    doc_id = ingest_pdf(pdf, "alice")["document_id"]
    ingest_pdf(pdf, "bob")
    chroma_store.delete_document("alice", doc_id)
    assert chroma_store.count("alice") == 0 and chroma_store.count("bob") > 0


def test_listing_is_scoped(temp_store):
    ingest_pdf(make_pdf(temp_store / "a.pdf", [SECRET]), "alice")
    assert len(chroma_store.list_documents("alice")) == 1
    assert chroma_store.list_documents("bob") == []
    assert chroma_store.list_chunks("bob") == []


def test_empty_user_id_rejected(temp_store):
    with pytest.raises(ValueError):
        chroma_store.query("", fake_vec("x"), 3)
    with pytest.raises(ValueError):
        chroma_store.list_chunks("")
