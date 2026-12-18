import pytest

from src.rag.ingestion.pipeline import ingest_pdf
from src.rag.retrieval.bm25 import bm25_search, tokenize
from src.rag.retrieval.fusion import reciprocal_rank_fusion
from src.rag.retrieval.retrieve import retrieve
from tests.conftest import make_pdf


def _add(tmp, user, name, text):
    assert ingest_pdf(make_pdf(tmp / name, [text]), user)["status"] == "indexed"


DRAFT = "A sudden drop in Cyclone_Inlet_Draft can indicate a blockage in the inlet duct of the cyclone."
WEATHER = "Weather cyclone preparation: secure the vessel and monitor the radio for storm warnings."


def test_tokenize_splits_tags():
    assert tokenize("What is Cyclone_Inlet_Draft?") == ["cyclone", "inlet", "draft"]


def test_fusion_rewards_agreement_and_records_ranks():
    a, b, c = ({"chunk_id": x} for x in "abc")
    out = reciprocal_rank_fusion({"dense": [a, b], "bm25": [b, c]})
    assert [h["chunk_id"] for h in out] == ["b", "a", "c"]
    assert out[0]["dense_rank"] == 2 and out[0]["bm25_rank"] == 1
    assert out[1]["bm25_rank"] is None


def test_retrieve_ranks_matching_document_first(temp_store):
    _add(temp_store, "alice", "draft.pdf", DRAFT)
    _add(temp_store, "alice", "weather.pdf", WEATHER)
    hits = retrieve("sudden draft drop", "alice", k=5)
    assert hits[0]["metadata"]["source"] == "draft.pdf"
    assert 0 <= hits[0]["rerank_score"] <= 1
    assert len({h["chunk_id"] for h in hits}) == len(hits)


def test_keyword_and_hybrid_search_stay_inside_one_user(temp_store):
    _add(temp_store, "alice", "draft.pdf", DRAFT)
    _add(temp_store, "bob", "weather.pdf", WEATHER)
    assert bm25_search("draft blockage", "bob") == []
    assert {h["metadata"]["user_id"] for h in retrieve("draft blockage", "bob")} == {"bob"}


def test_empty_store_and_bad_input(temp_store):
    assert retrieve("anything", "alice") == []
    with pytest.raises(ValueError):
        retrieve("  ", "alice")
    with pytest.raises(ValueError):
        retrieve("draft", "")
