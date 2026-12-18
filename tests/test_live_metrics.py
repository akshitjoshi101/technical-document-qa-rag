"""Live (label-free) metrics: estimates from rerank scores plus the LLM judge's scores."""
from src.rag import config
from src.rag.evaluation.live_metrics import live_metrics


def chunk(logit, cited=False, pool_above=3, pool_size=12):
    return {"rerank_logit": logit, "rerank_score": 0.5, "cited": cited,
            "pool_above": pool_above, "pool_size": pool_size}


def test_estimates_from_threshold(monkeypatch):
    monkeypatch.setattr(config, "MIN_RERANK_LOGIT", 0.0)
    chunks = [chunk(-2.0), chunk(3.0, cited=True), chunk(1.0), chunk(-1.0), chunk(-4.0)]
    m = live_metrics(chunks, {"faithfulness": 1.0, "answer_relevance": 1.0})
    assert m["precision_estimate"] == 0.4          # 2 of 5 above the threshold
    assert m["recall_estimate"] == 0.667           # 2 of the 3 above-threshold candidates are in the top 5
    assert m["mrr_estimate"] == 0.5                # first relevant-looking chunk is at rank 2
    assert m["hit"] is True and m["chunks_cited"] == 1 and m["candidates_scored"] == 12
    assert m["faithfulness"] == 1.0 and m["answer_relevance"] == 1.0


def test_nothing_above_threshold(monkeypatch):
    monkeypatch.setattr(config, "MIN_RERANK_LOGIT", 0.0)
    m = live_metrics([chunk(-3.0, pool_above=0), chunk(-5.0, pool_above=0)])
    assert m["hit"] is False and m["mrr_estimate"] == 0.0
    assert m["precision_estimate"] == 0.0 and m["recall_estimate"] == 0.0
    assert m["faithfulness"] is None and m["answer_relevance"] is None


def test_missing_pool_info_gives_no_recall():
    c = {"rerank_logit": 1.0, "rerank_score": 0.7, "cited": False}
    assert live_metrics([c])["recall_estimate"] is None
