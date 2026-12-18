import pytest

from src.rag.evaluation.dataset import load_dataset
from src.rag.evaluation.report import suggest_threshold
from src.rag.evaluation.retrieval_metrics import score
from src.rag.graph.nodes import _parse_verdict

GOLD = [{"source": "a.pdf", "page": 1, "evidence": "two-thirds full"},
        {"source": "b.pdf", "page": 2, "evidence": "disconnect power"}]


def chunk(source, page, text):
    return {"metadata": {"source": source, "page": page}, "text": text}


def test_chunk_level_scores():
    hits = [chunk("a.pdf", 9, "two-thirds full"), chunk("a.pdf", 1, "Empty when two-\nthirds full.")]
    assert score(hits, GOLD) == {"precision": 0.2, "recall": 0.5, "hit": 1, "mrr": 0.5}


def test_nothing_found():
    assert score([], GOLD) == {"precision": 0.0, "recall": 0.0, "hit": 0, "mrr": 0.0}


def test_dataset_is_valid():
    assert len(load_dataset()) >= 30


def test_threshold_separates_answerable_from_unanswerable():
    rows = [{"top_logit": 3.0, "expected": "answer"}, {"top_logit": -5.0, "expected": "refuse"}]
    threshold, accuracy, _ = suggest_threshold(rows)
    assert -5.0 < threshold < 3.0 and accuracy == 1.0


def test_judge_scores():
    reply = ('{"claims": [{"claim": "a", "supported": true}, '
             '{"claim": "b", "supported": false}], "relevance": 1}')
    verdict = _parse_verdict(reply)
    assert verdict["faithfulness"] == 0.5 and verdict["answer_relevance"] == 0.5
    assert verdict["grounded"] is False


@pytest.mark.parametrize("reply", ["no json", '{"claims": [], "relevance": 2}',
                                   '{"claims": [{"supported": true}], "relevance": 5}'])
def test_bad_judge_reply_is_rejected(reply):
    with pytest.raises(ValueError):
        _parse_verdict(reply)
