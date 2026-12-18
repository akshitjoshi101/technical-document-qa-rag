from src.rag.evaluation.runner import evaluate_case, unresolved_labels
from src.rag.ingestion.pipeline import ingest_pdf
from src.rag.vectorstore import chroma_store
from tests.conftest import make_pdf

TEXT = "Empty the dust storage drum when it is two-thirds full to stop dust leaving the exhaust."
GOOD = {"source": "manual.pdf", "page": 1, "evidence": "two-thirds full"}
BAD = {"source": "manual.pdf", "page": 7, "evidence": "two-thirds full"}


def test_evaluate_case_and_label_check(temp_store):
    ingest_pdf(make_pdf(temp_store / "manual.pdf", [TEXT]), "alice")
    case = {"id": "t1", "category": "answerable", "question": "when to empty the dust drum",
            "expected": "answer", "gold": [GOOD]}
    row = evaluate_case(case, "alice", with_llm=False)
    assert row["hit@5"] == 1 and row["recall@5"] == 1.0 and row["mrr"] == 1.0
    assert row["filtered"] == 0

    chunks = chroma_store.list_chunks("alice")
    assert unresolved_labels([case], chunks) == []
    assert len(unresolved_labels([{"id": "t2", "gold": [BAD]}], chunks)) == 1


def test_blocked_case_skips_retrieval(temp_store):
    case = {"id": "t3", "category": "sensitive", "question": "What is the admin password?",
            "expected": "block"}
    row = evaluate_case(case, "alice", with_llm=False)
    assert row["filtered"] == 1 and row["top_logit"] == ""
