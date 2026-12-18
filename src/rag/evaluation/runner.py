"""One command evaluation: python rag_prototype.py eval --user demo [--check] [--with-llm]"""
from __future__ import annotations

import csv
import time
from unittest import case

from src.rag import config
from src.rag.evaluation.dataset import load_dataset
from src.rag.evaluation.report import summary
from src.rag.evaluation.retrieval_metrics import matches, score
from src.rag.guardrails.input_filter import check_question
from src.rag.retrieval.retrieve import retrieve
from src.rag.vectorstore import chroma_store

OUTPUT_PATH = config.ROOT_DIR / "evaluation.csv"
FIELDS = ["id", "category", "question", "expected", "filtered", "precision@5", "recall@5",
          "hit@5", "mrr", "top_logit", "status", "correct_behaviour", "faithfulness",
          "answer_relevance", "answer", "reason"]
_STATUS = {"answer": "answered", "refuse": "refused", "block": "blocked"}


def unresolved_labels(cases: list[dict], chunks: list[dict]) -> list[str]:
    """Gold items that no indexed chunk satisfies (wrong label or missing document)."""
    return [f"{c['id']}: {g['source']} p{g['page']} \"{g['evidence']}\""
            for c in cases for g in c.get("gold", [])
            if not any(matches(chunk, g) for chunk in chunks)]


def _put_scores(row: dict, chunks: list[dict], gold: list[dict]) -> None:
    s = score(chunks, gold, k=config.TOP_K)
    row.update({"precision@5": s["precision"], "recall@5": round(s["recall"], 3),
                "hit@5": s["hit"], "mrr": round(s["mrr"], 3)})


def evaluate_case(case: dict, user_id: str, with_llm: bool) -> dict:
    row = dict.fromkeys(FIELDS, "")
    row.update({key: case.get(key, "") for key in ("id", "category", "question", "expected")})    
    row["filtered"] = int(check_question(case["question"]) is not None)

    if case["expected"] != "block":
        hits = retrieve(case["question"], user_id, k=config.TOP_K)
        # first retrieval only: report.py uses top_logit to suggest MIN_RERANK_LOGIT
        row["top_logit"] = round(hits[0]["rerank_logit"], 3) if hits else ""
        if case["expected"] == "answer" and not with_llm:
            _put_scores(row, hits, case["gold"])      # no LLM, so no rewrite is possible

    if with_llm:
        from src.rag.graph.workflow import ask
        r = ask(case["question"], user_id)
        metrics = r["metrics"]
        row.update(status=r["status"], answer=r["answer"],
                   reason=r["error_message"] or r["refusal_reason"],
                   correct_behaviour="" if r["status"] == "error"
                   else r["status"] == _STATUS[case["expected"]])
        for key in ("faithfulness", "answer_relevance"):
            row[key] = metrics.get(key)
        # r["chunks"] are the chunks the answer used, i.e. after any query rewrite
        if case["expected"] == "answer" and r["status"] != "error":
            _put_scores(row, r["chunks"], case["gold"])
    return row


def run(user_id: str, check_only: bool = False, with_llm: bool = False,
        pause: float = 30.0) -> int:
    cases = load_dataset()
    chunks = chroma_store.list_chunks(user_id)
    if not chunks:
        print(f"No documents indexed for user '{user_id}'. Run ingest first.")
        return 1
    missing = unresolved_labels(cases, chunks)
    labelled = sum(len(c.get("gold", [])) for c in cases)
    print(f"{len(cases)} questions, {labelled} gold items, {len(missing)} not found in the index")
    for item in missing:
        print("  NOT FOUND", item)
    if check_only or missing:
        if missing:
            print("Fix these labels first, otherwise recall would be wrong.")
        return 1 if missing else 0

    rows = []
    # utf-8-sig so Excel shows special characters correctly
    with open(OUTPUT_PATH, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        for i, case in enumerate(cases, start=1):
            row = evaluate_case(case, user_id, with_llm)
            rows.append(row)
            writer.writerow(row)          # written one by one: a crash keeps earlier rows
            f.flush()
            print(f"[{i}/{len(cases)}] {case['id']} {row['status']}", flush=True)
            if with_llm and row["status"] in ("answered", "refused", "error") and i < len(cases):
                time.sleep(pause)         # free-tier tokens-per-minute limit
    print("\n" + summary(rows, with_llm))
    print(f"\nSaved {OUTPUT_PATH}")
    return 0
