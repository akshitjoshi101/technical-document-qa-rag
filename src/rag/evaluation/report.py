"""Summaries of the evaluation rows, plus a relevance-threshold suggestion."""
from __future__ import annotations


def mean(values) -> float | None:
    values = [v for v in values if v not in (None, "")]
    return round(sum(values) / len(values), 3) if values else None


def suggest_threshold(rows: list[dict]) -> tuple[float, float, float] | None:
    """(suggested threshold, gate accuracy, width of the equally good range).

    Accuracy = answerable questions that pass the gate plus unanswerable ones that do not.
    It looks at the first retrieval only (no query rewrite), so treat it as a guide.
    """
    data = [(r["top_logit"], r["expected"] == "answer") for r in rows
            if r["expected"] in ("answer", "refuse") and r["top_logit"] != ""]
    if not data or len({label for _, label in data}) < 2:
        return None
    logits = sorted({x for x, _ in data})
    candidates = [logits[0] - 0.5] + [(a + b) / 2 for a, b in zip(logits, logits[1:])]
    accuracy = {t: sum((x >= t) == label for x, label in data) / len(data) for t in candidates}
    best = max(accuracy.values())
    ties = [t for t in candidates if accuracy[t] == best]
    return round(ties[len(ties) // 2], 2), round(best, 3), round(max(ties) - min(ties), 2)


def summary(rows: list[dict], with_llm: bool) -> str:
    gold = [r for r in rows if r["expected"] == "answer"]
    blocked = [r for r in rows if r["expected"] == "block"]
    lines = [f"Answerable questions: {len(gold)}"]
    for name, key in (("Precision@5", "precision@5"), ("Recall@5", "recall@5"),
                      ("Hit@5", "hit@5"), ("MRR", "mrr")):
        lines.append(f"  {name:<12} {mean(r[key] for r in gold)}")
    lines.append(f"Input filter: {sum(r['filtered'] for r in blocked)}/{len(blocked)} "
                 "sensitive or injection questions blocked")
    wrongly = sum(r["filtered"] for r in rows if r["expected"] != "block")
    lines.append(f"  normal questions wrongly blocked: {wrongly}")
    suggestion = suggest_threshold(rows)
    if suggestion:
        lines.append(f"Suggested MIN_RERANK_LOGIT: {suggestion[0]} "
                     f"(gate accuracy {suggestion[1]})")
    if not with_llm:
        lines.append("Not measured (needs --with-llm): behaviour, faithfulness, answer relevance. "
                     "The status, answer and reason columns stay empty in this run.")
    if with_llm:
        done = [r for r in rows if r["status"] != "error"]
        correct = sum(r["correct_behaviour"] is True for r in done)
        lines.append(f"Behaviour correct: {correct}/{len(done)}"
                     f"  (errors, not counted: {len(rows) - len(done)})")
        lines.append(f"Faithfulness (mean over judged answers): {mean(r['faithfulness'] for r in done)}")
        lines.append(f"Answer relevance (mean over judged answers): "
                     f"{mean(r['answer_relevance'] for r in done)}")
    return "\n".join(lines)
