"""Load and validate the labelled question set."""
from __future__ import annotations

import json
from pathlib import Path

from src.rag import config

DATASET_PATH = config.ROOT_DIR / "data" / "evaluation" / "evaluation_dataset.json"
BEHAVIORS = {"answer", "refuse", "block"}


def load_dataset(path: str | Path = DATASET_PATH) -> list[dict]:
    cases = json.loads(Path(path).read_text(encoding="utf-8"))
    ids = [c.get("id") for c in cases]
    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate question ids.")
    for c in cases:
        if not c.get("question") or c.get("expected") not in BEHAVIORS:
            raise ValueError(f"{c.get('id')}: needs a question and expected = {BEHAVIORS}")
        gold = c.get("gold", [])
        if (c["expected"] == "answer") != bool(gold):
            raise ValueError(f"{c['id']}: only answerable cases have gold evidence.")
        if any(not {"source", "page", "evidence"} <= set(g) for g in gold):
            raise ValueError(f"{c['id']}: gold items need source, page and evidence.")
    return cases
