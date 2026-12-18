"""Ask a question. The answer comes from the guarded graph, scoped to the logged-in user."""
from __future__ import annotations

import threading
import time
from collections import defaultdict, deque
from functools import lru_cache

from fastapi import APIRouter, Depends, HTTPException, Request
from pydantic import BaseModel, Field

from app.auth import current_user, vector_user_id
from src.rag import config
from src.rag.evaluation.dataset import load_dataset
from src.rag.evaluation.retrieval_metrics import matches, normalize, score
from src.rag.graph.workflow import ask
from src.rag.vectorstore import chroma_store

router = APIRouter()
_recent: dict[int, deque] = defaultdict(deque)
_recent_lock = threading.Lock()


class AskBody(BaseModel):
    question: str = Field(max_length=2000)       # the input filter applies the stricter 500 limit


def _rate_limited(user_id: int) -> bool:
    now = time.monotonic()
    with _recent_lock:
        window = _recent[user_id]
        while window and now - window[0] > 60:
            window.popleft()
        if len(window) >= config.ASKS_PER_MINUTE:
            return True
        window.append(now)
        return False


@lru_cache(maxsize=1)
def _labelled_questions() -> dict[str, dict]:
    try:
        return {normalize(c["question"]): c for c in load_dataset() if c["expected"] == "answer"}
    except (OSError, ValueError):
        return {}


def true_metrics(question: str, chunks: list[dict], vec_user: str) -> dict | None:
    """Real P@5 / R@5 / Hit@5 / MRR, only when the question is one of the labelled evaluation
    questions AND this user's index contains every labelled document. Otherwise None."""
    case = _labelled_questions().get(normalize(question))
    if not case or not chunks:
        return None
    indexed = chroma_store.list_chunks(vec_user)
    if not all(any(matches(c, g) for c in indexed) for g in case["gold"]):
        return None
    s = score(chunks, case["gold"], k=config.TOP_K)
    return {"precision@5": round(s["precision"], 3), "recall@5": round(s["recall"], 3),
            "hit@5": s["hit"], "mrr": round(s["mrr"], 3)}


def present(result: dict, question: str, vec_user: str) -> dict:
    chunks = []
    for c in result["chunks"]:
        m = c["metadata"]
        chunks.append({"number": c["number"], "chunk_id": c["chunk_id"], "title": m.get("title", ""),
                       "source": m.get("source", ""), "page": m.get("page"), "text": c["text"],
                       "cited": bool(c["cited"]), "rerank_score": round(c["rerank_score"], 3),
                       "rerank_logit": round(c["rerank_logit"], 3)})
    metrics = dict(result["metrics"])
    return {"status": result["status"], "answer": result["answer"],
            "refusal_reason": result["refusal_reason"], "error_message": result["error_message"],
            "rewritten_query": result["rewritten_query"], "chunks": chunks, "metrics": metrics,
            "true_metrics": true_metrics(question, result["chunks"], vec_user),
            "relevance_threshold": config.MIN_RERANK_LOGIT}


@router.post("/api/ask")
def ask_route(body: AskBody, user: dict = Depends(current_user)):
    vec_user = vector_user_id(user)
    if chroma_store.count(vec_user) == 0:
        raise HTTPException(409, "Upload at least one PDF on the Documents page first.")
    if _rate_limited(user["id"]):
        raise HTTPException(429, f"Please wait: at most {config.ASKS_PER_MINUTE} questions per minute.")
    return present(ask(body.question, vec_user), body.question, vec_user)


@router.get("/ask")
def ask_page(request: Request, user: dict = Depends(current_user)):
    return request.app.state.templates.TemplateResponse(request, "ask.html", {"user": user})
