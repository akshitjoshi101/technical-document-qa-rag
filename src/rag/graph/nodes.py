"""Workflow nodes. Operational failures set error_message and go to the error node."""
from __future__ import annotations

import json
import logging
import re

from src.rag import config
from src.rag.graph.state import RAGState
from src.rag.guardrails.citation_validator import normalize_citations, validate_citations
from src.rag.guardrails.input_filter import check_question
from src.rag.llm.client import generate
from src.rag.prompts import rag_prompt as prompts
from src.rag.retrieval.retrieve import retrieve

log = logging.getLogger(__name__)


def _failed(stage: str, exc: Exception) -> dict:
    log.warning("%s failed: %s", stage, exc)
    return {"error_message": f"{stage}: {type(exc).__name__}: {exc}"}


def input_filter_node(state: RAGState) -> dict:
    blocked = check_question(state["question"])
    if blocked:
        category, message = blocked
        return {"status": "blocked", "answer": message, "refusal_reason": category}
    return {}


def retrieve_node(state: RAGState) -> dict:
    try:
        return {"retrieved_chunks": retrieve(state["current_query"], state["user_id"])}
    except Exception as exc:
        return _failed("retrieval", exc)


def check_relevance_node(state: RAGState) -> dict:
    chunks = state["retrieved_chunks"]
    relevant = bool(chunks) and chunks[0]["rerank_logit"] >= config.MIN_RERANK_LOGIT
    return {"is_relevant": relevant}


def rewrite_query_node(state: RAGState) -> dict:
    try:
        query = generate(prompts.REWRITE_SYSTEM, state["question"]).strip().strip('"')
        query = query.splitlines()[0][:300]
        return {"current_query": query, "rewritten_query": query,
                "retry_count": state["retry_count"] + 1}
    except Exception as exc:
        return _failed("query rewriting", exc)


def generate_answer_node(state: RAGState) -> dict:
    try:
        answer = generate(prompts.ANSWER_SYSTEM,
                          prompts.answer_prompt(state["question"], state["retrieved_chunks"]))
        return {"answer": normalize_citations(answer)}
    except Exception as exc:
        return _failed("answer generation", exc)


def _parse_verdict(reply: str) -> dict:
    """Turn the judge's JSON into scores. The arithmetic is done here, not by the LLM."""
    match = re.search(r"\{.*\}", reply, flags=re.DOTALL)
    if not match:
        raise ValueError("The judge did not return JSON.")
    data = json.loads(match.group(0))
    claims, relevance = data.get("claims"), data.get("relevance")
    if not isinstance(claims, list) or not claims or not all(
            isinstance(c, dict) and isinstance(c.get("supported"), bool) for c in claims):
        raise ValueError("The judge reply has no usable 'claims' list.")
    if type(relevance) is not int or relevance not in (0, 1, 2):
        raise ValueError("The judge reply has no 'relevance' of 0, 1 or 2.")

    unsupported = [str(c.get("claim", "")) for c in claims if not c["supported"]]
    issues = [f"unsupported: {c}" for c in unsupported]
    if relevance == 0:
        issues.append("the answer does not address the question")
    return {
        "grounded": not unsupported and relevance > 0,
        "faithfulness": (len(claims) - len(unsupported)) / len(claims),
        "answer_relevance": relevance / 2,
        "issues": issues,
    }


def validate_answer_node(state: RAGState) -> dict:
    answer, chunks = state["answer"], state["retrieved_chunks"]
    if prompts.NOT_COVERED.rstrip(".").lower() in answer.lower():
        return {"status": "refused", "refusal_reason": "The model found no answer in the sources."}

    citations = validate_citations(answer, chunks)
    if not citations["valid"]:                    # no point paying for the judge
        return {"citation_validation": citations, "status": "refused",
                "refusal_reason": " ".join(citations["errors"])}

    verdict = {"grounded": None, "issues": [], "skipped": True}
    if config.GROUNDING_CHECK:
        try:
            verdict = _parse_verdict(generate(
                prompts.JUDGE_SYSTEM,
                prompts.judge_prompt(state["question"], answer, chunks),
                model=config.JUDGE_MODEL))
        except Exception as exc:                  # fail closed: unchecked answers are not shown
            return _failed("grounding check", exc)

    result = {"citation_validation": citations, "answer_validation": verdict, "status": "answered"}
    if verdict["grounded"] is False:
        result.update(status="refused",
                      refusal_reason="The answer failed the quality check: "
                                     + "; ".join(map(str, verdict["issues"])))
    return result


def refuse_node(state: RAGState) -> dict:
    reason = state["refusal_reason"] or "No sufficiently relevant passage was found."
    return {"status": "refused", "answer": prompts.NOT_COVERED, "refusal_reason": reason}


def error_node(state: RAGState) -> dict:
    return {"status": "error",
            "answer": "Sorry, I couldn't process your request because of a technical issue. "
                      "Please try again later."}


def route_after_filter(state: RAGState) -> str:
    return "end" if state["status"] == "blocked" else "retrieve"


def route_after_retrieval(state: RAGState) -> str:
    return "error" if state["error_message"] else "check_relevance"


def route_after_check_relevance(state: RAGState) -> str:
    if state["is_relevant"]:
        return "generate_answer"
    if state["retrieved_chunks"] and state["retry_count"] < config.MAX_RETRIES:
        return "rewrite_query"
    return "refuse"


def route_after_rewrite(state: RAGState) -> str:
    return "error" if state["error_message"] else "retrieve"


def route_after_generation(state: RAGState) -> str:
    return "error" if state["error_message"] else "validate_answer"


def route_after_validation(state: RAGState) -> str:
    if state["error_message"]:
        return "error"
    return "end" if state["status"] == "answered" else "refuse"
