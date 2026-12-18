"""The guarded question-answering graph and its one entry point, ask()."""
from __future__ import annotations

from functools import lru_cache

from langgraph.graph import END, START, StateGraph

from src.rag.evaluation.live_metrics import live_metrics
from src.rag.graph import nodes
from src.rag.graph.state import RAGState


@lru_cache(maxsize=1)
def build_rag_graph():
    g = StateGraph(RAGState)
    for name in ("input_filter", "retrieve", "check_relevance", "rewrite_query",
                 "generate_answer", "validate_answer", "refuse", "error"):
        g.add_node(name, getattr(nodes, f"{name}_node"))

    g.add_edge(START, "input_filter")
    g.add_conditional_edges("input_filter", nodes.route_after_filter,
                            {"retrieve": "retrieve", "end": END})
    g.add_conditional_edges("retrieve", nodes.route_after_retrieval,
                            {"check_relevance": "check_relevance", "error": "error"})
    g.add_conditional_edges("check_relevance", nodes.route_after_check_relevance,
                            {"generate_answer": "generate_answer",
                             "rewrite_query": "rewrite_query", "refuse": "refuse"})
    g.add_conditional_edges("rewrite_query", nodes.route_after_rewrite,
                            {"retrieve": "retrieve", "error": "error"})
    g.add_conditional_edges("generate_answer", nodes.route_after_generation,
                            {"validate_answer": "validate_answer", "error": "error"})
    g.add_conditional_edges("validate_answer", nodes.route_after_validation,
                            {"end": END, "refuse": "refuse", "error": "error"})
    g.add_edge("refuse", END)
    g.add_edge("error", END)
    return g.compile()


def ask(question: str, user_id: str) -> dict:
    """Result used by the CLI and, later, the web app."""
    state: RAGState = {
        "user_id": user_id, "question": question, "current_query": question,
        "rewritten_query": "", "retrieved_chunks": [], "is_relevant": False,
        "retry_count": 0, "answer": "", "citation_validation": {},
        "answer_validation": {}, "status": "", "refusal_reason": "", "error_message": "",
    }
    final = build_rag_graph().invoke(state)

    answered = final["status"] == "answered"
    cited = set(final["citation_validation"].get("cited_numbers", [])) if answered else set()
    chunks = [{**c, "number": i, "cited": i in cited}
              for i, c in enumerate(final["retrieved_chunks"], start=1)]
    return {
        "status": final["status"], "answer": final["answer"],
        "refusal_reason": final["refusal_reason"], "error_message": final["error_message"],
        "rewritten_query": final["rewritten_query"], "chunks": chunks,
        "metrics": live_metrics(chunks, final["answer_validation"]) if chunks else {},
    }
