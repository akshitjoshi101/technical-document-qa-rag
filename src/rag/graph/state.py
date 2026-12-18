from typing import TypedDict


class RAGState(TypedDict):
    user_id: str
    question: str
    current_query: str
    rewritten_query: str
    retrieved_chunks: list[dict]
    is_relevant: bool
    retry_count: int
    answer: str
    citation_validation: dict
    answer_validation: dict
    status: str                  # answered | refused | blocked | error
    refusal_reason: str
    error_message: str
