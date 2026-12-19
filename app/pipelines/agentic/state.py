"""LangGraph state for the agentic RAG pipeline."""

from typing import TypedDict

from langchain_core.documents import Document


class RAGState(TypedDict, total=False):
    question: str
    chat_history: str
    language: str
    prompt_suffix: str
    chat_id: str
    rewritten_question: str
    route: str
    candidates: list[Document]
    documents: list[Document]
    generation: str
    citations: list[dict]
    suggestions: list[str]
    unsupported_claims: list[str]
    retrieval_attempts: int
    generation_attempts: int
    used_web_fallback: bool
    allow_web_fallback: bool
    grounded: bool
    trace: list[dict]
    grader_reasons: list[str]
    unverified: bool
    _llm_calls: int
    _cancel_event: object