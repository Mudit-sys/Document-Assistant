"""Agentic RAG nodes.

Each node receives a RAGState and returns an updated state. Nodes append a
compact trace entry so the API/UI can show what happened.
"""

from app.pipelines.agentic.state import RAGState


def append_trace(
    state: RAGState, step: str, decision: str, detail: dict | None = None
) -> RAGState:
    trace = list(state.get("trace", []))
    trace.append({"step": step, "decision": decision, "detail": detail or {}})
    state["trace"] = trace
    return state


def analyze(state: RAGState) -> RAGState:
    return append_trace(state, "analyze", "stub")


def rewrite(state: RAGState) -> RAGState:
    return append_trace(state, "rewrite", "stub")


def retrieve(state: RAGState) -> RAGState:
    return append_trace(state, "retrieve", "stub")


def grade(state: RAGState) -> RAGState:
    return append_trace(state, "grade", "stub")


def generate(state: RAGState) -> RAGState:
    return append_trace(state, "generate", "stub")


def check(state: RAGState) -> RAGState:
    return append_trace(state, "check", "stub")


def fallback(state: RAGState) -> RAGState:
    return append_trace(state, "fallback", "stub")


def direct(state: RAGState) -> RAGState:
    return append_trace(state, "direct", "stub")