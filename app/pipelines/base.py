"""Uniform pipeline contract.

Every pipeline variant (naive, advanced, agentic) accepts a PipelineRequest
and returns a PipelineResult. The API layer owns presentation concerns
(suggestions, backwards-compatible `sources` shaping); pipelines return a
pure answer plus structured citations, trace and usage.
"""

from typing import TypedDict


class Citation(TypedDict, total=False):
    chunk_id: str
    source_file: str
    page: object
    excerpt: str
    score: float | None


class TraceStep(TypedDict, total=False):
    step: str
    decision: str
    latency_ms: int
    detail: dict


class PipelineRequest(TypedDict, total=False):
    query: str
    prompt_suffix: str
    chat_history: str
    language: str
    mode: str
    allow_web_fallback: bool
    chat_id: str


class PipelineResult(TypedDict):
    answer: str
    suggestions: list[str]
    citations: list[Citation]
    trace: list[TraceStep]
    latency_ms: int
    usage: dict


def empty_result(answer: str, **overrides) -> PipelineResult:
    """Build a PipelineResult with sane defaults (useful for tests/fallbacks)."""
    result: PipelineResult = {
        "answer": answer,
        "suggestions": [],
        "citations": [],
        "trace": [],
        "latency_ms": 0,
        "usage": {"llm_calls": 0, "retries": 0},
    }
    result.update(overrides)
    return result