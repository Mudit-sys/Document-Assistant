"""Agentic RAG nodes.

Each node receives a RAGState and returns an updated state. Nodes append a
compact trace entry so the API/UI can show what happened.
"""

from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import PromptTemplate

from app import config
from app.llm import get_llm
from app.pipelines.agentic.json_utils import invoke_json
from app.pipelines.agentic.prompts import (
    ANALYZER_PROMPT,
    DIRECT_PROMPT,
    GENERATOR_PROMPT,
    GRADER_PROMPT,
    GROUNDEDNESS_PROMPT,
    REWRITER_PROMPT,
    STRICT_GENERATOR_PROMPT,
    WEB_FALLBACK_PROMPT,
)
from app.pipelines.agentic.state import RAGState
from app.citations import parse_citations, render_context
from app.retrieval.pipeline import retrieve_candidates
from app.suggestions import split_raw_answer


def append_trace(
    state: RAGState, step: str, decision: str, detail: dict | None = None
) -> RAGState:
    _check_cancelled(state)
    trace = list(state.get("trace", []))
    trace.append({"step": step, "decision": decision, "detail": detail or {}})
    state["trace"] = trace
    return state


class AgentCancelled(Exception):
    """Raised when the pipeline's cancel event is set."""


def _check_cancelled(state: RAGState) -> None:
    event = state.get("_cancel_event")
    if event is not None and event.is_set():
        raise AgentCancelled()


def _bump_llm(state: RAGState, count: int = 1) -> None:
    state["_llm_calls"] = state.get("_llm_calls", 0) + count


def _json_chain(prompt_text: str):
    return PromptTemplate.from_template(prompt_text) | get_llm(temperature=0) | StrOutputParser()


def _invoke_text_chain(state: RAGState, prompt_text: str, inputs: dict) -> str:
    _check_cancelled(state)
    _bump_llm(state)
    chain = (
        PromptTemplate.from_template(prompt_text)
        | get_llm(temperature=0)
        | StrOutputParser()
    )
    return chain.invoke(inputs)


def _json_call(state: RAGState) -> None:
    _check_cancelled(state)
    _bump_llm(state)


def analyze(state: RAGState) -> RAGState:
    _check_cancelled(state)
    parsed = invoke_json(
        _json_chain(ANALYZER_PROMPT),
        {"question": state.get("question", "")},
        on_call=lambda: _json_call(state),
    )
    route = (parsed or {}).get("route")
    if route not in {"retrieve", "direct"}:
        route = "retrieve"
    state["route"] = route
    return append_trace(
        state, "analyze", route, {"reason": (parsed or {}).get("reason", "")}
    )


def rewrite(state: RAGState) -> RAGState:
    _check_cancelled(state)
    parsed = invoke_json(
        _json_chain(REWRITER_PROMPT),
        {
            "chat_history": state.get("chat_history", ""),
            "question": state.get("question", ""),
            "previous_query": state.get("rewritten_question", ""),
            "grader_reasons": "\n".join(state.get("grader_reasons", [])),
        },
        on_call=lambda: _json_call(state),
    )
    query = (parsed or {}).get("query") or state.get("question", "")
    state["rewritten_question"] = query
    return append_trace(state, "rewrite", query, {})


def retrieve(state: RAGState) -> RAGState:
    _check_cancelled(state)
    query = state.get("rewritten_question") or state.get("question", "")
    chat_id = state.get("chat_id")
    trace = list(state.get("trace", []))
    candidates = retrieve_candidates(
        query, trace=trace, include_stages=False, chat_id=chat_id
    )
    state["candidates"] = [item["document"] for item in candidates]
    state["trace"] = trace
    return state


def grade(state: RAGState) -> RAGState:
    _check_cancelled(state)
    candidates = state.get("candidates", [])
    question = state.get("rewritten_question") or state.get("question", "")
    if not candidates:
        state["documents"] = []
        state["grader_reasons"] = []
        state["retrieval_attempts"] = state.get("retrieval_attempts", 0) + 1
        return append_trace(state, "grade", "no candidates", {"relevant": 0})

    excerpts = "\n\n".join(
        f"[{index}] {document.page_content}"
        for index, document in enumerate(candidates)
    )
    parsed = invoke_json(
        _json_chain(GRADER_PROMPT),
        {"question": question, "excerpts": excerpts},
        on_call=lambda: _json_call(state),
    )
    grades = (parsed or {}).get("grades")
    if not isinstance(grades, list):
        # Grader failure is conservative: keep candidates rather than drop
        # every document and force a retry.
        state["documents"] = list(candidates)
        state["grader_reasons"] = []
        return append_trace(
            state, "grade", "grader unavailable; kept candidates", {}
        )

    relevant = []
    seen_indices = set()
    reasons = []
    for item in grades:
        if not isinstance(item, dict):
            continue
        try:
            index = int(item.get("index"))
        except (TypeError, ValueError):
            continue
        verdict = str(item.get("relevant", "")).lower()
        reason = str(item.get("reason", "")).strip()
        if reason:
            reasons.append(reason)
        if (
            0 <= index < len(candidates)
            and verdict == "yes"
            and index not in seen_indices
        ):
            seen_indices.add(index)
            relevant.append(candidates[index])

    state["documents"] = relevant
    state["grader_reasons"] = reasons
    if len(relevant) < config.MIN_RELEVANT_CHUNKS:
        state["retrieval_attempts"] = state.get("retrieval_attempts", 0) + 1
    return append_trace(
        state,
        "grade",
        f"{len(relevant)} relevant",
        {
            "retrieval_attempts": state.get("retrieval_attempts", 0),
            "reasons": reasons,
        },
    )


def generate(state: RAGState) -> RAGState:
    _check_cancelled(state)
    documents = state.get("documents", [])
    context, rendered_citations = render_context(documents)
    question = state.get("question", "") + state.get("prompt_suffix", "")
    attempts = state.get("generation_attempts", 0)

    if attempts > 0:
        prompt_text = STRICT_GENERATOR_PROMPT
    else:
        prompt_text = GENERATOR_PROMPT

    raw_answer = _invoke_text_chain(
        state,
        prompt_text,
        {
            "chat_history": state.get("chat_history", ""),
            "context": context,
            "question": question,
            "unsupported_claims": "\n".join(state.get("unsupported_claims", [])),
        },
    )
    # The API supplies prompt_suffix; nodes parse the `|||` suggestion
    # protocol through the shared app.suggestions helper.
    answer, suggestions = split_raw_answer(raw_answer)
    citations = parse_citations(answer, rendered_citations)
    if not citations:
        citations = _public_citations(rendered_citations)

    state["generation"] = answer
    state["suggestions"] = suggestions
    state["citations"] = citations
    return append_trace(
        state,
        "generate",
        f"attempt {attempts + 1}",
        {"context_chunks": len(documents)},
    )


def _parse_grounded(parsed: dict) -> tuple[bool, list[str]]:
    grounded = parsed.get("grounded")
    if isinstance(grounded, str):
        lowered = grounded.lower()
        if lowered not in {"true", "false"}:
            return False, []
        grounded = lowered == "true"
    elif not isinstance(grounded, bool):
        return False, []

    claims = parsed.get("unsupported_claims") or []
    if not isinstance(claims, list):
        return False, []
    return grounded, [claim for claim in claims if isinstance(claim, str)]


def check(state: RAGState) -> RAGState:
    _check_cancelled(state)
    documents = state.get("documents", [])
    context, _ = render_context(documents)
    parsed = invoke_json(
        _json_chain(GROUNDEDNESS_PROMPT),
        {
            "context": context,
            "question": state.get("question", ""),
            "answer": state.get("generation", ""),
        },
        on_call=lambda: _json_call(state),
    )
    if parsed is None:
        grounded, claims = False, []
        decision = "checker unavailable; ungrounded"
    else:
        grounded, claims = _parse_grounded(parsed)
        decision = "grounded" if grounded else "ungrounded"

    state["grounded"] = grounded
    state["unsupported_claims"] = claims
    if not grounded:
        _mark_generation_retry(state)
    else:
        state["unverified"] = False

    if state.get("unverified"):
        decision = "ungrounded (cap exhausted)"
    state = append_trace(
        state,
        "check",
        decision,
        {
            "unsupported_claims": len(state["unsupported_claims"]),
            "unverified": state.get("unverified", False),
        },
    )
    if state.get("unverified"):
        state = append_trace(
            state,
            "groundedness_exhausted",
            "ungrounded",
            {"generation_attempts": state.get("generation_attempts", 0)},
        )
    return state


def _mark_generation_retry(state: RAGState) -> None:
    state["generation_attempts"] = state.get("generation_attempts", 0) + 1
    if state["generation_attempts"] >= config.AGENT_MAX_GENERATION:
        state["unverified"] = True


def _web_search(query: str) -> str:
    from app.web_search import ddgs_search_simplified
    return ddgs_search_simplified(query, max_results=5)


def fallback(state: RAGState) -> RAGState:
    _check_cancelled(state)
    # Fallback answers never use previously retrieved document chunks. Clear
    # them so opt-in evaluation capture cannot leak stale retrieved context.
    state["documents"] = []
    question = state.get("question", "")
    if state.get("allow_web_fallback", True):
        try:
            web_data = _web_search(question)
            raw_answer = _invoke_text_chain(
                state,
                WEB_FALLBACK_PROMPT,
                {
                    "question": question + state.get("prompt_suffix", ""),
                    "web_data": web_data[:3000],
                },
            )
            answer, suggestions = split_raw_answer(raw_answer)
            state["generation"] = answer
            state["suggestions"] = suggestions
            state["citations"] = [
                {
                    "chunk_id": "",
                    "source_file": "Live Internet (DuckDuckGo Engine)",
                    "page": "Web Search",
                    "excerpt": web_data[:400] + "...",
                    "score": None,
                }
            ]
            state["used_web_fallback"] = True
            return append_trace(state, "fallback", "web", {})
        except Exception as exc:
            state["used_web_fallback"] = False
            state["generation"] = (
                "I don't know based on the provided documents."
            )
            state["suggestions"] = []
            state["citations"] = []
            return append_trace(
                state,
                "fallback",
                "web failed; honest answer",
                {"error": f"{type(exc).__name__}: {exc}"},
            )

    state["used_web_fallback"] = False
    state["generation"] = "I don't know based on the provided documents."
    state["suggestions"] = []
    state["citations"] = []
    return append_trace(state, "fallback", "honest answer", {})


def direct(state: RAGState) -> RAGState:
    raw_answer = _invoke_text_chain(
        state,
        DIRECT_PROMPT,
        {"question": state.get("question", "") + state.get("prompt_suffix", "")},
    )
    answer, suggestions = split_raw_answer(raw_answer)
    state["generation"] = answer
    state["suggestions"] = suggestions
    state["citations"] = []
    return append_trace(state, "direct", "smalltalk", {})


def _public_citations(citations: list[dict]) -> list[dict]:
    return [
        {key: value for key, value in citation.items() if key != "marker"}
        for citation in citations
    ]