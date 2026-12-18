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
    GRADER_PROMPT,
    REWRITER_PROMPT,
)
from app.pipelines.agentic.state import RAGState
from app.retrieval.dense import dense_search
from app.retrieval.hybrid import reciprocal_rank_fusion
from app.retrieval.rerank import rerank
from app.retrieval.sparse import bm25_search, build_bm25
from app.state import brain


def append_trace(
    state: RAGState, step: str, decision: str, detail: dict | None = None
) -> RAGState:
    trace = list(state.get("trace", []))
    trace.append({"step": step, "decision": decision, "detail": detail or {}})
    state["trace"] = trace
    return state


def _json_chain(prompt_text: str):
    return PromptTemplate.from_template(prompt_text) | get_llm(temperature=0) | StrOutputParser()


def analyze(state: RAGState) -> RAGState:
    parsed = invoke_json(
        _json_chain(ANALYZER_PROMPT), {"question": state.get("question", "")}
    )
    route = (parsed or {}).get("route")
    if route not in {"retrieve", "direct"}:
        route = "retrieve"
    state["route"] = route
    return append_trace(
        state, "analyze", route, {"reason": (parsed or {}).get("reason", "")}
    )


def rewrite(state: RAGState) -> RAGState:
    parsed = invoke_json(
        _json_chain(REWRITER_PROMPT),
        {
            "chat_history": state.get("chat_history", ""),
            "question": state.get("question", ""),
        },
    )
    query = (parsed or {}).get("query") or state.get("question", "")
    state["rewritten_question"] = query
    return append_trace(state, "rewrite", query, {})


def retrieve(state: RAGState) -> RAGState:
    query = state.get("rewritten_question") or state.get("question", "")
    dense = (
        dense_search(brain.vector_store, query, k=config.RETRIEVAL_TOP_N)
        if brain.vector_store is not None
        else []
    )
    if brain.bm25 is None and brain.docstore:
        try:
            brain.bm25 = build_bm25(brain.docstore)
        except Exception:
            brain.bm25 = None
    sparse = (
        bm25_search(brain.bm25, brain.docstore, query, k=config.RETRIEVAL_TOP_N)
        if brain.bm25 is not None
        else []
    )
    fused = reciprocal_rank_fusion(dense, sparse, top_n=config.RETRIEVAL_TOP_N)
    try:
        reranked = rerank(query, fused, top_k=config.RERANK_FINAL_K)
        decision = f"{len(reranked)} candidates"
    except Exception as exc:
        reranked = [
            {**item, "channel": "rrf_fallback", "rank": rank}
            for rank, item in enumerate(fused[: config.RERANK_FINAL_K])
        ]
        decision = f"fallback to fused ({type(exc).__name__})"
    state["candidates"] = [item["document"] for item in reranked]
    return append_trace(
        state,
        "retrieve",
        decision,
        {"dense": len(dense), "sparse": len(sparse), "fused": len(fused)},
    )


def grade(state: RAGState) -> RAGState:
    candidates = state.get("candidates", [])
    question = state.get("rewritten_question") or state.get("question", "")
    if not candidates:
        state["documents"] = []
        state["retrieval_attempts"] = state.get("retrieval_attempts", 0) + 1
        return append_trace(state, "grade", "no candidates", {"relevant": 0})

    excerpts = "\n\n".join(
        f"[{index}] {document.page_content}"
        for index, document in enumerate(candidates)
    )
    parsed = invoke_json(
        _json_chain(GRADER_PROMPT),
        {"question": question, "excerpts": excerpts},
    )
    grades = (parsed or {}).get("grades")
    if not isinstance(grades, list):
        # Grader failure is conservative: keep candidates rather than drop
        # every document and force a retry.
        state["documents"] = list(candidates)
        return append_trace(
            state, "grade", "grader unavailable; kept candidates", {}
        )

    relevant = []
    for item in grades:
        if not isinstance(item, dict):
            continue
        index = item.get("index")
        verdict = str(item.get("relevant", "")).lower()
        if isinstance(index, int) and 0 <= index < len(candidates) and verdict == "yes":
            relevant.append(candidates[index])

    state["documents"] = relevant
    if len(relevant) < config.MIN_RELEVANT_CHUNKS:
        state["retrieval_attempts"] = state.get("retrieval_attempts", 0) + 1
    return append_trace(
        state,
        "grade",
        f"{len(relevant)} relevant",
        {"retrieval_attempts": state.get("retrieval_attempts", 0)},
    )


def generate(state: RAGState) -> RAGState:
    return append_trace(state, "generate", "stub")


def check(state: RAGState) -> RAGState:
    return append_trace(state, "check", "stub")


def fallback(state: RAGState) -> RAGState:
    return append_trace(state, "fallback", "stub")


def direct(state: RAGState) -> RAGState:
    return append_trace(state, "direct", "stub")