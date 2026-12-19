"""LangGraph wiring for the agentic RAG pipeline."""

from langgraph.graph import END, StateGraph

from app import config
from app.pipelines.agentic.nodes import (
    analyze,
    check,
    direct,
    fallback,
    generate,
    grade,
    retrieve,
    rewrite,
)
from app.pipelines.agentic.state import RAGState
from app.state import brain


def route_after_analyze(state: RAGState) -> str:
    return "direct" if state.get("route") == "direct" else "retrieve"


def route_after_grade(state: RAGState) -> str:
    if len(state.get("documents", [])) >= config.MIN_RELEVANT_CHUNKS:
        return "generate"
    if state.get("retrieval_attempts", 0) <= config.AGENT_MAX_RETRIEVAL:
        return "retry"
    return "fallback"


def route_after_check(state: RAGState) -> str:
    if state.get("grounded"):
        return "end"
    if state.get("generation_attempts", 0) < config.AGENT_MAX_GENERATION:
        return "regenerate"
    return "end"


def build_graph():
    graph = StateGraph(RAGState)
    graph.add_node("analyze", analyze)
    graph.add_node("rewrite", rewrite)
    graph.add_node("retrieve", retrieve)
    graph.add_node("grade", grade)
    graph.add_node("generate", generate)
    graph.add_node("check", check)
    graph.add_node("fallback", fallback)
    graph.add_node("direct", direct)

    graph.set_entry_point("analyze")
    graph.add_conditional_edges(
        "analyze",
        route_after_analyze,
        {"direct": "direct", "retrieve": "rewrite"},
    )
    graph.add_edge("rewrite", "retrieve")
    graph.add_edge("retrieve", "grade")
    graph.add_conditional_edges(
        "grade",
        route_after_grade,
        {
            "generate": "generate",
            "retry": "rewrite",
            "fallback": "fallback",
        },
    )
    graph.add_edge("generate", "check")
    graph.add_conditional_edges(
        "check",
        route_after_check,
        {"end": END, "regenerate": "generate"},
    )
    graph.add_edge("fallback", END)
    graph.add_edge("direct", END)
    return graph.compile()


def get_graph():
    if brain.graph is None:
        brain.graph = build_graph()
    return brain.graph