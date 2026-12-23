"""LangGraph wiring and pipeline wrapper tests."""

from langchain_core.documents import Document
from langchain_core.language_models.fake_chat_models import FakeListChatModel
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda

from app import state as app_state
from app.pipelines.agentic import graph as graph_module
from app.pipelines.agentic import nodes
from app.pipelines.agentic import pipeline as pipeline_module
from app.retrieval import pipeline as retrieval_pipeline


class FakeStore:
    def similarity_search_with_score(self, query, k):
        return [
            (
                Document(
                    page_content="retrieval augmented generation",
                    metadata={"chunk_id": "sha1:a", "source_file": "a.pdf", "page": 1, "chat_id": None},
                ),
                0.1,
            )
        ]


def _docstore():
    return [
        {
            "chunk_id": "sha1:a",
            "page_content": "retrieval augmented generation",
            "metadata": {"chunk_id": "sha1:a", "source_file": "a.pdf", "page": 1},
        },
        {
            "chunk_id": "sha1:b",
            "page_content": "cooking pasta",
            "metadata": {"chunk_id": "sha1:b", "source_file": "b.pdf", "page": 2, "chat_id": None},
        },
        {
            "chunk_id": "sha1:c",
            "page_content": "retrieval models",
            "metadata": {"chunk_id": "sha1:c", "source_file": "c.pdf", "page": 3, "chat_id": None},
        },
    ]


def _fixed_rerank(query, candidates, top_k):
    return [
        {
            "document": Document(
                page_content="retrieval augmented generation",
                metadata={"chunk_id": "sha1:a", "source_file": "a.pdf", "page": 1, "chat_id": None},
            ),
            "score": 1.0,
            "channel": "reranked",
            "rank": 0,
        }
    ]


def _patch_llm(monkeypatch, responses):
    fake = FakeListChatModel(responses=responses)
    monkeypatch.setattr(nodes, "get_llm", lambda temperature=0: fake)


def test_graph_greeting_routes_to_direct(monkeypatch):
    app_state.brain.reset()
    _patch_llm(monkeypatch, ['{"route": "direct", "reason": "hi"}', "Hello!"])
    graph = graph_module.build_graph()

    final = graph.invoke(
        {
            "question": "hello",
            "trace": [],
            "retrieval_attempts": 0,
            "generation_attempts": 0,
        }
    )

    assert final["route"] == "direct"
    assert final["generation"] == "Hello!"
    assert final["citations"] == []


def test_graph_full_retrieve_generate_path(monkeypatch):
    app_state.brain.reset()
    app_state.brain.vector_store = FakeStore()
    app_state.brain.docstore = _docstore()
    monkeypatch.setattr(retrieval_pipeline, "rerank", _fixed_rerank)
    _patch_llm(
        monkeypatch,
        [
            '{"route": "retrieve", "reason": "fact"}',
            '{"query": "retrieval augmented"}',
            '{"grades": [{"index": 0, "relevant": "yes"}]}',
            "Answer [C1].|||Q1?",
            '{"grounded": true, "unsupported_claims": []}',
        ],
    )
    graph = graph_module.build_graph()

    final = graph.invoke(
        {
            "question": "What is RAG?",
            "chat_history": "",
            "trace": [],
            "retrieval_attempts": 0,
            "generation_attempts": 0,
        }
    )
    app_state.brain.reset()

    assert final["generation"] == "Answer [C1]."
    assert [c["chunk_id"] for c in final["citations"]] == ["sha1:a"]
    assert final["suggestions"] == ["Q1?"]
    assert [step["step"] for step in final["trace"]] == [
        "analyze",
        "rewrite",
        "retrieve",
        "grade",
        "generate",
        "check",
    ]


def test_graph_irrelevant_docs_retry_then_fallback(monkeypatch):
    app_state.brain.reset()
    app_state.brain.vector_store = FakeStore()
    app_state.brain.docstore = _docstore()
    monkeypatch.setattr(retrieval_pipeline, "rerank", _fixed_rerank)
    _patch_llm(
        monkeypatch,
        [
            '{"route": "retrieve", "reason": "fact"}',
            '{"query": "retrieval augmented"}',
            '{"grades": [{"index": 0, "relevant": "no"}]}',
            '{"query": "retrieval augmented"}',
            '{"grades": [{"index": 0, "relevant": "no"}]}',
            '{"query": "retrieval augmented"}',
            '{"grades": [{"index": 0, "relevant": "no"}]}',
        ],
    )
    graph = graph_module.build_graph()

    final = graph.invoke(
        {
            "question": "What is RAG?",
            "chat_history": "",
            "trace": [],
            "retrieval_attempts": 0,
            "generation_attempts": 0,
            "allow_web_fallback": False,
        }
    )
    app_state.brain.reset()

    assert final["retrieval_attempts"] == 3
    assert "don't know" in final["generation"].lower()
    assert final["used_web_fallback"] is False
    assert len([s for s in final["trace"] if s["step"] == "grade"]) == 3


def test_pipeline_run_uses_graph_and_returns_uniform_result(monkeypatch):
    class FakeGraph:
        def invoke(self, state):
            return {
                **state,
                "generation": "ok",
                "suggestions": ["q"],
                "citations": [],
                "_llm_calls": 1,
                "trace": [{"step": "direct", "decision": "smalltalk", "detail": {}}],
            }

    monkeypatch.setattr(pipeline_module, "get_graph", lambda: FakeGraph())
    result = pipeline_module.run({"query": "hi"})

    assert result["answer"] == "ok"
    assert result["suggestions"] == ["q"]
    assert result["usage"]["llm_calls"] == 1


def test_pipeline_captures_graded_documents_only_when_requested(monkeypatch):
    graded = Document(
        page_content="graded evidence text " * 50,
        metadata={"chunk_id": "sha1:graded", "source_file": "g.pdf", "page": 4},
    )
    candidate = Document(
        page_content="ungraded candidate",
        metadata={"chunk_id": "sha1:candidate", "source_file": "c.pdf", "page": 1},
    )

    class FakeGraph:
        def invoke(self, state):
            return {
                **state,
                "generation": "ok",
                "suggestions": [],
                "citations": [],
                "_llm_calls": 1,
                "candidates": [candidate],
                "documents": [graded],
                "trace": [{"step": "direct", "decision": "smalltalk", "detail": {}}],
            }

    monkeypatch.setattr(pipeline_module, "get_graph", lambda: FakeGraph())
    captured = pipeline_module.run({"query": "hi", "capture_context": True})
    plain = pipeline_module.run({"query": "hi"})

    assert "captured_context" not in plain
    assert captured["captured_context"] == [
        {
            "chunk_id": "sha1:graded",
            "source_file": "g.pdf",
            "page": 4,
            "page_content": graded.page_content,
        }
    ]


def test_pipeline_fallback_capture_clears_stale_documents(monkeypatch):
    stale = Document(
        page_content="stale retrieved context",
        metadata={"chunk_id": "sha1:stale", "source_file": "stale.pdf", "page": 2},
    )

    class FallbackGraph:
        def invoke(self, state):
            state["documents"] = [stale]
            return nodes.fallback(state)

    monkeypatch.setattr(pipeline_module, "get_graph", lambda: FallbackGraph())
    result = pipeline_module.run(
        {
            "query": "What is the secret GPU count?",
            "allow_web_fallback": False,
            "capture_context": True,
        }
    )

    assert "don't know" in result["answer"].lower()
    assert result["captured_context"] == []
    assert result["citations"] == []


def test_pipeline_web_fallback_capture_stays_empty_despite_stale_documents(monkeypatch):
    stale = Document(
        page_content="stale retrieved context",
        metadata={"chunk_id": "sha1:stale", "source_file": "stale.pdf", "page": 2},
    )
    monkeypatch.setattr(nodes, "_web_search", lambda query: "fresh web snippet")
    _patch_llm(monkeypatch, ["Web-backed answer."])

    class WebFallbackGraph:
        def invoke(self, state):
            state["documents"] = [stale]
            return nodes.fallback(state)

    monkeypatch.setattr(pipeline_module, "get_graph", lambda: WebFallbackGraph())
    result = pipeline_module.run(
        {
            "query": "What is the latest release?",
            "allow_web_fallback": True,
            "capture_context": True,
        }
    )

    assert result["answer"] == "Web-backed answer."
    assert result["usage"]["fallback_used"] is True
    assert result["citations"][0]["source_file"] == "Live Internet (DuckDuckGo Engine)"
    assert result["captured_context"] == []


def test_pipeline_returns_error_result_when_graph_build_fails(monkeypatch):
    def fail():
        raise RuntimeError("graph build failed")

    monkeypatch.setattr(pipeline_module, "get_graph", fail)
    result = pipeline_module.run({"query": "q"})

    assert "don't know" in result["answer"].lower()
    assert result["trace"][-1]["step"] == "error"
    assert "graph build failed" in result["trace"][-1]["detail"]["error"]


def test_pipeline_usage_marks_unverified_answers(monkeypatch):
    app_state.brain.reset()
    app_state.brain.vector_store = FakeStore()
    app_state.brain.docstore = _docstore()
    monkeypatch.setattr(retrieval_pipeline, "rerank", _fixed_rerank)
    responses = [
        '{"route": "retrieve", "reason": "fact"}',
        '{"query": "q"}',
        '{"grades": [{"index": 0, "relevant": "yes"}]}',
        "Answer1|||Q1?",
        '{"grounded": false, "unsupported_claims": ["bad"]}',
        "Answer2|||Q1?",
        '{"grounded": false, "unsupported_claims": ["still bad"]}',
    ]
    _patch_llm(monkeypatch, responses)
    try:
        result = pipeline_module.run({"query": "q", "allow_web_fallback": False})
    finally:
        app_state.brain.reset()

    assert result["answer"] == "Answer2"
    assert result["usage"]["unverified"] is True
    assert result["usage"]["grounded"] is False
    assert any(
        step["step"] == "groundedness_exhausted" for step in result["trace"]
    )


def test_pipeline_timeout_stops_subsequent_nodes(monkeypatch):
    import threading
    import time

    cancelled = threading.Event()

    class SlowGraph:
        def invoke(self, state):
            state["trace"].append({"step": "one", "decision": "", "detail": {}})
            time.sleep(0.2)
            event = state.get("_cancel_event")
            if event is not None and event.is_set():
                cancelled.set()
                raise RuntimeError("cancelled")
            state["trace"].append({"step": "two", "decision": "", "detail": {}})
            return state

    monkeypatch.setattr(pipeline_module, "get_graph", lambda: SlowGraph())
    monkeypatch.setattr(
        pipeline_module.config, "AGENT_TOTAL_TIMEOUT_S", 0.05
    )
    result = pipeline_module.run({"query": "q"})

    assert result["trace"][-1]["step"] == "timeout"
    assert cancelled.wait(1)
    assert [step["step"] for step in result["trace"]] == ["one", "timeout"]


def test_graph_ungrounded_regenerates_until_cap(monkeypatch):
    app_state.brain.reset()
    app_state.brain.vector_store = FakeStore()
    app_state.brain.docstore = _docstore()
    monkeypatch.setattr(retrieval_pipeline, "rerank", _fixed_rerank)

    responses = [
        '{"route": "retrieve", "reason": "fact"}',
        '{"query": "q"}',
        '{"grades": [{"index": 0, "relevant": "yes"}]}',
        "Answer1|||Q1?",
        '{"grounded": false, "unsupported_claims": ["bad claim"]}',
        "Answer2|||Q1?",
        '{"grounded": false, "unsupported_claims": ["still bad"]}',
    ]
    prompts = []

    def fake_llm(prompt_value):
        prompts.append(str(prompt_value))
        return AIMessage(content=responses[len(prompts) - 1])

    monkeypatch.setattr(
        nodes, "get_llm", lambda temperature=0: RunnableLambda(fake_llm)
    )
    graph = graph_module.build_graph()

    final = graph.invoke(
        {
            "question": "What is RAG?",
            "chat_history": "",
            "trace": [],
            "retrieval_attempts": 0,
            "generation_attempts": 0,
        }
    )
    app_state.brain.reset()

    assert final["generation"] == "Answer2"
    assert final["generation_attempts"] == 2
    assert final["unverified"] is True
    assert len([s for s in final["trace"] if s["step"] == "generate"]) == 2
    assert len([s for s in final["trace"] if s["step"] == "check"]) == 2
    assert any(s["step"] == "groundedness_exhausted" for s in final["trace"])
    assert "Unsupported claims to avoid" in prompts[5]
    assert "bad claim" in prompts[5]