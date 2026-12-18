"""LangGraph wiring and pipeline wrapper tests."""

from langchain_core.documents import Document
from langchain_core.language_models.fake_chat_models import FakeListChatModel

from app import state as app_state
from app.pipelines.agentic import graph as graph_module
from app.pipelines.agentic import nodes
from app.pipelines.agentic import pipeline as pipeline_module


class FakeStore:
    def similarity_search_with_score(self, query, k):
        return [
            (
                Document(
                    page_content="retrieval augmented generation",
                    metadata={"chunk_id": "sha1:a", "source_file": "a.pdf", "page": 1},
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
            "metadata": {"chunk_id": "sha1:b", "source_file": "b.pdf", "page": 2},
        },
        {
            "chunk_id": "sha1:c",
            "page_content": "retrieval models",
            "metadata": {"chunk_id": "sha1:c", "source_file": "c.pdf", "page": 3},
        },
    ]


def _fixed_rerank(query, candidates, top_k):
    return [
        {
            "document": Document(
                page_content="retrieval augmented generation",
                metadata={"chunk_id": "sha1:a", "source_file": "a.pdf", "page": 1},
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
    monkeypatch.setattr(nodes, "rerank", _fixed_rerank)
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
    monkeypatch.setattr(nodes, "rerank", _fixed_rerank)
    _patch_llm(
        monkeypatch,
        [
            '{"route": "retrieve", "reason": "fact"}',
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

    assert final["retrieval_attempts"] == 2
    assert "don't know" in final["generation"].lower()
    assert final["used_web_fallback"] is False
    assert len([s for s in final["trace"] if s["step"] == "grade"]) == 2


def test_pipeline_run_uses_graph_and_returns_uniform_result(monkeypatch):
    class FakeGraph:
        def invoke(self, state):
            return {
                **state,
                "generation": "ok",
                "suggestions": ["q"],
                "citations": [],
                "trace": [{"step": "direct", "decision": "smalltalk", "detail": {}}],
            }

    monkeypatch.setattr(pipeline_module, "get_graph", lambda: FakeGraph())
    result = pipeline_module.run({"query": "hi"})

    assert result["answer"] == "ok"
    assert result["suggestions"] == ["q"]
    assert result["usage"]["llm_calls"] == 1