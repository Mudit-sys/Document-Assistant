"""Analysis, rewrite, and retrieval node tests."""

from langchain_core.documents import Document
from langchain_core.language_models.fake_chat_models import FakeListChatModel
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda

from app import state as app_state
from app.pipelines.agentic import nodes
from app.retrieval import pipeline as retrieval_pipeline


def _patch_llm(monkeypatch, responses):
    monkeypatch.setattr(
        nodes,
        "get_llm",
        lambda temperature=0: FakeListChatModel(responses=responses),
    )


def test_analyze_routes_greeting_direct(monkeypatch):
    _patch_llm(monkeypatch, ['{"route": "direct", "reason": "greeting"}'])
    state = nodes.analyze({"question": "hello", "trace": []})
    assert state["route"] == "direct"
    assert state["trace"][-1]["step"] == "analyze"


def test_analyzer_prompt_biases_toward_retrieval():
    from app.pipelines.agentic.prompts import ANALYZER_PROMPT

    assert "When unsure, choose" in ANALYZER_PROMPT
    assert "retrieve" in ANALYZER_PROMPT


def test_analyzer_routes_ambiguous_document_question_to_retrieve(monkeypatch):
    _patch_llm(monkeypatch, ['{"route": "retrieve", "reason": "ambiguous"}'])
    state = nodes.analyze({"question": "what about it?", "trace": []})
    assert state["route"] == "retrieve"


def test_rewrite_includes_previous_query_and_grader_reasons(monkeypatch):
    prompts = []

    def fake_llm(prompt_value):
        prompts.append(str(prompt_value))
        return AIMessage(content='{"query": "new query"}')

    monkeypatch.setattr(
        nodes, "get_llm", lambda temperature=0: RunnableLambda(fake_llm)
    )
    state = nodes.rewrite(
        {
            "question": "q",
            "rewritten_question": "old query",
            "grader_reasons": ["wrong topic"],
            "trace": [],
        }
    )

    assert "old query" in prompts[0]
    assert "wrong topic" in prompts[0]
    assert state["rewritten_question"] == "new query"


def test_analyze_counts_llm_calls(monkeypatch):
    _patch_llm(monkeypatch, ["bad", "still bad"])
    state = nodes.analyze({"question": "q", "trace": [], "_llm_calls": 0})
    assert state["route"] == "retrieve"
    assert state["_llm_calls"] == 2


def test_rewrite_produces_standalone_query(monkeypatch):
    _patch_llm(monkeypatch, ['{"query": "standalone RAG question"}'])
    state = nodes.rewrite(
        {"question": "what about it?", "chat_history": "User: RAG", "trace": []}
    )
    assert state["rewritten_question"] == "standalone RAG question"


class FakeStore:
    def __init__(self):
        self.queries = []

    def similarity_search_with_score(self, query, k):
        self.queries.append((query, k))
        return [
            (
                Document(
                    page_content="dense retrieval text",
                    metadata={"chunk_id": "sha1:dense", "source_file": "d.pdf", "page": 1, "chat_id": None},
                ),
                0.1,
            )
        ]


def test_retrieve_uses_rewritten_query_and_reranks(monkeypatch):
    app_state.brain.reset()
    store = FakeStore()
    app_state.brain.vector_store = store
    app_state.brain.docstore = [
        {
            "chunk_id": "sha1:a",
            "page_content": "retrieval augmented generation",
            "metadata": {"chunk_id": "sha1:a", "source_file": "a.pdf", "page": 1, "chat_id": None},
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
    seen = {}

    def fake_bm25(index, records, query, k, chat_id=None):
        seen["bm25_query"] = query
        return []

    def fake_rerank(query, candidates, top_k):
        seen["rerank_query"] = query
        return [
            {
                "document": Document(
                    page_content="dense retrieval text",
                    metadata={"chunk_id": "sha1:dense", "source_file": "d.pdf", "page": 1, "chat_id": None},
                ),
                "score": 1.0,
                "channel": "reranked",
                "rank": 0,
            }
        ]

    monkeypatch.setattr(retrieval_pipeline, "bm25_search", fake_bm25)
    monkeypatch.setattr(retrieval_pipeline, "rerank", fake_rerank)
    state = nodes.retrieve(
        {
            "question": "original",
            "rewritten_question": "retrieval augmented",
            "trace": [],
        }
    )
    app_state.brain.reset()

    assert store.queries[0][0] == "retrieval augmented"
    assert seen["bm25_query"] == "retrieval augmented"
    assert seen["rerank_query"] == "retrieval augmented"
    assert [doc.metadata["chunk_id"] for doc in state["candidates"]] == ["sha1:dense"]
    assert state["trace"][-1]["step"] == "retrieve"


def test_retrieve_bm25_failure_keeps_dense_results(monkeypatch):
    app_state.brain.reset()
    app_state.brain.vector_store = FakeStore()
    app_state.brain.docstore = [
        {
            "chunk_id": "sha1:a",
            "page_content": "retrieval",
            "metadata": {"chunk_id": "sha1:a", "source_file": "a.pdf", "page": 1, "chat_id": None},
        }
    ]
    app_state.brain.bm25 = object()
    monkeypatch.setattr(
        retrieval_pipeline,
        "bm25_search",
        lambda *args, **kwargs: (_ for _ in ()).throw(RuntimeError("bm25 broke")),
    )
    monkeypatch.setattr(
        retrieval_pipeline,
        "rerank",
        lambda query, candidates, top_k: [
            {
                "document": candidates[0]["document"],
                "score": 1.0,
                "channel": "reranked",
                "rank": 0,
            }
        ],
    )

    state = nodes.retrieve(
        {"question": "q", "rewritten_question": "q", "trace": []}
    )
    app_state.brain.reset()

    assert state["candidates"]
    assert "sparse_error" in state["trace"][-1]["detail"]
    assert state["trace"][-1]["detail"]["dense"] == 1
    assert state["trace"][-1]["detail"]["sparse"] == 0


def test_retrieve_bm25_build_failure_degrades_to_dense(monkeypatch):
    app_state.brain.reset()
    app_state.brain.vector_store = FakeStore()
    app_state.brain.docstore = [
        {
            "chunk_id": "sha1:a",
            "page_content": "retrieval",
            "metadata": {"chunk_id": "sha1:a", "source_file": "a.pdf", "page": 1, "chat_id": None},
        }
    ]
    monkeypatch.setattr(
        retrieval_pipeline,
        "build_bm25",
        lambda records: (_ for _ in ()).throw(RuntimeError("build failed")),
    )
    monkeypatch.setattr(
        retrieval_pipeline,
        "rerank",
        lambda query, candidates, top_k: [
            {
                "document": candidates[0]["document"],
                "score": 1.0,
                "channel": "reranked",
                "rank": 0,
            }
        ],
    )

    state = nodes.retrieve(
        {"question": "q", "rewritten_question": "q", "trace": []}
    )
    app_state.brain.reset()

    assert state["candidates"]
    assert "sparse_error" in state["trace"][-1]["detail"]


def test_retrieve_reranker_failure_uses_fused_fallback(monkeypatch):
    app_state.brain.reset()
    app_state.brain.vector_store = FakeStore()
    app_state.brain.docstore = [
        {
            "chunk_id": "sha1:a",
            "page_content": "retrieval",
            "metadata": {"chunk_id": "sha1:a", "source_file": "a.pdf", "page": 1, "chat_id": None},
        }
    ]
    monkeypatch.setattr(
        retrieval_pipeline,
        "rerank",
        lambda *args, **kwargs: (_ for _ in ()).throw(RuntimeError("rerank failed")),
    )

    state = nodes.retrieve(
        {"question": "q", "rewritten_question": "q", "trace": []}
    )
    app_state.brain.reset()

    assert state["candidates"]
    assert state["trace"][-1]["decision"].startswith("fallback to fused")
    assert "rerank_error" in state["trace"][-1]["detail"]