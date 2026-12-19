"""Analysis, rewrite, and retrieval node tests."""

from langchain_core.documents import Document
from langchain_core.language_models.fake_chat_models import FakeListChatModel

from app import state as app_state
from app.pipelines.agentic import nodes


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
    def similarity_search_with_score(self, query, k):
        return [
            (
                Document(
                    page_content="dense retrieval text",
                    metadata={"chunk_id": "sha1:dense", "source_file": "d.pdf", "page": 1},
                ),
                0.1,
            )
        ]


def test_retrieve_uses_rewritten_query_and_reranks(monkeypatch):
    app_state.brain.reset()
    app_state.brain.vector_store = FakeStore()
    app_state.brain.docstore = [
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
    monkeypatch.setattr(
        nodes,
        "rerank",
        lambda query, candidates, top_k: [
            {
                "document": Document(
                    page_content="dense retrieval text",
                    metadata={"chunk_id": "sha1:dense", "source_file": "d.pdf", "page": 1},
                ),
                "score": 1.0,
                "channel": "reranked",
                "rank": 0,
            }
        ],
    )
    state = nodes.retrieve(
        {
            "question": "original",
            "rewritten_question": "retrieval augmented",
            "trace": [],
        }
    )
    app_state.brain.reset()

    assert [doc.metadata["chunk_id"] for doc in state["candidates"]] == ["sha1:dense"]
    assert state["trace"][-1]["step"] == "retrieve"


def test_retrieve_bm25_failure_keeps_dense_results(monkeypatch):
    app_state.brain.reset()
    app_state.brain.vector_store = FakeStore()
    app_state.brain.docstore = [
        {
            "chunk_id": "sha1:a",
            "page_content": "retrieval",
            "metadata": {"chunk_id": "sha1:a", "source_file": "a.pdf", "page": 1},
        }
    ]
    app_state.brain.bm25 = object()
    monkeypatch.setattr(
        nodes,
        "bm25_search",
        lambda *args, **kwargs: (_ for _ in ()).throw(RuntimeError("bm25 broke")),
    )
    monkeypatch.setattr(
        nodes,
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