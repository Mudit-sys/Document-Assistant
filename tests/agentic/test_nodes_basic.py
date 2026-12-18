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


def test_analyze_defaults_to_retrieve_on_bad_json(monkeypatch):
    _patch_llm(monkeypatch, ["not json", "still not json"])
    state = nodes.analyze({"question": "What is RAG?", "trace": []})
    assert state["route"] == "retrieve"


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