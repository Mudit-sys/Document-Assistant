"""Advanced hybrid+rerank pipeline contract tests."""

from unittest.mock import MagicMock

from langchain_core.documents import Document
from langchain_core.language_models.fake_chat_models import FakeListChatModel

from app import state as app_state
from app.pipelines import advanced


class FakeStore:
    def similarity_search_with_score(self, query, k):
        return [
            (
                Document(
                    page_content="dense text",
                    metadata={"chunk_id": "sha1:dense", "source_file": "d.pdf", "page": 1},
                ),
                0.1,
            )
        ]


def _docstore():
    return [
        {
            "chunk_id": "sha1:sparse",
            "page_content": "sparse retrieval text",
            "metadata": {"chunk_id": "sha1:sparse", "source_file": "s.pdf", "page": 2},
        },
        {
            "chunk_id": "sha1:other",
            "page_content": "unrelated cooking text",
            "metadata": {"chunk_id": "sha1:other", "source_file": "o.pdf", "page": 3},
        },
        {
            "chunk_id": "sha1:third",
            "page_content": "another retrieval note",
            "metadata": {"chunk_id": "sha1:third", "source_file": "t.pdf", "page": 4},
        },
    ]


def test_advanced_run_returns_uniform_result(monkeypatch):
    app_state.brain.reset()
    app_state.brain.vector_store = FakeStore()
    app_state.brain.docstore = _docstore()
    reranked_doc = Document(
        page_content="dense text",
        metadata={"chunk_id": "sha1:dense", "source_file": "d.pdf", "page": 1},
    )
    monkeypatch.setattr(
        advanced,
        "rerank",
        lambda query, candidates, top_k: [
            {
                "document": reranked_doc,
                "score": 0.9,
                "channel": "reranked",
                "rank": 0,
            }
        ],
    )
    monkeypatch.setattr(
        advanced,
        "get_llm",
        lambda temperature=0: FakeListChatModel(
            responses=["Answer [C1].|||Q1?|||Q2?|||Q3?"]
        ),
    )

    try:
        result = advanced.run(
            {
                "query": "retrieval",
                "prompt_suffix": "",
                "chat_history": "",
                "language": "English",
            }
        )
    finally:
        app_state.brain.reset()

    assert result["answer"] == "Answer [C1]."
    assert result["suggestions"] == ["Q1?", "Q2?", "Q3?"]
    assert [c["chunk_id"] for c in result["citations"]] == ["sha1:dense"]
    assert result["usage"]["llm_calls"] == 1
    steps = [entry["step"] for entry in result["trace"]]
    assert steps == ["dense", "sparse", "rrf", "rerank", "generate"]


def test_advanced_falls_back_when_reranker_fails(monkeypatch):
    app_state.brain.reset()
    app_state.brain.vector_store = FakeStore()
    app_state.brain.docstore = _docstore()

    def fail(*args, **kwargs):
        raise RuntimeError("reranker unavailable")

    monkeypatch.setattr(advanced, "rerank", fail)
    monkeypatch.setattr(
        advanced,
        "get_llm",
        lambda temperature=0: FakeListChatModel(responses=["Answer|||Q1?"]),
    )

    try:
        result = advanced.run(
            {
                "query": "retrieval",
                "prompt_suffix": "",
                "chat_history": "",
                "language": "English",
            }
        )
    finally:
        app_state.brain.reset()

    rerank_step = next(step for step in result["trace"] if step["step"] == "rerank")
    assert rerank_step["decision"] == "fallback to fused"
    assert result["answer"] == "Answer"
    assert result["citations"]