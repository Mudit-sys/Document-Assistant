"""Advanced hybrid+rerank pipeline contract tests."""

from unittest.mock import MagicMock

from langchain_core.documents import Document
from langchain_core.language_models.fake_chat_models import FakeListChatModel
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda

from app import state as app_state
from app.pipelines import advanced
from app.retrieval import pipeline as retrieval_pipeline


class FakeStore:
    def similarity_search_with_score(self, query, k):
        return [
            (
                Document(
                    page_content="dense text",
                    metadata={"chunk_id": "sha1:dense", "source_file": "d.pdf", "page": 1, "chat_id": None},
                ),
                0.1,
            )
        ]


def _docstore():
    return [
        {
            "chunk_id": "sha1:sparse",
            "page_content": "sparse retrieval text",
            "metadata": {"chunk_id": "sha1:sparse", "source_file": "s.pdf", "page": 2, "chat_id": None},
        },
        {
            "chunk_id": "sha1:other",
            "page_content": "unrelated cooking text",
            "metadata": {"chunk_id": "sha1:other", "source_file": "o.pdf", "page": 3, "chat_id": None},
        },
        {
            "chunk_id": "sha1:third",
            "page_content": "another retrieval note",
            "metadata": {"chunk_id": "sha1:third", "source_file": "t.pdf", "page": 4, "chat_id": None},
        },
    ]


def test_advanced_run_returns_uniform_result(monkeypatch):
    app_state.brain.reset()
    app_state.brain.vector_store = FakeStore()
    app_state.brain.docstore = _docstore()
    reranked_doc = Document(
        page_content="dense text",
        metadata={"chunk_id": "sha1:dense", "source_file": "d.pdf", "page": 1, "chat_id": None},
    )
    monkeypatch.setattr(
        retrieval_pipeline,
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
                "chat_id": "test-chat",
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

    monkeypatch.setattr(retrieval_pipeline, "rerank", fail)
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
                "chat_id": "test-chat",
            }
        )
    finally:
        app_state.brain.reset()

    rerank_step = next(step for step in result["trace"] if step["step"] == "rerank")
    assert rerank_step["decision"].startswith("fallback to fused")
    assert "RuntimeError" in rerank_step["detail"]["error"]
    assert result["answer"] == "Answer"
    assert result["citations"]


def test_advanced_handles_empty_store_and_docstore(monkeypatch):
    app_state.brain.reset()
    monkeypatch.setattr(
        advanced,
        "get_llm",
        lambda temperature=0: FakeListChatModel(responses=["No docs.|||Q1?"]),
    )
    try:
        result = advanced.run(
            {
                "query": "anything",
                "prompt_suffix": "",
                "chat_history": "",
                "language": "English",
                "chat_id": "test-chat",
            }
        )
    finally:
        app_state.brain.reset()

    assert result["answer"] == "No docs."
    assert result["citations"] == []
    assert [step["step"] for step in result["trace"]] == [
        "dense",
        "sparse",
        "rrf",
        "rerank",
        "generate",
    ]


def test_advanced_passes_suffix_and_history_to_llm(monkeypatch):
    app_state.brain.reset()
    app_state.brain.vector_store = FakeStore()
    app_state.brain.docstore = _docstore()
    calls = []

    def fake_llm(prompt_value):
        calls.append(str(prompt_value))
        return AIMessage(content="Answer|||Q1?")

    monkeypatch.setattr(
        advanced,
        "get_llm",
        lambda temperature=0: RunnableLambda(fake_llm),
    )
    monkeypatch.setattr(
        retrieval_pipeline, "rerank", lambda query, candidates, top_k: []
    )
    try:
        advanced.run(
            {
                "query": "retrieval",
                "prompt_suffix": " SUFFIX_INSTRUCTION",
                "chat_history": "User: earlier question",
                "language": "English",
            }
        )
        assert app_state.brain.bm25 is not None
    finally:
        app_state.brain.reset()

    assert "SUFFIX_INSTRUCTION" in calls[0]
    assert "User: earlier question" in calls[0]


def test_advanced_captures_full_context_only_when_requested(monkeypatch):
    app_state.brain.reset()
    app_state.brain.vector_store = FakeStore()
    app_state.brain.docstore = _docstore()
    full_text = "dense text " * 100
    reranked_doc = Document(
        page_content=full_text,
        metadata={"chunk_id": "sha1:dense", "source_file": "d.pdf", "page": 1, "chat_id": None},
    )
    monkeypatch.setattr(
        retrieval_pipeline,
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
        lambda temperature=0: FakeListChatModel(responses=["Answer [C1]."]),
    )
    try:
        captured = advanced.run(
            {
                "query": "retrieval",
                "chat_history": "",
                "language": "English",
                "chat_id": "eval",
                "capture_context": True,
            }
        )
        plain = advanced.run(
            {
                "query": "retrieval",
                "chat_history": "",
                "language": "English",
                "chat_id": "eval",
            }
        )
    finally:
        app_state.brain.reset()

    assert "captured_context" not in plain
    assert captured["captured_context"] == [
        {
            "chunk_id": "sha1:dense",
            "source_file": "d.pdf",
            "page": 1,
            "page_content": full_text,
        }
    ]


def test_retrieval_pipeline_passes_configured_rrf_weights(monkeypatch):
    from app import config

    app_state.brain.reset()
    app_state.brain.vector_store = FakeStore()
    app_state.brain.docstore = _docstore()
    captured = {}

    def fake_rrf(dense, sparse, **kwargs):
        captured.update(kwargs)
        return []

    monkeypatch.setattr(retrieval_pipeline, "reciprocal_rank_fusion", fake_rrf)
    monkeypatch.setattr(
        retrieval_pipeline,
        "rerank",
        lambda query, candidates, top_k: [],
    )
    trace = []
    try:
        result = retrieval_pipeline.retrieve_candidates(
            "retrieval",
            trace=trace,
            chat_id="eval",
        )
    finally:
        app_state.brain.reset()

    assert result == []
    assert captured["dense_weight"] == config.DENSE_WEIGHT == 1.0
    assert captured["sparse_weight"] == config.SPARSE_WEIGHT == 2.0
    rrf_step = next(step for step in trace if step["step"] == "rrf")
    assert rrf_step["detail"] == {"k": 60}


def test_advanced_rerank_k_override_defaults_to_config(monkeypatch):
    from app import config

    app_state.brain.reset()
    app_state.brain.vector_store = FakeStore()
    app_state.brain.docstore = _docstore()
    calls = []

    def fake_rerank(query, candidates, top_k):
        calls.append(top_k)
        return []

    monkeypatch.setattr(retrieval_pipeline, "rerank", fake_rerank)
    monkeypatch.setattr(
        advanced,
        "get_llm",
        lambda temperature=0: FakeListChatModel(responses=["Answer"]),
    )
    try:
        advanced.run(
            {
                "query": "retrieval",
                "chat_history": "",
                "language": "English",
                "chat_id": "eval",
            }
        )
        advanced.run(
            {
                "query": "retrieval",
                "chat_history": "",
                "language": "English",
                "chat_id": "eval",
                "rerank_k": 3,
            }
        )
    finally:
        app_state.brain.reset()

    assert calls == [config.RERANK_FINAL_K, 3]