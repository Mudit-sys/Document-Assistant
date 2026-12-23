"""Relevance grading tests."""

from langchain_core.documents import Document
from langchain_core.language_models.fake_chat_models import FakeListChatModel

from app.pipelines.agentic import nodes


def _docs():
    return [
        Document(page_content="relevant text", metadata={"chunk_id": "a"}),
        Document(page_content="irrelevant text", metadata={"chunk_id": "b"}),
    ]


def _patch_llm(monkeypatch, responses):
    monkeypatch.setattr(
        nodes,
        "get_llm",
        lambda temperature=0: FakeListChatModel(responses=responses),
    )


def test_grade_filters_to_relevant_documents(monkeypatch):
    _patch_llm(
        monkeypatch,
        [
            '{"grades": [{"index": 0, "relevant": "yes", "reason": "on topic"}, '
            '{"index": 1, "relevant": "no", "reason": "unrelated"}]}'
        ],
    )
    state = nodes.grade({"candidates": _docs(), "question": "q", "trace": []})
    assert [doc.metadata["chunk_id"] for doc in state["documents"]] == ["a"]
    assert state["grader_reasons"] == ["on topic", "unrelated"]
    assert state.get("retrieval_attempts", 0) == 0


def test_grade_all_irrelevant_increments_retry(monkeypatch):
    _patch_llm(
        monkeypatch,
        ['{"grades": [{"index": 0, "relevant": "no"}, {"index": 1, "relevant": "no"}]}'],
    )
    state = nodes.grade({"candidates": _docs(), "question": "q", "trace": []})
    assert state["documents"] == []
    assert state["retrieval_attempts"] == 1


def test_grade_malformed_json_keeps_candidates(monkeypatch):
    _patch_llm(monkeypatch, ["bad", "still bad"])
    state = nodes.grade({"candidates": _docs(), "question": "q", "trace": []})
    assert len(state["documents"]) == 2
    assert state.get("retrieval_attempts", 0) == 0


def test_grade_accepts_string_indices_and_dedupes(monkeypatch):
    _patch_llm(
        monkeypatch,
        [
            '{"grades": [{"index": "0", "relevant": "yes"}, '
            '{"index": 0, "relevant": "yes"}, {"index": 1, "relevant": "no"}]}'
        ],
    )
    state = nodes.grade({"candidates": _docs(), "question": "q", "trace": []})
    assert [doc.metadata["chunk_id"] for doc in state["documents"]] == ["a"]


def test_grade_no_candidates_increments_retry():
    state = nodes.grade({"candidates": [], "question": "q", "trace": []})
    assert state["documents"] == []
    assert state["retrieval_attempts"] == 1