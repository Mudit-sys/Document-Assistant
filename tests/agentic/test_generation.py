"""Generation, groundedness, fallback, and direct node tests."""

from langchain_core.documents import Document
from langchain_core.language_models.fake_chat_models import FakeListChatModel

from app.pipelines.agentic import nodes


def _docs():
    return [
        Document(
            page_content="RAG combines retrieval with generation.",
            metadata={"chunk_id": "sha1:a", "source_file": "a.pdf", "page": 1},
        )
    ]


def _patch_llm(monkeypatch, responses):
    monkeypatch.setattr(
        nodes,
        "get_llm",
        lambda temperature=0: FakeListChatModel(responses=responses),
    )


def test_generate_uses_documents_and_parses_citations(monkeypatch):
    _patch_llm(monkeypatch, ["Answer [C1].|||Q1?|||Q2?|||Q3?"])
    state = nodes.generate(
        {
            "question": "What is RAG?",
            "documents": _docs(),
            "chat_history": "",
            "trace": [],
        }
    )
    assert state["generation"] == "Answer [C1]."
    assert state["suggestions"] == ["Q1?", "Q2?", "Q3?"]
    assert [c["chunk_id"] for c in state["citations"]] == ["sha1:a"]


def test_check_grounded_false_increments_attempts(monkeypatch):
    _patch_llm(
        monkeypatch,
        ['{"grounded": false, "unsupported_claims": ["made up fact"]}'],
    )
    state = nodes.check(
        {
            "question": "q",
            "documents": _docs(),
            "generation": "Answer with made up fact.",
            "trace": [],
        }
    )
    assert state["grounded"] is False
    assert state["generation_attempts"] == 1
    assert state["unsupported_claims"] == ["made up fact"]


def test_check_rejects_malformed_grounded_schema(monkeypatch):
    _patch_llm(
        monkeypatch,
        ['{"grounded": {"unexpected": true}, "unsupported_claims": [{"claim": "x"}]}'],
    )
    state = nodes.check(
        {
            "question": "q",
            "documents": _docs(),
            "generation": "Answer",
            "trace": [],
        }
    )
    assert state["grounded"] is False
    assert state["generation_attempts"] == 1
    assert state["unsupported_claims"] == []
    # Strict regeneration must not crash on non-string claims.
    _patch_llm(monkeypatch, ["Corrected answer"])
    state = nodes.generate(
        {
            "question": "q",
            "documents": _docs(),
            "generation_attempts": 1,
            "unsupported_claims": state["unsupported_claims"],
            "trace": [],
        }
    )
    assert state["generation"] == "Corrected answer"


def test_check_grounded_true_does_not_increment(monkeypatch):
    _patch_llm(monkeypatch, ['{"grounded": true, "unsupported_claims": []}'])
    state = nodes.check(
        {
            "question": "q",
            "documents": _docs(),
            "generation": "Answer",
            "trace": [],
        }
    )
    assert state["grounded"] is True
    assert state.get("generation_attempts", 0) == 0


def test_check_malformed_json_is_treated_as_ungrounded(monkeypatch):
    _patch_llm(monkeypatch, ["bad", "still bad"])
    state = nodes.check(
        {
            "question": "q",
            "documents": _docs(),
            "generation": "Answer",
            "trace": [],
        }
    )
    assert state["grounded"] is False
    assert state["generation_attempts"] == 1


def test_fallback_web_disabled_is_honest():
    state = nodes.fallback(
        {"question": "q", "allow_web_fallback": False, "trace": []}
    )
    assert state["used_web_fallback"] is False
    assert "don't know" in state["generation"].lower()
    assert state["citations"] == []


def test_fallback_web_enabled_uses_search(monkeypatch):
    monkeypatch.setattr(nodes, "_web_search", lambda query: "web data")
    _patch_llm(monkeypatch, ["Web answer|||Q1?"])
    state = nodes.fallback(
        {"question": "q", "allow_web_fallback": True, "trace": []}
    )
    assert state["used_web_fallback"] is True
    assert state["generation"] == "Web answer"
    assert state["suggestions"] == ["Q1?"]
    assert state["citations"][0]["source_file"] == "Live Internet (DuckDuckGo Engine)"
    assert state["citations"][0]["page"] == "Web Search"
    assert state["citations"][0]["excerpt"] == "web data..."


def test_direct_smalltalk(monkeypatch):
    _patch_llm(monkeypatch, ["Hello!|||Q1?"])
    state = nodes.direct({"question": "hi", "trace": []})
    assert state["generation"] == "Hello!"
    assert state["suggestions"] == ["Q1?"]