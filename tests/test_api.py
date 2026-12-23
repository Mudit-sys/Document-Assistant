import pytest
from fastapi.testclient import TestClient
from unittest.mock import patch, MagicMock
import sys
import os

# Add the parent directory to sys.path so we can import server
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from app.main import app
from app import state as app_state
from app.api import ask as ask_api

client = TestClient(app)


@pytest.fixture(autouse=True)
def mock_brain():
    """Mock the AI brain components to avoid loading heavy models during tests."""
    with patch("app.api.ask.brain.ensure_loaded"):
        # Create a mock vector store
        mock_vs = MagicMock()
        mock_vs.index.ntotal = 42
        app_state.brain.vector_store = mock_vs

        # Create a mock rag chain
        mock_rc = MagicMock()
        mock_rc.invoke.return_value = {
            "answer": "This is a mocked answer for testing.|||Follow up 1?|||Follow up 2?|||Follow up 3?",
            "context": [MagicMock(page_content="Mocked context", metadata={"chunk_id": "sha1:mock", "source_file": "mock.pdf", "page": 1})]
        }
        app_state.brain.rag_chain = mock_rc
        chain_patcher = patch(
            "app.pipelines.naive.create_rag_chain", return_value=mock_rc
        )
        chain_patcher.start()

        yield

        chain_patcher.stop()

        # Reset state after test
        app_state.brain.reset()

def test_health_check():
    """Test the metrics endpoint to ensure the API is up."""
    response = client.get("/api/metrics")
    assert response.status_code == 200
    data = response.json()
    assert "uptime" in data
    assert "vectors" in data
    assert data["vectors"] == 42
    assert "pdfs" in data

def test_query_valid_input():
    """Test the chat endpoint with a standard query."""
    payload = {
        "query": "What is the capital of France?",
        "chat_history": "",
        "language": "English",
        "search_mode": "pdf",
        "chat_id": "test-chat"
    }
    response = client.post("/api/chat", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert "answer" in data
    assert "sources" in data
    assert "suggestions" in data
    assert "This is a mocked answer" in data["answer"]
    assert data["citations"][0]["chunk_id"] == "sha1:mock"
    assert data["sources"][0]["source_file"] == "mock.pdf"

def test_title_generation():
    """Test the title generation endpoint with a mocked LLM response."""
    from langchain_core.language_models.fake_chat_models import FakeListChatModel

    with patch(
        "app.llm.get_llm",
        return_value=FakeListChatModel(responses=["Mocked Title"]),
    ):
        response = client.post(
            "/api/title", json={"query": "A long user message about AI"}
        )

    assert response.status_code == 200
    data = response.json()
    assert "title" in data
    assert data["title"] == "Mocked Title"

def test_chat_missing_query():
    """Test the chat endpoint with invalid input (missing query)."""
    payload = {
        "chat_history": ""
    }
    response = client.post("/api/chat", json=payload)
    # Pydantic validation error (422 Unprocessable Entity)
    assert response.status_code == 422

def test_upload_rejects_path_traversal_filename():
    """Upload must never write outside the dataset directory."""
    response = client.post(
        "/api/upload",
        files={"file": ("../../evil.pdf", b"%PDF-1.4 fake", "application/pdf")},
        data={"chat_id": "test-chat"},
    )
    assert response.status_code == 400
    assert response.json()["detail"] == "Invalid file name."


def test_uninitialized_brain_reports_missing_groq_key(monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    app_state.brain.vector_store = None
    app_state.brain.rag_chain = None

    chat_response = client.post(
        "/api/chat",
        json={"query": "Summarize this page", "search_mode": "pdf", "chat_id": "test-chat"},
    )
    scrape_response = client.post(
        "/api/scrape",
        data={"link": "https://example.com", "chat_id": "test-chat"},
    )

    assert chat_response.status_code == 503
    assert "GROQ_API_KEY" in chat_response.json()["detail"]
    assert scrape_response.status_code == 503
    assert "GROQ_API_KEY" in scrape_response.json()["detail"]


def test_unknown_mode_is_rejected_by_validation():
    response = client.post("/api/chat", json={"query": "hello", "mode": "typo", "chat_id": "test-chat"})
    assert response.status_code == 422


def test_overlong_query_is_rejected_by_validation():
    response = client.post("/api/chat", json={"query": "x" * 4001, "chat_id": "test-chat"})
    assert response.status_code == 422


def test_overlong_chat_history_is_rejected_by_validation():
    response = client.post(
        "/api/chat", json={"query": "hello", "chat_history": "x" * 50001, "chat_id": "test-chat"}
    )
    assert response.status_code == 422


def test_agentic_web_fallback_telemetry(monkeypatch):
    captured = {}
    monkeypatch.setattr(
        "app.api.ask.telemetry.record",
        lambda **kwargs: captured.update(kwargs),
    )
    fake_result = {
        "answer": "Web answer",
        "suggestions": [],
        "citations": [],
        "trace": [],
        "latency_ms": 1,
        "usage": {"llm_calls": 2, "retries": 1, "fallback_used": True},
    }
    ask_api.PIPELINES["agentic"] = lambda request: fake_result
    try:
        response = client.post(
            "/api/chat", json={"query": "hello", "mode": "agentic", "chat_id": "test-chat"}
        )
    finally:
        ask_api.PIPELINES["agentic"] = ask_api.agentic_pipeline.run

    assert response.status_code == 200
    assert captured["mode"] == "agentic"
    assert captured["fallback_used"] is True
    assert captured["llm_calls"] == 2


def test_telemetry_failure_does_not_break_chat(monkeypatch):
    monkeypatch.setattr(
        "app.telemetry.logger.info",
        lambda *args, **kwargs: (_ for _ in ()).throw(RuntimeError("log down")),
    )
    response = client.post(
        "/api/chat", json={"query": "What is RAG?", "mode": "naive", "chat_id": "test-chat"}
    )
    assert response.status_code == 200


def test_agentic_mode_dispatches_to_agentic_pipeline():
    fake_result = {
        "answer": "Agentic answer",
        "suggestions": ["follow up"],
        "citations": [],
        "trace": [{"step": "direct", "decision": "smalltalk"}],
        "latency_ms": 1,
        "usage": {"llm_calls": 1, "retries": 0},
    }
    ask_api.PIPELINES["agentic"] = lambda request: fake_result
    try:
        response = client.post(
            "/api/chat", json={"query": "hello", "mode": "agentic", "chat_id": "test-chat"}
        )
    finally:
        ask_api.PIPELINES["agentic"] = ask_api.agentic_pipeline.run

    assert response.status_code == 200
    data = response.json()
    assert data["answer"] == "Agentic answer"
    assert data["mode"] == "agentic"


def test_agentic_idk_does_not_trigger_legacy_web_fallback(monkeypatch):
    fake_result = {
        "answer": "I don't know based on the provided documents.",
        "suggestions": [],
        "citations": [],
        "trace": [],
        "latency_ms": 1,
        "usage": {"llm_calls": 0, "retries": 0},
    }
    ask_api.PIPELINES["agentic"] = lambda request: fake_result

    def fail_if_called(*args, **kwargs):
        raise AssertionError("legacy web fallback must not run for agentic mode")

    monkeypatch.setattr("app.api.ask._web_fallback", fail_if_called)
    try:
        response = client.post(
            "/api/chat",
            json={
                "query": "question",
                "mode": "agentic",
                "allow_web_fallback": True,
                "chat_id": "test-chat"
            },
        )
    finally:
        ask_api.PIPELINES["agentic"] = ask_api.agentic_pipeline.run

    assert response.status_code == 200
    assert response.json()["answer"] == fake_result["answer"]


def test_advanced_mode_dispatches_to_advanced_pipeline():
    fake_result = {
        "answer": "Advanced answer",
        "suggestions": ["follow up"],
        "citations": [],
        "trace": [{"step": "generate", "decision": "answered"}],
        "latency_ms": 1,
        "usage": {"llm_calls": 1, "retries": 0},
    }
    ask_api.PIPELINES["advanced"] = lambda request: fake_result
    try:
        response = client.post(
            "/api/chat", json={"query": "hello", "mode": "advanced", "chat_id": "test-chat"}
        )
    finally:
        ask_api.PIPELINES["advanced"] = ask_api.advanced.run

    assert response.status_code == 200
    data = response.json()
    assert data["answer"] == "Advanced answer"
    assert data["mode"] == "advanced"


def test_public_chat_never_exposes_or_forwards_capture_context():
    forwarded = {}

    def fake_pipeline(request):
        forwarded.update(request)
        return {
            "answer": "Advanced answer",
            "suggestions": [],
            "citations": [],
            "trace": [],
            "latency_ms": 1,
            "usage": {"llm_calls": 1, "retries": 0},
            "captured_context": [
                {"page_content": "SECRET FULL CONTEXT", "source_file": "x.pdf", "page": 1}
            ],
        }

    ask_api.PIPELINES["advanced"] = fake_pipeline
    try:
        response = client.post(
            "/api/chat",
            json={
                "query": "hello",
                "mode": "advanced",
                "chat_id": "test-chat",
                "capture_context": True,
            },
        )
    finally:
        ask_api.PIPELINES["advanced"] = ask_api.advanced.run

    assert response.status_code == 200
    assert "capture_context" not in forwarded
    assert "captured_context" not in response.json()
    assert "SECRET FULL CONTEXT" not in response.text


def test_web_fallback_clears_document_citations(monkeypatch):
    app_state.brain.rag_chain.invoke.return_value = {
        "answer": "I don't know based on the provided documents.|||Follow up?",
        "context": [
            MagicMock(
                page_content="document excerpt",
                metadata={"source_file": "doc.pdf", "page": 1},
            )
        ],
    }
    web_sources = [
        {"page_content": "web", "source_file": "Web", "page": "Web Search"}
    ]
    monkeypatch.setattr(
        "app.api.ask._web_fallback",
        lambda request, answer, suggestions: (
            "web answer",
            web_sources,
            ["web follow-up"],
            True,
        ),
    )

    data = client.post("/api/chat", json={"query": "question", "chat_id": "test-chat"}).json()

    assert data["sources"] == web_sources
    assert data["citations"] == []
    assert data["answer"] == "web answer"
    assert data["suggestions"] == ["web follow-up"]
    assert data["usage"]["llm_calls"] == 2


def test_failed_web_fallback_returns_no_citations(monkeypatch):
    app_state.brain.rag_chain.invoke.return_value = {
        "answer": "I don't know based on the provided documents.",
        "context": [
            MagicMock(
                page_content="document excerpt",
                metadata={"source_file": "doc.pdf", "page": 1},
            )
        ],
    }
    monkeypatch.setattr(
        "app.api.ask._web_fallback",
        lambda request, answer, suggestions: (answer, [], suggestions, False),
    )

    data = client.post("/api/chat", json={"query": "question", "chat_id": "test-chat"}).json()

    assert data["sources"] == []
    assert data["citations"] == []
