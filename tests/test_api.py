import pytest
import sqlite3
from fastapi.testclient import TestClient
from unittest.mock import patch, MagicMock
import sys
import os

# Add the parent directory to sys.path so we can import server
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from app.main import app
from app import state as app_state
from app.api import ask as ask_api
from app.api import auth as auth_api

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

        yield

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
        "search_mode": "pdf"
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
    )
    assert response.status_code == 400
    assert response.json()["detail"] == "Invalid file name."


def test_uninitialized_brain_reports_missing_groq_key(monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    app_state.brain.vector_store = None
    app_state.brain.rag_chain = None

    chat_response = client.post(
        "/api/chat",
        json={"query": "Summarize this page", "search_mode": "pdf"},
    )
    scrape_response = client.post(
        "/api/scrape",
        data={"link": "https://example.com"},
    )

    assert chat_response.status_code == 503
    assert "GROQ_API_KEY" in chat_response.json()["detail"]
    assert scrape_response.status_code == 503
    assert "GROQ_API_KEY" in scrape_response.json()["detail"]

def test_signup_stores_password_hash_and_sets_http_only_cookie(tmp_path, monkeypatch):
    monkeypatch.setattr(auth_api, "AUTH_DB_PATH", str(tmp_path / "accounts.sqlite3"))
    client.cookies.clear()

    response = client.post(
        "/api/auth/signup",
        json={
            "username": "Researcher_1",
            "password": "a-long-safe-password",
            "confirm_password": "a-long-safe-password",
        },
    )

    assert response.status_code == 201
    assert response.json() == {"user": {"username": "researcher_1"}}
    assert response.cookies[auth_api.AUTH_SESSION_COOKIE]
    assert "httponly" in response.headers["set-cookie"].lower()

    with sqlite3.connect(auth_api.AUTH_DB_PATH) as connection:
        username, password_hash = connection.execute(
            "SELECT username, password_hash FROM users"
        ).fetchone()
    assert username == "researcher_1"
    assert password_hash.startswith("scrypt$")
    assert password_hash != "a-long-safe-password"

def test_login_and_logout_use_server_side_session(tmp_path, monkeypatch):
    monkeypatch.setattr(auth_api, "AUTH_DB_PATH", str(tmp_path / "accounts.sqlite3"))
    client.cookies.clear()
    credentials = {"username": "reader", "password": "a-long-safe-password"}
    signup_credentials = {
        **credentials,
        "confirm_password": credentials["password"],
    }
    assert client.post("/api/auth/signup", json=signup_credentials).status_code == 201
    client.cookies.clear()

    login_response = client.post("/api/auth/login", json=credentials)
    assert login_response.status_code == 200
    assert client.get("/api/auth/me").json() == {"user": {"username": "reader"}}

    assert client.post("/api/auth/logout").status_code == 200
    assert client.get("/api/auth/me").json() == {"user": None}

def test_signup_rejects_invalid_password_and_duplicate_username(tmp_path, monkeypatch):
    monkeypatch.setattr(auth_api, "AUTH_DB_PATH", str(tmp_path / "accounts.sqlite3"))
    client.cookies.clear()
    invalid_password = client.post(
        "/api/auth/signup", json={"username": "reader", "password": "too-short"}
    )
    assert invalid_password.status_code == 422

    credentials = {
        "username": "reader",
        "password": "a-long-safe-password",
        "confirm_password": "a-long-safe-password",
    }
    assert client.post("/api/auth/signup", json=credentials).status_code == 201
    duplicate = client.post("/api/auth/signup", json=credentials)
    assert duplicate.status_code == 409
    assert duplicate.json()["detail"] == "This account already exists. Please log in instead."

def test_signup_rejects_password_confirmation_mismatch(tmp_path, monkeypatch):
    monkeypatch.setattr(auth_api, "AUTH_DB_PATH", str(tmp_path / "accounts.sqlite3"))
    response = client.post(
        "/api/auth/signup",
        json={
            "username": "reader",
            "password": "a-long-safe-password",
            "confirm_password": "a-different-safe-password",
        },
    )
    assert response.status_code == 422
    assert response.json()["detail"] == "Passwords do not match."

def test_login_rejects_wrong_password(tmp_path, monkeypatch):
    monkeypatch.setattr(auth_api, "AUTH_DB_PATH", str(tmp_path / "accounts.sqlite3"))
    client.cookies.clear()
    client.post(
        "/api/auth/signup",
        json={
            "username": "reader",
            "password": "a-long-safe-password",
            "confirm_password": "a-long-safe-password",
        },
    )
    client.cookies.clear()

    response = client.post(
        "/api/auth/login",
        json={"username": "reader", "password": "a-different-password"},
    )
    assert response.status_code == 401
    assert response.json()["detail"] == "Invalid username or password."

def test_auth_rejects_unapproved_origin(tmp_path, monkeypatch):
    monkeypatch.setattr(auth_api, "AUTH_DB_PATH", str(tmp_path / "accounts.sqlite3"))
    response = client.post(
        "/api/auth/signup",
        json={
            "username": "reader",
            "password": "a-long-safe-password",
            "confirm_password": "a-long-safe-password",
        },
        headers={"Origin": "https://malicious.example"},
    )
    assert response.status_code == 403

def test_chat_sessions_are_private_to_their_owner(tmp_path, monkeypatch):
    monkeypatch.setattr(auth_api, "AUTH_DB_PATH", str(tmp_path / "accounts.sqlite3"))
    first_user = TestClient(app)
    second_user = TestClient(app)
    first_credentials = {"username": "owner_one", "password": "a-long-safe-password"}
    second_credentials = {"username": "owner_two", "password": "another-safe-password"}

    with first_user, second_user:
        first_signup = first_user.post(
            "/api/auth/signup",
            json={**first_credentials, "confirm_password": first_credentials["password"]},
        )
        second_signup = second_user.post(
            "/api/auth/signup",
            json={**second_credentials, "confirm_password": second_credentials["password"]},
        )
        assert first_signup.status_code == second_signup.status_code == 201

        first_chat = first_user.post(
            "/api/chats",
            json={"name": "Owner one chat", "messages": [{"role": "user", "text": "private"}]},
        )
        second_chat = second_user.post(
            "/api/chats",
            json={"name": "Owner two chat", "messages": [{"role": "user", "text": "secret"}]},
        )
        assert first_chat.status_code == second_chat.status_code == 201
        assert first_chat.json()["id"] != second_chat.json()["id"]

        first_sessions = first_user.get("/api/chats").json()["sessions"]
        second_sessions = second_user.get("/api/chats").json()["sessions"]
        assert [session["id"] for session in first_sessions] == [first_chat.json()["id"]]
        assert [session["id"] for session in second_sessions] == [second_chat.json()["id"]]

        owner_update = first_user.put(
            f"/api/chats/{first_chat.json()['id']}",
            json={"name": "Updated chat", "messages": [{"role": "assistant", "text": "saved"}]},
        )
        assert owner_update.status_code == 200
        assert first_user.get("/api/chats").json()["sessions"][0]["messages"][0]["text"] == "saved"

        foreign_session_id = first_chat.json()["id"]
        assert second_user.put(
            f"/api/chats/{foreign_session_id}",
            json={"name": "stolen", "messages": []},
        ).status_code == 404
        assert second_user.delete(f"/api/chats/{foreign_session_id}").status_code == 404

def test_chat_sessions_require_login(tmp_path, monkeypatch):
    monkeypatch.setattr(auth_api, "AUTH_DB_PATH", str(tmp_path / "accounts.sqlite3"))
    assert client.get("/api/chats").status_code == 401


def test_unknown_mode_is_rejected_by_validation():
    response = client.post("/api/chat", json={"query": "hello", "mode": "typo"})
    assert response.status_code == 422


def test_overlong_query_is_rejected_by_validation():
    response = client.post("/api/chat", json={"query": "x" * 4001})
    assert response.status_code == 422


def test_overlong_chat_history_is_rejected_by_validation():
    response = client.post(
        "/api/chat", json={"query": "hello", "chat_history": "x" * 50001}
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
            "/api/chat", json={"query": "hello", "mode": "agentic"}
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
        "/api/chat", json={"query": "What is RAG?", "mode": "naive"}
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
            "/api/chat", json={"query": "hello", "mode": "agentic"}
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
            "/api/chat", json={"query": "hello", "mode": "advanced"}
        )
    finally:
        ask_api.PIPELINES["advanced"] = ask_api.advanced.run

    assert response.status_code == 200
    data = response.json()
    assert data["answer"] == "Advanced answer"
    assert data["mode"] == "advanced"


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

    data = client.post("/api/chat", json={"query": "question"}).json()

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

    data = client.post("/api/chat", json={"query": "question"}).json()

    assert data["sources"] == []
    assert data["citations"] == []
