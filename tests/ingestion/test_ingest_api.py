"""Ingestion endpoints assign chunk metadata and keep the docstore in sync."""

from unittest.mock import MagicMock, patch

import pytest
from fastapi.testclient import TestClient
from langchain_core.documents import Document

from app import state as app_state
from app.ingestion.metadata import ensure_chunks_metadata
from app.main import app

client = TestClient(app)


@pytest.fixture(autouse=True)
def reset_brain():
    with patch("app.api.ingest.brain.ensure_loaded"):
        app_state.brain.reset()
        yield
        app_state.brain.reset()


class FakeLoader:
    def __init__(self, path):
        self.path = path

    def load(self):
        return [Document(page_content="hello world", metadata={"page": 0})]


def _patch_store(monkeypatch, created):
    def fake_create(chunks, db_path):
        ensure_chunks_metadata(chunks)
        created["chunks"] = chunks
        return MagicMock()

    monkeypatch.setattr("app.api.ingest.create_store", fake_create)
    monkeypatch.setattr("app.api.ingest.add_to_store", lambda *args: None)
    monkeypatch.setattr(
        "app.api.ingest.load_docstore", lambda path: [{"chunk_id": "sha1:test"}]
    )
    monkeypatch.setattr("app.api.ingest.create_rag_chain", lambda store: MagicMock())


def test_upload_creates_store_with_metadata(tmp_path, monkeypatch):
    monkeypatch.setattr("app.api.ingest.DATASET_DIR", str(tmp_path))
    monkeypatch.setenv("RENDER", "1")
    monkeypatch.setattr(
        "langchain_community.document_loaders.PyMuPDFLoader", FakeLoader
    )
    created = {}
    _patch_store(monkeypatch, created)

    response = client.post(
        "/api/upload", files={"file": ("a.pdf", b"%PDF fake", "application/pdf")}
    )

    assert response.status_code == 200
    chunk = created["chunks"][0]
    assert chunk.metadata["chunk_id"].startswith("sha1:")
    assert chunk.metadata["source_file"] == "a.pdf"
    assert app_state.brain.docstore == [{"chunk_id": "sha1:test"}]


def test_upload_appends_to_existing_store(tmp_path, monkeypatch):
    monkeypatch.setattr("app.api.ingest.DATASET_DIR", str(tmp_path))
    monkeypatch.setenv("RENDER", "1")
    monkeypatch.setattr(
        "langchain_community.document_loaders.PyMuPDFLoader", FakeLoader
    )
    app_state.brain.vector_store = MagicMock()
    created = {}
    _patch_store(monkeypatch, created)
    add_calls = []
    monkeypatch.setattr(
        "app.api.ingest.add_to_store",
        lambda store, chunks, path: add_calls.append(chunks),
    )

    response = client.post(
        "/api/upload", files={"file": ("a.pdf", b"%PDF fake", "application/pdf")}
    )

    assert response.status_code == 200
    assert add_calls[0][0].metadata["chunk_id"].startswith("sha1:")


def test_scrape_creates_store_with_metadata(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "test-key")

    class FakeResponse:
        text = "<html><body>Hello scrape</body></html>"

    monkeypatch.setattr("requests.get", lambda *args, **kwargs: FakeResponse())
    created = {}
    _patch_store(monkeypatch, created)

    response = client.post("/api/scrape", data={"link": "https://example.com"})

    assert response.status_code == 200
    assert created["chunks"][0].metadata["chunk_id"].startswith("sha1:")


def test_youtube_creates_store_with_metadata(monkeypatch):
    import sys

    fake_module = MagicMock()
    fake_module.YouTubeTranscriptApi.get_transcript.return_value = [
        {"text": "hello youtube"}
    ]
    monkeypatch.setitem(sys.modules, "youtube_transcript_api", fake_module)
    created = {}
    _patch_store(monkeypatch, created)

    response = client.post(
        "/api/youtube", data={"link": "https://youtu.be/abc123"}
    )

    assert response.status_code == 200
    assert created["chunks"][0].metadata["chunk_id"].startswith("sha1:")


def test_wipe_clears_brain_state(tmp_path, monkeypatch):
    monkeypatch.setattr("app.api.ingest.DB_PATH", str(tmp_path / "db"))
    monkeypatch.setattr("app.api.ingest.DATASET_DIR", str(tmp_path / "data"))
    app_state.brain.vector_store = MagicMock()
    app_state.brain.rag_chain = MagicMock()
    app_state.brain.docstore = [{"chunk_id": "sha1:old"}]

    response = client.post("/api/wipe")

    assert response.status_code == 200
    assert app_state.brain.vector_store is None
    assert app_state.brain.rag_chain is None
    assert app_state.brain.docstore == []