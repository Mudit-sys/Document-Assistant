"""Ingestion endpoints assign chunk metadata and keep the docstore in sync."""

from unittest.mock import MagicMock, patch

import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient
from langchain_core.documents import Document

from app import state as app_state
from app.api.ingest import (
    process_youtube,
    scrape_website,
    upload_document,
    validate_upload_size,
)
from app.config import MAX_UPLOAD_BYTES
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
    monkeypatch.setattr(
        "app.api.ingest._create_store_or_raise",
        lambda chunks: fake_create(chunks, "unused"),
    )
    monkeypatch.setattr("app.api.ingest.add_to_store", lambda *args: None)
    monkeypatch.setattr(
        "app.api.ingest.load_docstore", lambda path: [{"chunk_id": "sha1:test"}]
    )
    monkeypatch.setattr(
        "app.api.ingest.create_rag_chain", lambda store, *args, **kwargs: MagicMock()
    )


def test_upload_creates_store_with_metadata(tmp_path, monkeypatch):
    monkeypatch.setattr("app.api.ingest.DATASET_DIR", str(tmp_path))
    monkeypatch.setenv("RENDER", "1")
    monkeypatch.setattr(
        "langchain_community.document_loaders.PyMuPDFLoader", FakeLoader
    )
    created = {}
    _patch_store(monkeypatch, created)
    app_state.brain.bm25 = MagicMock()

    response = client.post(
        "/api/upload",
        files={"file": ("a.pdf", b"%PDF fake", "application/pdf")},
        data={"chat_id": "test-chat"},
    )

    assert response.status_code == 200
    chunk = created["chunks"][0]
    assert chunk.metadata["chunk_id"].startswith("sha1:")
    assert chunk.metadata["source_file"] == "a.pdf"
    assert app_state.brain.docstore == [{"chunk_id": "sha1:test"}]
    assert app_state.brain.bm25 is None


def test_upload_succeeds_when_summary_generation_fails(tmp_path, monkeypatch):
    monkeypatch.setattr("app.api.ingest.DATASET_DIR", str(tmp_path))
    monkeypatch.delenv("RENDER", raising=False)
    monkeypatch.setattr(
        "langchain_community.document_loaders.PyMuPDFLoader", FakeLoader
    )
    created = {}
    _patch_store(monkeypatch, created)
    monkeypatch.setattr(
        "app.llm.get_llm",
        MagicMock(side_effect=RuntimeError("summary rate limited")),
    )

    response = client.post(
        "/api/upload",
        files={"file": ("a.pdf", b"%PDF fake", "application/pdf")},
        data={"chat_id": "test-chat"},
    )

    assert response.status_code == 200
    assert response.json()["success"] is True
    assert "unavailable" in response.json()["summary"].lower()


def test_upload_normalizes_chat_id_whitespace(tmp_path, monkeypatch):
    monkeypatch.setattr("app.api.ingest.DATASET_DIR", str(tmp_path))
    monkeypatch.setenv("RENDER", "1")
    monkeypatch.setattr(
        "langchain_community.document_loaders.PyMuPDFLoader", FakeLoader
    )
    created = {}
    _patch_store(monkeypatch, created)

    response = client.post(
        "/api/upload",
        files={"file": ("a.pdf", b"%PDF fake", "application/pdf")},
        data={"chat_id": "  test-chat  "},
    )

    assert response.status_code == 200
    assert created["chunks"][0].metadata["chat_id"] == "test-chat"


def test_direct_ingest_calls_with_none_chat_id_rejected_before_mutation(
    tmp_path, monkeypatch
):
    """Direct ingestion calls cannot bypass chat_id validation."""
    import asyncio
    import io

    monkeypatch.setattr("app.api.ingest.DATASET_DIR", str(tmp_path / "data"))
    monkeypatch.setattr("app.api.ingest.DB_PATH", str(tmp_path / "db"))
    ensure = MagicMock(side_effect=AssertionError("ensure_loaded must not run"))
    monkeypatch.setattr("app.api.ingest.brain.ensure_loaded", ensure)
    create_store = MagicMock(side_effect=AssertionError("must not create store"))
    add_to_store = MagicMock(side_effect=AssertionError("must not add store"))
    monkeypatch.setattr("app.api.ingest.create_store", create_store)
    monkeypatch.setattr("app.api.ingest.add_to_store", add_to_store)

    class FakeUpload:
        filename = "a.pdf"
        size = None
        file = io.BytesIO(b"%PDF-1.4 fake")

    with pytest.raises(HTTPException) as upload_exc:
        asyncio.run(upload_document(FakeUpload(), chat_id=None))
    assert upload_exc.value.status_code == 422

    with pytest.raises(HTTPException) as youtube_exc:
        asyncio.run(
            process_youtube(link="https://youtu.be/abc123", chat_id=None)
        )
    assert youtube_exc.value.status_code == 422

    with pytest.raises(HTTPException) as scrape_exc:
        asyncio.run(
            scrape_website(link="https://example.com", chat_id=None)
        )
    assert scrape_exc.value.status_code == 422

    ensure.assert_not_called()
    create_store.assert_not_called()
    add_to_store.assert_not_called()
    assert not (tmp_path / "data").exists()
    assert not (tmp_path / "db").exists()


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
        "/api/upload",
        files={"file": ("a.pdf", b"%PDF fake", "application/pdf")},
        data={"chat_id": "test-chat"},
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

    response = client.post(
        "/api/scrape", data={"link": "https://example.com", "chat_id": "test-chat"}
    )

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
        "/api/youtube", data={"link": "https://youtu.be/abc123", "chat_id": "test-chat"}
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


def test_load_error_blocks_new_store_creation(tmp_path, monkeypatch):
    monkeypatch.setattr("app.api.ingest.DATASET_DIR", str(tmp_path))
    monkeypatch.setenv("RENDER", "1")
    monkeypatch.setattr(
        "langchain_community.document_loaders.PyMuPDFLoader", FakeLoader
    )
    app_state.brain.load_error = "corrupt docstore"
    create_mock = MagicMock()
    monkeypatch.setattr("app.api.ingest.create_store", create_mock)

    response = client.post(
        "/api/upload",
        files={"file": ("a.pdf", b"%PDF fake", "application/pdf")},
        data={"chat_id": "test-chat"},
    )

    assert response.status_code == 503
    create_mock.assert_not_called()


def test_scrape_does_not_overwrite_unreadable_index(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "test-key")
    app_state.brain.load_error = "corrupt docstore"
    create_mock = MagicMock()
    monkeypatch.setattr("app.api.ingest.create_store", create_mock)

    class FakeResponse:
        text = "<html><body>Hello scrape</body></html>"

    monkeypatch.setattr("requests.get", lambda *args, **kwargs: FakeResponse())
    response = client.post(
        "/api/scrape", data={"link": "https://example.com", "chat_id": "test-chat"}
    )

    assert response.status_code == 503
    create_mock.assert_not_called()


def test_wipe_reports_delete_failure(tmp_path, monkeypatch):
    monkeypatch.setattr("app.api.ingest.DB_PATH", str(tmp_path / "db"))
    monkeypatch.setattr("app.api.ingest.DATASET_DIR", str(tmp_path / "data"))
    (tmp_path / "db").mkdir()
    monkeypatch.setattr(
        "app.api.ingest.shutil.rmtree",
        MagicMock(side_effect=OSError("locked")),
    )

    response = client.post("/api/wipe")

    assert response.status_code == 500
    assert "Failed to wipe" in response.json()["detail"]


def test_upload_keeps_faiss_and_docstore_aligned(tmp_path, monkeypatch):
    from langchain_core.embeddings import FakeEmbeddings

    from app.ingestion.index import create_store, load_docstore

    monkeypatch.setattr("app.api.ingest.DB_PATH", str(tmp_path))
    monkeypatch.setattr("app.api.ingest.DATASET_DIR", str(tmp_path / "uploads"))
    monkeypatch.setenv("RENDER", "1")
    monkeypatch.setattr(
        "langchain_community.document_loaders.PyMuPDFLoader", FakeLoader
    )
    monkeypatch.setattr(
        "app.ingestion.index.get_embeddings", lambda: FakeEmbeddings(size=8)
    )
    monkeypatch.setattr("app.api.ingest.brain.index_exists", lambda: False)
    monkeypatch.setattr("app.api.ingest.create_store", create_store)
    monkeypatch.setattr("app.api.ingest.load_docstore", load_docstore)
    monkeypatch.setattr(
        "app.api.ingest.create_rag_chain", lambda store, *args, **kwargs: MagicMock()
    )

    response = client.post(
        "/api/upload",
        files={"file": ("a.pdf", b"%PDF fake", "application/pdf")},
        data={"chat_id": "test-chat"},
    )

    assert response.status_code == 200
    assert app_state.brain.vector_store.index.ntotal == 1
    assert len(app_state.brain.docstore) == 1
    assert app_state.brain.docstore[0]["chunk_id"] == (
        app_state.brain.vector_store.docstore._dict[
            app_state.brain.vector_store.index_to_docstore_id[0]
        ].metadata["chunk_id"]
    )


def test_validate_upload_size_rejects_large_files():
    with pytest.raises(HTTPException) as exc:
        validate_upload_size(MAX_UPLOAD_BYTES + 1)
    assert exc.value.status_code == 413

    validate_upload_size(MAX_UPLOAD_BYTES)
    validate_upload_size(None)


def test_upload_endpoint_rejects_declared_oversize_file(tmp_path, monkeypatch):
    monkeypatch.setattr("app.api.ingest.MAX_UPLOAD_BYTES", 10)
    monkeypatch.setattr("app.api.ingest.DATASET_DIR", str(tmp_path))

    response = client.post(
        "/api/upload",
        files={"file": ("big.pdf", b"x" * 100, "application/pdf")},
        data={"chat_id": "test-chat"},
    )

    assert response.status_code == 413
    assert list(tmp_path.iterdir()) == []


def test_upload_without_declared_size_is_rejected_and_cleaned(tmp_path, monkeypatch):
    import asyncio
    import io

    monkeypatch.setattr("app.api.ingest.MAX_UPLOAD_BYTES", 10)
    monkeypatch.setattr("app.api.ingest.DATASET_DIR", str(tmp_path))

    class FakeUpload:
        filename = "big.pdf"
        size = None
        file = io.BytesIO(b"x" * 100)

    with pytest.raises(HTTPException) as exc:
        asyncio.run(upload_document(FakeUpload(), chat_id="test-chat"))

    assert exc.value.status_code == 413
    assert list(tmp_path.iterdir()) == []


def test_upload_copy_failure_cleans_partial_file(tmp_path, monkeypatch):
    import asyncio

    monkeypatch.setattr("app.api.ingest.MAX_UPLOAD_BYTES", 10**9)
    monkeypatch.setattr("app.api.ingest.DATASET_DIR", str(tmp_path))

    class FailingFile:
        @staticmethod
        def read(*args):
            raise OSError("disk full")

    class FakeUpload:
        filename = "broken.pdf"
        size = None
        file = FailingFile()

    with pytest.raises(HTTPException) as exc:
        asyncio.run(upload_document(FakeUpload(), chat_id="test-chat"))

    assert exc.value.status_code == 500
    assert list(tmp_path.iterdir()) == []


def test_scrape_rejects_non_http_urls(monkeypatch):
    """Test that scrape endpoint rejects invalid URLs before any network call."""
    monkeypatch.setenv("GROQ_API_KEY", "test-key")

    # Test file:// URL
    response = client.post(
        "/api/scrape", data={"link": "file:///etc/passwd", "chat_id": "test-chat"}
    )
    assert response.status_code == 422
    assert "Invalid URL scheme" in response.json()["detail"]

    # Test ftp:// URL
    response = client.post(
        "/api/scrape", data={"link": "ftp://example.com/file.txt", "chat_id": "test-chat"}
    )
    assert response.status_code == 422
    assert "Invalid URL scheme" in response.json()["detail"]

    # Test javascript: URL
    response = client.post(
        "/api/scrape", data={"link": "javascript:alert('x')", "chat_id": "test-chat"}
    )
    assert response.status_code == 422
    assert "Invalid URL scheme" in response.json()["detail"]

    # Test URL without scheme
    response = client.post(
        "/api/scrape", data={"link": "example.com", "chat_id": "test-chat"}
    )
    assert response.status_code == 422
    assert "Invalid URL scheme" in response.json()["detail"]

    # Test URL without hostname
    response = client.post(
        "/api/scrape", data={"link": "http://", "chat_id": "test-chat"}
    )
    assert response.status_code == 422
    assert "missing hostname" in response.json()["detail"]


def test_scrape_accepts_valid_http_urls(monkeypatch):
    """Test that valid http/https URLs are accepted."""
    monkeypatch.setenv("GROQ_API_KEY", "test-key")

    class FakeResponse:
        text = "<html><body>Hello scrape</body></html>"

    monkeypatch.setattr("requests.get", lambda *args, **kwargs: FakeResponse())
    created = {"chunks": []}
    _patch_store(monkeypatch, created)

    # Test http:// URL
    response = client.post(
        "/api/scrape", data={"link": "http://example.com", "chat_id": "test-chat"}
    )
    assert response.status_code == 200

    # Test https:// URL
    response = client.post(
        "/api/scrape", data={"link": "https://example.com", "chat_id": "test-chat"}
    )
    assert response.status_code == 200


def test_scrape_demo_mode_triggers_before_url_validation(monkeypatch):
    """Test that DEMO_MODE=true triggers 403 before URL validation."""
    monkeypatch.setenv("GROQ_API_KEY", "test-key")
    # Patch DEMO_MODE to true
    monkeypatch.setattr("app.demo.config.DEMO_MODE", True)

    # Should get 403 even with valid URL
    response = client.post(
        "/api/scrape", data={"link": "https://example.com", "chat_id": "test-chat"}
    )
    assert response.status_code == 403
    assert "disabled in demo mode" in response.json()["detail"]


@pytest.mark.parametrize(
    "url",
    [
        "http://:80",
        "http://user@:80",
        "http://example.com:99999",
        "http://example.com:notaport",
        "http://example.com:-1",
        "http://exa mple.com",
        "http://[::1",
    ],
)
def test_scrape_rejects_malformed_urls(monkeypatch, url):
    """Malformed hostnames, ports, and URLs return 422 before any network call."""
    monkeypatch.setenv("GROQ_API_KEY", "test-key")
    monkeypatch.setattr(
        "requests.get",
        lambda *args, **kwargs: (_ for _ in ()).throw(
            AssertionError("network must not be called")
        ),
    )

    response = client.post(
        "/api/scrape", data={"link": url, "chat_id": "test-chat"}
    )

    assert response.status_code == 422
    assert response.json()["detail"]