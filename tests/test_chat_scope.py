"""Tests for chat scoping (Phase 5.5 T4a)."""

import os
import tempfile
import json
from typing import Callable
from unittest.mock import patch, MagicMock

import pytest
from langchain_core.documents import Document
from langchain_community.vectorstores import FAISS
from fastapi.testclient import TestClient

from app.main import app
from app import state as app_state
from app.retrieval.scope import (
    LEGACY_CHAT_ID,
    is_chunk_visible,
    normalize_chat_id,
    normalize_optional_chat_id,
)
from app.ingestion.metadata import chunk_id_for
from app.retrieval.dense import dense_search
from app.retrieval.sparse import bm25_search, build_bm25
from app.ingestion.index import (
    _migrate_legacy_chat_ids,
    create_store,
    load_docstore,
    load_store,
)
from app.api.ask import ChatRequest

client = TestClient(app)


def test_is_chunk_visible():
    """Test visibility rules."""
    # Missing chat_id key → False (unknown legacy)
    assert not is_chunk_visible({"source_file": "test.pdf"}, chat_id="chat1")
    assert not is_chunk_visible({"source_file": "test.pdf"}, chat_id=None)

    # chat_id None → True (global chunk)
    assert is_chunk_visible({"chat_id": None, "source_file": "test.pdf"}, chat_id="chat1")
    assert is_chunk_visible({"chat_id": None, "source_file": "test.pdf"}, chat_id=None)

    # chat_id empty string → True (global chunk)
    assert is_chunk_visible({"chat_id": "", "source_file": "test.pdf"}, chat_id="chat1")
    assert is_chunk_visible({"chat_id": "", "source_file": "test.pdf"}, chat_id=None)

    # Matching chat_id → True
    assert is_chunk_visible({"chat_id": "chat1", "source_file": "test.pdf"}, chat_id="chat1")

    # Non-matching chat_id → False
    assert not is_chunk_visible({"chat_id": "chat1", "source_file": "test.pdf"}, chat_id="chat2")
    assert not is_chunk_visible({"chat_id": "chat1", "source_file": "test.pdf"}, chat_id=None)

    # LEGACY_CHAT_ID → False for any current chat, even the sentinel itself
    assert not is_chunk_visible({"chat_id": LEGACY_CHAT_ID, "source_file": "test.pdf"}, chat_id="chat1")
    assert not is_chunk_visible({"chat_id": LEGACY_CHAT_ID, "source_file": "test.pdf"}, chat_id=None)
    assert not is_chunk_visible({"chat_id": LEGACY_CHAT_ID, "source_file": "test.pdf"}, chat_id=LEGACY_CHAT_ID)


def test_normalize_chat_id():
    """Canonical chat IDs strip surrounding whitespace and reject invalid IDs."""
    assert normalize_chat_id("chat1") == "chat1"
    assert normalize_chat_id("  chat1  ") == "chat1"

    for bad in (
        None,
        123,
        "",
        "   ",
        LEGACY_CHAT_ID,
        f" {LEGACY_CHAT_ID} ",
        "bad chat",
        "bad\nchat",
        "x" * 101,
    ):
        with pytest.raises(ValueError):
            normalize_chat_id(bad)


def test_normalize_optional_chat_id():
    """Test normalize_optional_chat_id behavior."""
    from app.retrieval.scope import normalize_optional_chat_id

    # None stays None
    assert normalize_optional_chat_id(None) is None

    # Empty string -> ValueError (string must be non-blank)
    with pytest.raises(ValueError, match="must be non-blank"):
        normalize_optional_chat_id("")

    # Whitespace-only -> ValueError (string must be non-blank)
    with pytest.raises(ValueError, match="must be non-blank"):
        normalize_optional_chat_id("   ")

    # Valid string -> normalized
    assert normalize_optional_chat_id(" chatA ") == "chatA"
    assert normalize_optional_chat_id("chatB") == "chatB"

    # Reserved __legacy__ -> ValueError
    with pytest.raises(ValueError, match="reserved"):
        normalize_optional_chat_id("__legacy__")

    # Whitespace inside -> ValueError
    with pytest.raises(ValueError, match="must not contain whitespace"):
        normalize_optional_chat_id("chat A")

    # Invalid type -> ValueError
    with pytest.raises(ValueError, match="must be a non-blank string"):
        normalize_optional_chat_id(123)


def test_chunk_id_for_with_chat_id():
    """Test that chunk IDs include chat_id when non-empty."""
    # Same content without chat_id → same ID
    id1 = chunk_id_for("file.pdf", 1, "Hello world")
    id2 = chunk_id_for("file.pdf", 1, "Hello world")
    assert id1 == id2

    # With empty chat_id → same as without
    id3 = chunk_id_for("file.pdf", 1, "Hello world", chat_id="")
    assert id1 == id3

    # With None chat_id → same as without
    id4 = chunk_id_for("file.pdf", 1, "Hello world", chat_id=None)
    assert id1 == id4

    # With non-empty chat_id → different ID
    id5 = chunk_id_for("file.pdf", 1, "Hello world", chat_id="chat1")
    assert id1 != id5

    # Different chat_id → different IDs
    id6 = chunk_id_for("file.pdf", 1, "Hello world", chat_id="chat2")
    assert id5 != id6
    assert id1 != id6


def test_dense_search_scoping(tmp_path):
    """Test dense retrieval respects chat scope."""
    # Create mock vector store with foreign and matching chunks
    from app.llm import get_embeddings

    embeddings = get_embeddings()

    # Create documents with different chat scopes
    docs = [
        Document(
            page_content="Global document",
            metadata={"chat_id": None, "source_file": "global.pdf", "page": 1}
        ),
        Document(
            page_content="Chat1 document",
            metadata={"chat_id": "chat1", "source_file": "chat1.pdf", "page": 1}
        ),
        Document(
            page_content="Chat2 document",
            metadata={"chat_id": "chat2", "source_file": "chat2.pdf", "page": 1}
        ),
    ]

    # Create FAISS index
    vector_store = FAISS.from_documents(docs, embeddings)

    # Mock similarity_search_with_score to return in controlled order
    with patch.object(vector_store, 'similarity_search_with_score') as mock_search:
        # Return all 3 docs with scores
        mock_search.return_value = [
            (docs[2], 0.9),  # chat2 - should be filtered for chat1
            (docs[1], 0.8),  # chat1 - should be kept for chat1
            (docs[0], 0.7),  # global - should be kept for chat1
        ]

        # Test chat1 filtering
        results = dense_search(vector_store, "query", k=2, chat_id="chat1")
        assert len(results) == 2  # Should get chat1 + global (chat2 filtered out)

        # Verify contents
        contents = [r["document"].page_content for r in results]
        assert "Chat1 document" in contents
        assert "Global document" in contents
        assert "Chat2 document" not in contents

        # Test chat2 filtering
        mock_search.return_value = [
            (docs[1], 0.9),  # chat1 - should be filtered for chat2
            (docs[2], 0.8),  # chat2 - should be kept for chat2
            (docs[0], 0.7),  # global - should be kept for chat2
        ]

        results = dense_search(vector_store, "query", k=2, chat_id="chat2")
        contents = [r["document"].page_content for r in results]
        assert "Chat2 document" in contents
        assert "Global document" in contents
        assert "Chat1 document" not in contents

        # Test global (chat_id=None) - should only see global chunks
        mock_search.return_value = [
            (docs[1], 0.9),  # chat1 - should be filtered for None
            (docs[2], 0.8),  # chat2 - should be filtered for None
            (docs[0], 0.7),  # global - should be kept for None
        ]

        results = dense_search(vector_store, "query", k=2, chat_id=None)
        contents = [r["document"].page_content for r in results]
        assert contents == ["Global document"]


def test_bm25_search_scoping():
    """Test BM25 retrieval respects chat scope."""
    records = [
        {
            "page_content": "global document test query",
            "metadata": {"chat_id": None, "source_file": "global.pdf", "page": 1}
        },
        {
            "page_content": "chat1 document test query",
            "metadata": {"chat_id": "chat1", "source_file": "chat1.pdf", "page": 1}
        },
        {
            "page_content": "chat2 document test query",
            "metadata": {"chat_id": "chat2", "source_file": "chat2.pdf", "page": 1}
        },
        {
            "page_content": "legacy document test query",
            "metadata": {"source_file": "legacy.pdf", "page": 1}  # no chat_id key
        },
    ]

    index = build_bm25(records)

    # Mock get_scores to return scores in order [0.9, 0.8, 0.7, 0.6]
    with patch.object(index, 'get_scores') as mock_scores:
        mock_scores.return_value = [0.9, 0.8, 0.7, 0.6]

        # Test chat1 - should get chat1 + global
        results = bm25_search(index, records, "test query", k=2, chat_id="chat1")
        assert len(results) == 2
        contents = [r["document"].page_content for r in results]
        assert "chat1 document test query" in contents
        assert "global document test query" in contents

        # Test chat2 - should get chat2 + global
        results = bm25_search(index, records, "test query", k=2, chat_id="chat2")
        contents = [r["document"].page_content for r in results]
        assert "chat2 document test query" in contents
        assert "global document test query" in contents

        # Test global (chat_id=None) - should get only global
        results = bm25_search(index, records, "test query", k=2, chat_id=None)
        contents = [r["document"].page_content for r in results]
        assert contents == ["global document test query"]

        # Test missing chat_id key (legacy) - not visible to any chat
        results = bm25_search(index, records, "test query", k=2, chat_id="chat1")
        assert "legacy document test query" not in [r["document"].page_content for r in results]


def test_legacy_migration(tmp_path):
    """Test migration of legacy records persists to chunks.jsonl with backup."""
    corpus_dir = tmp_path / "research-papers"
    corpus_dir.mkdir()
    (corpus_dir / "paper1.pdf").write_bytes(b"fake pdf")

    records = [
        {
            "chunk_id": "id1",
            "page_content": "Content 1",
            "metadata": {
                "source_file": "paper1.pdf",
                "source": str(corpus_dir / "paper1.pdf"),
                "file_path": str(corpus_dir / "paper1.pdf"),
                "page": 1,
            },  # No chat_id, genuine corpus path
        },
        {
            "chunk_id": "id2",
            "page_content": "Content 2",
            "metadata": {"source_file": "unknown.pdf", "page": 1},  # No chat_id, no corpus path
        },
        {
            "chunk_id": "id3",
            "page_content": "Content 3",
            "metadata": {"source_file": "paper1.pdf", "page": 2, "chat_id": "existing"},
        },
        {
            "chunk_id": "id4",
            "page_content": "Content 4",
            "metadata": {"source_file": None, "page": 1},  # No source_file
        },
    ]
    docstore_file = tmp_path / "chunks.jsonl"
    original_text = "".join(json.dumps(record) + "\n" for record in records)
    docstore_file.write_text(original_text, encoding="utf-8")

    with patch("app.config.CORPUS_DIR", str(corpus_dir)):
        migrated_records, changed = _migrate_legacy_chat_ids(
            records, db_path=str(tmp_path)
        )

    assert changed is True
    assert migrated_records[0]["metadata"]["chat_id"] is None  # From corpus
    assert migrated_records[1]["metadata"]["chat_id"] == LEGACY_CHAT_ID
    assert migrated_records[2]["metadata"]["chat_id"] == "existing"  # Unchanged
    assert migrated_records[3]["metadata"]["chat_id"] == LEGACY_CHAT_ID

    backup = tmp_path / "chunks.jsonl.pre-scope.bak"
    assert backup.exists()
    assert backup.read_text(encoding="utf-8") == original_text
    persisted = load_docstore(str(tmp_path))
    assert [r["metadata"]["chat_id"] for r in persisted] == [
        None,
        LEGACY_CHAT_ID,
        "existing",
        LEGACY_CHAT_ID,
    ]


def test_legacy_migration_requires_corpus_path_not_filename(tmp_path):
    """Same-named private uploads are quarantined; only corpus paths stay global."""
    corpus_dir = tmp_path / "research-papers"
    dataset_dir = tmp_path / "dataset"
    corpus_dir.mkdir()
    dataset_dir.mkdir()
    corpus_file = corpus_dir / "known.pdf"
    private_file = dataset_dir / "known.pdf"
    corpus_file.write_bytes(b"corpus pdf")
    private_file.write_bytes(b"private pdf")

    records = [
        {
            "chunk_id": "corpus",
            "page_content": "corpus content",
            "metadata": {
                "source_file": "known.pdf",
                "source": str(corpus_file),
                "file_path": str(corpus_file),
                "page": 1,
            },
        },
        {
            "chunk_id": "private",
            "page_content": "private content",
            "metadata": {
                "source_file": "known.pdf",
                "source": str(private_file),
                "file_path": str(private_file),
                "page": 1,
            },
        },
        {
            "chunk_id": "basename-only",
            "page_content": "ambiguous content",
            "metadata": {"source_file": "known.pdf", "page": 1},
        },
        {
            "chunk_id": "conflicting",
            "page_content": "conflicting content",
            "metadata": {
                "source_file": "known.pdf",
                "source": str(corpus_file),
                "file_path": str(private_file),
                "page": 1,
            },
        },
    ]
    docstore_file = tmp_path / "chunks.jsonl"
    original_text = "".join(json.dumps(record) + "\n" for record in records)
    docstore_file.write_text(original_text, encoding="utf-8")

    with patch("app.config.CORPUS_DIR", str(corpus_dir)):
        migrated_records, changed = _migrate_legacy_chat_ids(
            records, db_path=str(tmp_path)
        )

    assert changed is True
    assert [r["metadata"]["chat_id"] for r in migrated_records] == [
        None,
        LEGACY_CHAT_ID,
        LEGACY_CHAT_ID,
        LEGACY_CHAT_ID,
    ]
    assert docstore_file.read_text(encoding="utf-8") != original_text


def test_legacy_migration_relative_corpus_path_is_resolved_safely(tmp_path):
    """Relative corpus paths resolve against the project base; traversal fails."""
    base_dir = tmp_path / "project"
    (base_dir / "research-papers").mkdir(parents=True)
    (base_dir / "research-papers" / "known.pdf").write_bytes(b"corpus pdf")
    rel_corpus = os.path.join("research-papers", "known.pdf")

    records = [
        {
            "chunk_id": "relative-genuine",
            "page_content": "relative genuine",
            "metadata": {
                "source_file": "known.pdf",
                "source": rel_corpus,
                "page": 1,
            },
        },
        {
            "chunk_id": "relative-escape",
            "page_content": "relative escape",
            "metadata": {
                "source_file": "known.pdf",
                "source": os.path.join("..", "dataset", "known.pdf"),
                "page": 1,
            },
        },
    ]

    with patch("app.config.BASE_DIR", str(base_dir)), patch(
        "app.config.CORPUS_DIR", str(base_dir / "research-papers")
    ):
        migrated_records, _ = _migrate_legacy_chat_ids(
            records, db_path=str(tmp_path)
        )

    assert migrated_records[0]["metadata"]["chat_id"] is None
    assert migrated_records[1]["metadata"]["chat_id"] == LEGACY_CHAT_ID


def test_legacy_windows_corpus_path_resolves_inside_linux_container(tmp_path):
    """Windows paths baked into the bundled index still resolve in the container."""
    corpus_dir = tmp_path / "research-papers"
    corpus_dir.mkdir()
    (corpus_dir / "GraphRAG_2025.pdf").write_bytes(b"%PDF fake pdf")
    private_dir = tmp_path / "dataset"
    private_dir.mkdir()
    (private_dir / "known.pdf").write_bytes(b"%PDF private pdf")

    legacy_path = (
        r"C:\Users\someone\project\research-papers\GraphRAG_2025.pdf"
    )
    private_path = r"C:\Users\someone\project\dataset\known.pdf"

    with patch("app.config.CORPUS_DIR", str(corpus_dir)):
        from app.ingestion.index import _resolve_corpus_path

        resolved = _resolve_corpus_path(legacy_path)
        assert resolved == os.path.realpath(str(corpus_dir / "GraphRAG_2025.pdf"))
        assert _resolve_corpus_path(private_path) is None
        assert (
            _resolve_corpus_path(
                r"C:\Users\someone\project\research-papers\..\dataset\known.pdf"
            )
            is None
        )


def test_legacy_migration_requires_existing_pdf_file(tmp_path):
    """Test that _is_bundled_corpus_record requires existing regular PDF files."""
    from app.ingestion.index import _is_bundled_corpus_record

    corpus_dir = tmp_path / "research-papers"
    corpus_dir.mkdir()

    # Test 1: Existing PDF file -> True
    pdf_file = corpus_dir / "paper1.pdf"
    pdf_file.write_bytes(b"%PDF fake pdf")
    metadata = {
        "source_file": "paper1.pdf",
        "source": str(pdf_file),
        "file_path": str(pdf_file),
        "page": 1,
    }

    with patch("app.config.CORPUS_DIR", str(corpus_dir)):
        assert _is_bundled_corpus_record(metadata) is True

    # Test 2: Missing file with PDF extension -> False
    missing_file = corpus_dir / "missing.pdf"
    metadata_missing = {
        "source_file": "missing.pdf",
        "source": str(missing_file),
        "file_path": str(missing_file),
        "page": 1,
    }

    with patch("app.config.CORPUS_DIR", str(corpus_dir)):
        assert _is_bundled_corpus_record(metadata_missing) is False

    # Test 3: Non-PDF file (e.g., .txt) -> False
    txt_file = corpus_dir / "document.txt"
    txt_file.write_bytes(b"text document")
    metadata_txt = {
        "source_file": "document.txt",
        "source": str(txt_file),
        "file_path": str(txt_file),
        "page": 1,
    }

    with patch("app.config.CORPUS_DIR", str(corpus_dir)):
        assert _is_bundled_corpus_record(metadata_txt) is False

    # Test 5: PDF with uppercase extension -> True (case-insensitive check)
    pdf_upper = corpus_dir / "paper2.PDF"
    pdf_upper.write_bytes(b"%PDF fake pdf")
    metadata_upper = {
        "source_file": "paper2.PDF",
        "source": str(pdf_upper),
        "file_path": str(pdf_upper),
        "page": 1,
    }

    with patch("app.config.CORPUS_DIR", str(corpus_dir)):
        assert _is_bundled_corpus_record(metadata_upper) is True

    # Test 6: PDF with mixed case extension -> True (case-insensitive check)
    pdf_mixed = corpus_dir / "paper3.PdF"
    pdf_mixed.write_bytes(b"%PDF fake pdf")
    metadata_mixed = {
        "source_file": "paper3.PdF",
        "source": str(pdf_mixed),
        "file_path": str(pdf_mixed),
        "page": 1,
    }

    with patch("app.config.CORPUS_DIR", str(corpus_dir)):
        assert _is_bundled_corpus_record(metadata_mixed) is True
    """If backup creation fails, chunks.jsonl must remain unchanged."""
    (tmp_path / "keep.pdf").write_bytes(b"pdf")
    records = [
        {
            "chunk_id": "id1",
            "page_content": "Content 1",
            "metadata": {"source_file": "keep.pdf", "page": 1},
        },
    ]
    docstore_file = tmp_path / "chunks.jsonl"
    original_text = "".join(json.dumps(record) + "\n" for record in records)
    docstore_file.write_text(original_text, encoding="utf-8")

    with patch(
        "app.ingestion.index.shutil.copy2",
        side_effect=OSError("backup failed"),
    ):
        with pytest.raises(OSError):
            _migrate_legacy_chat_ids(records, db_path=str(tmp_path))

    assert docstore_file.read_text(encoding="utf-8") == original_text
    assert not (tmp_path / "chunks.jsonl.pre-scope.bak").exists()


def test_legacy_migration_no_corpus(tmp_path):
    """Test migration when corpus directory doesn't exist."""
    docstore_path = tmp_path / "chunks.jsonl"
    records = [
        {
            "chunk_id": "id1",
            "page_content": "Content 1",
            "metadata": {"source_file": "paper1.pdf", "page": 1},
        },
    ]
    original_text = "".join(json.dumps(record) + "\n" for record in records)
    docstore_path.write_text(original_text, encoding="utf-8")

    with patch("app.config.CORPUS_DIR", str(tmp_path / "non-existent")):
        migrated_records, changed = _migrate_legacy_chat_ids(
            records, db_path=str(tmp_path)
        )

    assert changed is True
    assert migrated_records[0]["metadata"]["chat_id"] == LEGACY_CHAT_ID
    assert load_docstore(str(tmp_path))[0]["metadata"]["chat_id"] == LEGACY_CHAT_ID
    backup = tmp_path / "chunks.jsonl.pre-scope.bak"
    assert backup.exists()
    assert backup.read_text(encoding="utf-8") == original_text


def test_load_store_migrates_legacy_records_in_place(tmp_path):
    from langchain_core.embeddings import FakeEmbeddings

    docs = [
        Document(page_content="legacy text", metadata={"source_file": "old.pdf", "page": 1})
    ]
    with patch(
        "app.ingestion.index.get_embeddings", return_value=FakeEmbeddings(size=8)
    ), patch("app.config.CORPUS_DIR", str(tmp_path / "missing-corpus")):
        create_store(docs, str(tmp_path))
        original_text = (tmp_path / "chunks.jsonl").read_text(encoding="utf-8")
        store, records = load_store(str(tmp_path))

    assert records[0]["metadata"]["chat_id"] == LEGACY_CHAT_ID
    assert load_docstore(str(tmp_path))[0]["metadata"]["chat_id"] == LEGACY_CHAT_ID
    assert (tmp_path / "chunks.jsonl.pre-scope.bak").read_text(
        encoding="utf-8"
    ) == original_text
    faiss_doc = list(store.docstore._dict.values())[0]
    assert faiss_doc.metadata["chat_id"] == LEGACY_CHAT_ID


def test_chat_request_validates_chat_id():
    """Test ChatRequest model validation."""
    # Should create with empty chat_id
    req = ChatRequest(query="test", search_mode="web", chat_id="")
    assert req.chat_id == ""

    # Should create with non-empty chat_id
    req = ChatRequest(query="test", search_mode="pdf", chat_id="chat1")
    assert req.chat_id == "chat1"

    # Should validate max_length
    long_id = "x" * 101
    # This should raise validation error due to max_length=100
    with pytest.raises(ValueError):
        ChatRequest(query="test", search_mode="pdf", chat_id=long_id)


def test_api_chat_whitespace_chat_id_rejection():
    """Test API rejects whitespace-only chat_id for PDF mode."""
    with patch("app.api.ask.brain.ensure_loaded"):
        app_state.brain.vector_store = MagicMock()
        app_state.brain.vector_store.index.ntotal = 42
        app_state.brain.rag_chain = MagicMock()

    # Whitespace-only should be rejected
    response = client.post(
        "/api/chat",
        json={
            "query": "test query",
            "search_mode": "pdf",
            "chat_id": "   "  # whitespace only
        }
    )
    assert response.status_code == 422
    assert "non-whitespace-only" in response.json()["detail"]


def test_api_chat_blank_chat_id_rejection():
    """Test API rejects blank chat_id for PDF mode."""
    with patch("app.api.ask.brain.ensure_loaded"):
        app_state.brain.vector_store = MagicMock()
        app_state.brain.vector_store.index.ntotal = 42
        app_state.brain.rag_chain = MagicMock()

    # Empty string should be rejected
    response = client.post(
        "/api/chat",
        json={
            "query": "test query",
            "search_mode": "pdf",
            "chat_id": ""  # empty
        }
    )
    assert response.status_code == 422
    assert "non-blank" in response.json()["detail"]


def test_api_chat_web_mode_does_not_require_chat_id(monkeypatch):
    """Test web mode doesn't require chat_id."""
    monkeypatch.setattr(
        "app.api.ask._explicit_web_search",
        lambda request, started: {
            "answer": "web answer",
            "sources": [],
            "citations": [],
            "suggestions": [],
            "trace": [],
            "latency_ms": 0,
            "usage": {"llm_calls": 0, "retries": 0},
            "mode": "web",
        },
    )
    response = client.post(
        "/api/chat",
        json={"query": "test query", "search_mode": "web", "chat_id": ""},
    )
    assert response.status_code == 200
    assert response.json()["answer"] == "web answer"


def test_api_chat_pdf_mode_requires_chat_id_key():
    """PDF mode rejects a missing chat_id entirely."""
    response = client.post(
        "/api/chat", json={"query": "test query", "search_mode": "pdf"}
    )
    assert response.status_code == 422
    assert "non-blank" in response.json()["detail"]


def test_api_chat_rejects_reserved_legacy_chat_id(monkeypatch):
    """PDF chat must reject the reserved legacy sentinel before loading brain."""
    ensure = MagicMock(side_effect=AssertionError("ensure_loaded must not run"))
    monkeypatch.setattr("app.api.ask.brain.ensure_loaded", ensure)

    for search_mode in ("pdf", "web"):
        for bad_id in (LEGACY_CHAT_ID, f" {LEGACY_CHAT_ID} "):
            response = client.post(
                "/api/chat",
                json={
                    "query": "test query",
                    "search_mode": search_mode,
                    "chat_id": bad_id,
                },
            )
            assert response.status_code == 422
            assert "reserved" in response.json()["detail"]

    ensure.assert_not_called()


def test_api_chat_normalizes_chat_id_before_pipeline(monkeypatch):
    """Surrounding whitespace is stripped before the pipeline sees chat_id."""
    from app.api import ask as ask_api

    captured = {}

    def fake_run(request):
        captured["chat_id"] = request.get("chat_id")
        return {
            "answer": "ok",
            "citations": [],
            "suggestions": [],
            "trace": [],
            "usage": {},
        }

    monkeypatch.setitem(ask_api.PIPELINES, "naive", fake_run)
    monkeypatch.setattr("app.api.ask.brain.ensure_loaded", MagicMock())
    monkeypatch.setattr("app.api.ask.brain.rag_chain", MagicMock())
    response = client.post(
        "/api/chat",
        json={
            "query": "test query",
            "search_mode": "pdf",
            "mode": "naive",
            "chat_id": "  chat1  ",
        },
    )
    assert response.status_code == 200
    assert captured["chat_id"] == "chat1"


def test_ingest_endpoints_reject_reserved_legacy_chat_id(monkeypatch):
    """All ingestion endpoints reject the reserved legacy sentinel with 422."""
    ensure = MagicMock(side_effect=AssertionError("ensure_loaded must not run"))
    monkeypatch.setattr("app.api.ingest.brain.ensure_loaded", ensure)

    upload = client.post(
        "/api/upload",
        files={"file": ("a.pdf", b"%PDF-1.4 fake", "application/pdf")},
        data={"chat_id": LEGACY_CHAT_ID},
    )
    assert upload.status_code == 422
    assert "reserved" in upload.json()["detail"]

    scrape = client.post(
        "/api/scrape",
        data={"link": "https://example.com", "chat_id": LEGACY_CHAT_ID},
    )
    assert scrape.status_code == 422
    assert "reserved" in scrape.json()["detail"]

    youtube = client.post(
        "/api/youtube",
        data={"link": "https://youtu.be/abc123", "chat_id": LEGACY_CHAT_ID},
    )
    assert youtube.status_code == 422
    assert "reserved" in youtube.json()["detail"]

    ensure.assert_not_called()


def test_ingest_endpoints_require_chat_id():
    """All ingestion endpoints require a non-blank chat_id form field."""
    upload = client.post(
        "/api/upload",
        files={"file": ("a.pdf", b"%PDF-1.4 fake", "application/pdf")},
    )
    assert upload.status_code == 422

    scrape_missing = client.post(
        "/api/scrape", data={"link": "https://example.com"}
    )
    assert scrape_missing.status_code == 422
    scrape_blank = client.post(
        "/api/scrape", data={"link": "https://example.com", "chat_id": "   "}
    )
    assert scrape_blank.status_code == 422

    youtube_missing = client.post(
        "/api/youtube", data={"link": "https://youtu.be/abc123"}
    )
    assert youtube_missing.status_code == 422
    youtube_blank = client.post(
        "/api/youtube", data={"link": "https://youtu.be/abc123", "chat_id": "   "}
    )
    assert youtube_blank.status_code == 422


def test_scope_aware_chunk_ids_and_dedupe(tmp_path):
    """Identical content in different chats gets distinct IDs and survives dedupe."""
    from langchain_core.embeddings import FakeEmbeddings

    def make_doc(chat_id):
        return Document(
            page_content="same content",
            metadata={"source_file": "a.pdf", "page": 1, "chat_id": chat_id},
        )

    docs = [make_doc("chat1"), make_doc("chat1"), make_doc("chat2")]
    with patch(
        "app.ingestion.index.get_embeddings", return_value=FakeEmbeddings(size=8)
    ):
        store = create_store(docs, str(tmp_path))

    records = load_docstore(str(tmp_path))
    assert store.index.ntotal == 2
    assert len(records) == 2
    assert {r["metadata"]["chat_id"] for r in records} == {"chat1", "chat2"}
    assert len({r["chunk_id"] for r in records}) == 2


def test_dense_top_k_filters_foreign_ranks():
    """Dense search expands raw candidates until k visible docs are found."""
    from types import SimpleNamespace

    class IndexStub:
        ntotal = 5

    class RankedStore:
        def __init__(self, docs):
            self.docs = docs
            self.index = IndexStub()
            self.calls = []

        def similarity_search_with_score(self, query, k):
            self.calls.append(k)
            return [(doc, float(i)) for i, doc in enumerate(self.docs[:k])]

    def doc(text, chat):
        return Document(
            page_content=text,
            metadata={"source_file": "x.pdf", "page": 1, "chat_id": chat},
        )

    docs = [
        doc("foreign-1", "chat2"),
        doc("foreign-2", "chat2"),
        doc("foreign-3", "chat2"),
        doc("mine", "chat1"),
        doc("global", None),
    ]
    store = RankedStore(docs)
    results = dense_search(store, "q", k=2, chat_id="chat1")
    assert [r["document"].page_content for r in results] == ["mine", "global"]
    assert [r["rank"] for r in results] == [0, 1]

    global_results = dense_search(RankedStore(docs), "q", k=2, chat_id=None)
    assert [r["document"].page_content for r in global_results] == ["global"]


def test_bm25_top_k_filters_foreign_ranks_and_keeps_alignment():
    """BM25 filters eligible records before top-k slicing without misaligning."""
    records = [
        {
            "chunk_id": "global",
            "page_content": "test global",
            "metadata": {"chunk_id": "global", "chat_id": None},
        },
        {
            "chunk_id": "chat1-a",
            "page_content": "test chat1 a",
            "metadata": {"chunk_id": "chat1-a", "chat_id": "chat1"},
        },
        {
            "chunk_id": "chat2",
            "page_content": "test chat2",
            "metadata": {"chunk_id": "chat2", "chat_id": "chat2"},
        },
        {
            "chunk_id": "legacy",
            "page_content": "test legacy",
            "metadata": {"chunk_id": "legacy"},
        },
        {
            "chunk_id": "chat1-b",
            "page_content": "test chat1 b",
            "metadata": {"chunk_id": "chat1-b", "chat_id": "chat1"},
        },
    ]
    index = build_bm25(records)
    with patch.object(
        index, "get_scores", return_value=[0.1, 0.5, 0.9, 0.8, 0.7]
    ):
        results = bm25_search(index, records, "test", k=2, chat_id="chat1")
        assert [r["document"].metadata["chunk_id"] for r in results] == [
            "chat1-b",
            "chat1-a",
        ]
        assert [r["rank"] for r in results] == [0, 1]
        assert [r["score"] for r in results] == [0.7, 0.5]

        chat2_results = bm25_search(index, records, "test", k=1, chat_id="chat2")
        assert [r["document"].metadata["chunk_id"] for r in chat2_results] == ["chat2"]


def test_naive_run_dispatches_scoped_chain_only_when_chat_id_present():
    from app.pipelines import naive

    brain_chain = MagicMock()
    brain_chain.invoke.return_value = {"answer": "shared", "context": []}
    scoped_chain = MagicMock()
    scoped_chain.invoke.return_value = {"answer": "scoped", "context": []}
    app_state.brain.reset()
    app_state.brain.rag_chain = brain_chain
    app_state.brain.vector_store = MagicMock()
    try:
        with patch(
            "app.pipelines.naive.create_rag_chain", return_value=scoped_chain
        ) as create:
            shared = naive.run({"query": "q"})
            create.assert_not_called()
            assert shared["answer"] == "shared"

            scoped = naive.run({"query": "q", "chat_id": "chat1"})
            create.assert_called_once_with(app_state.brain.vector_store, "chat1")
            assert scoped["answer"] == "scoped"
    finally:
        app_state.brain.reset()


def test_naive_run_real_faiss_filters_private_chat_and_defaults_global(monkeypatch):
    """Real in-memory FAISS filter hides private chats; default chain is global-only."""
    from langchain_core.embeddings import FakeEmbeddings
    from langchain_core.messages import AIMessage
    from langchain_core.runnables import RunnableLambda

    from app.pipelines import naive

    docs = [
        Document(
            page_content="Global shared fact",
            metadata={"source_file": "global.pdf", "page": 1, "chat_id": None},
        ),
        Document(
            page_content="Private A secret",
            metadata={"source_file": "private-a.pdf", "page": 1, "chat_id": "chatA"},
        ),
        Document(
            page_content="Private B fact",
            metadata={"source_file": "private-b.pdf", "page": 1, "chat_id": "chatB"},
        ),
    ]
    store = FAISS.from_documents(docs, FakeEmbeddings(size=8))
    monkeypatch.setenv("GROQ_API_KEY", "test-key")
    monkeypatch.setattr(
        naive,
        "get_llm",
        lambda **kwargs: RunnableLambda(
            lambda prompt: AIMessage(content="Grounded answer.")
        ),
    )

    app_state.brain.reset()
    app_state.brain.vector_store = store
    try:
        result = naive.run(
            {"query": "facts", "chat_history": "", "chat_id": "chatB"}
        )
        chat_b_sources = [c["source_file"] for c in result["citations"]]
        assert "global.pdf" in chat_b_sources
        assert "private-b.pdf" in chat_b_sources
        assert "private-a.pdf" not in chat_b_sources

        # Shared chain built without chat_id must be global-only for direct calls.
        app_state.brain.rag_chain = naive.create_rag_chain(store)
        global_result = naive.run({"query": "facts", "chat_history": ""})
        global_sources = [c["source_file"] for c in global_result["citations"]]
        assert global_sources == ["global.pdf"]
        assert "private-a.pdf" not in global_sources
        assert "private-b.pdf" not in global_sources
    finally:
        app_state.brain.reset()


def test_pipeline_normalizes_chat_id():
    """Test that pipelines normalize chat_id like the API does."""
    from app.pipelines import naive
    from app.retrieval.scope import normalize_optional_chat_id

    brain_chain = MagicMock()
    brain_chain.invoke.return_value = {"answer": "shared", "context": []}
    scoped_chain = MagicMock()
    scoped_chain.invoke.return_value = {"answer": "scoped", "context": []}
    app_state.brain.reset()
    app_state.brain.rag_chain = brain_chain
    app_state.brain.vector_store = MagicMock()

    try:
        with patch(
            "app.pipelines.naive.create_rag_chain", return_value=scoped_chain
        ) as create:
            # Test 1: chat_id with whitespace should be normalized
            result = naive.run({"query": "q", "chat_id": " chatA "})
            create.assert_called_once_with(app_state.brain.vector_store, "chatA")
            assert result["answer"] == "scoped"

            # Reset mock
            create.reset_mock()

            # Test 2: chat_id None should result in None (global-only)
            result = naive.run({"query": "q", "chat_id": None})
            create.assert_called_once_with(app_state.brain.vector_store, None)
            assert result["answer"] == "scoped"

            # Reset mock
            create.reset_mock()

            # Test 3: Empty string chat_id should become None (global-only via validation)
            # Note: normalize_optional_chat_id("") raises ValueError
            with pytest.raises(ValueError, match="must be non-blank"):
                naive.run({"query": "q", "chat_id": ""})

            # Test 4: __legacy__ should raise ValueError
            with pytest.raises(ValueError, match="reserved"):
                naive.run({"query": "q", "chat_id": "__legacy__"})

    finally:
        app_state.brain.reset()


def test_agentic_retrieve_passes_chat_id_from_state(monkeypatch):
    from app.pipelines.agentic import nodes

    captured = {}

    def fake_retrieve(query, *, trace=None, include_stages=True, chat_id=None):
        captured["query"] = query
        captured["chat_id"] = chat_id
        return []

    monkeypatch.setattr(nodes, "retrieve_candidates", fake_retrieve)
    state = nodes.retrieve(
        {
            "question": "q",
            "rewritten_question": "rw",
            "chat_id": "chat1",
            "trace": [],
        }
    )
    assert captured == {"query": "rw", "chat_id": "chat1"}
    assert state["candidates"] == []


def test_api_upload_whitespace_chat_id_rejection():
    """Test upload endpoint rejects whitespace-only chat_id."""
    # Whitespace-only should be rejected
    response = client.post(
        "/api/upload",
        files={"file": ("test.pdf", b"%PDF-1.4 fake", "application/pdf")},
        data={"chat_id": "   "}  # whitespace only
    )
    assert response.status_code == 422
    assert "non-whitespace-only" in response.json()["detail"]


def test_api_upload_blank_chat_id_rejection():
    """Test upload endpoint rejects blank chat_id."""
    # Empty should be rejected (min_length=1 already catches this)
    response = client.post(
        "/api/upload",
        files={"file": ("test.pdf", b"%PDF-1.4 fake", "application/pdf")},
        data={"chat_id": ""}  # empty
    )
    assert response.status_code == 422
    # Could be Pydantic validation or our custom validation


if __name__ == "__main__":
    pytest.main([__file__, "-v"])