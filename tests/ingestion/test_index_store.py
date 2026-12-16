"""Tests for FAISS + docstore persistence and legacy backfill."""

import json
import os
from unittest.mock import patch

from langchain_core.documents import Document
from langchain_core.embeddings import FakeEmbeddings

from app.ingestion.index import (
    add_to_store,
    append_docstore,
    create_store,
    load_docstore,
    load_store,
)


def _fake_embeddings():
    return FakeEmbeddings(size=8)


def _docs():
    return [
        Document(page_content="alpha", metadata={"source_file": "a.pdf", "page": 1}),
        Document(page_content="beta", metadata={"source_file": "a.pdf", "page": 2}),
    ]


def test_create_and_load_store_roundtrip(tmp_path):
    with patch("app.ingestion.index.get_embeddings", return_value=_fake_embeddings()):
        create_store(_docs(), str(tmp_path))
        _, records = load_store(str(tmp_path))

    assert len(records) == 2
    ids = {record["chunk_id"] for record in records}
    assert all(chunk_id.startswith("sha1:") for chunk_id in ids)
    assert os.path.exists(tmp_path / "index.faiss")
    assert os.path.exists(tmp_path / "chunks.jsonl")


def test_load_store_backfills_missing_docstore(tmp_path):
    with patch("app.ingestion.index.get_embeddings", return_value=_fake_embeddings()):
        create_store(_docs(), str(tmp_path))
    original_ids = {record["chunk_id"] for record in load_docstore(str(tmp_path))}
    os.remove(tmp_path / "chunks.jsonl")

    with patch("app.ingestion.index.get_embeddings", return_value=_fake_embeddings()):
        store, records = load_store(str(tmp_path))

    assert len(records) == 2
    assert {record["chunk_id"] for record in records} == original_ids
    # The retrievable FAISS documents must carry the same IDs, not copies.
    faiss_docs = list(store.docstore._dict.values())
    assert len(faiss_docs) == 2
    assert all(doc.metadata.get("chunk_id") for doc in faiss_docs)
    assert {doc.metadata["chunk_id"] for doc in faiss_docs} == original_ids
    retrieved = store.similarity_search("alpha", k=1)
    assert retrieved[0].metadata["chunk_id"] in original_ids


def test_load_store_reconciles_ids_into_faiss_when_jsonl_exists(tmp_path):
    with patch("app.ingestion.index.get_embeddings", return_value=_fake_embeddings()):
        store = create_store(_docs(), str(tmp_path))
        # Simulate an old FAISS index whose docstore lacks citation metadata.
        for doc in store.docstore._dict.values():
            doc.metadata.pop("chunk_id", None)
            doc.metadata.pop("content_hash", None)
            doc.metadata.pop("ordinal", None)
        store.save_local(str(tmp_path))

        store, records = load_store(str(tmp_path))

    faiss_docs = list(store.docstore._dict.values())
    assert len(faiss_docs) == len(records) == 2
    assert all(doc.metadata.get("chunk_id") for doc in faiss_docs)
    assert {doc.metadata["chunk_id"] for doc in faiss_docs} == {
        record["chunk_id"] for record in records
    }


def test_create_store_dedupes_identical_chunks(tmp_path):
    docs = [
        Document(page_content="same", metadata={"source_file": "a.pdf", "page": 1}),
        Document(page_content="same", metadata={"source_file": "a.pdf", "page": 1}),
    ]
    with patch("app.ingestion.index.get_embeddings", return_value=_fake_embeddings()):
        store = create_store(docs, str(tmp_path))

    assert store.index.ntotal == 1
    assert len(load_docstore(str(tmp_path))) == 1


def test_add_to_store_appends_new_chunks(tmp_path):
    docs = _docs()
    with patch("app.ingestion.index.get_embeddings", return_value=_fake_embeddings()):
        store = create_store([docs[0]], str(tmp_path))
        add_to_store(store, [docs[1]], str(tmp_path))

    assert store.index.ntotal == 2
    assert len(load_docstore(str(tmp_path))) == 2


def test_add_to_store_skips_duplicate_chunks(tmp_path):
    docs = _docs()
    with patch("app.ingestion.index.get_embeddings", return_value=_fake_embeddings()):
        store = create_store([docs[0]], str(tmp_path))
        add_to_store(store, [docs[0]], str(tmp_path))

    assert store.index.ntotal == 1
    assert len(load_docstore(str(tmp_path))) == 1


def test_load_store_repairs_docstore_count_mismatch(tmp_path):
    docs = _docs()
    with patch("app.ingestion.index.get_embeddings", return_value=_fake_embeddings()):
        create_store(docs, str(tmp_path))
        extra = Document(
            page_content="orphan",
            metadata={"source_file": "b.pdf", "page": 9},
        )
        append_docstore([extra], str(tmp_path))
        _, records = load_store(str(tmp_path))

    assert len(records) == 2
    assert all(record["page_content"] != "orphan" for record in records)


def test_add_to_store_after_legacy_backfill_preserves_old_records(tmp_path):
    old = Document(page_content="old", metadata={"source_file": "old.pdf", "page": 1})
    new = Document(page_content="new", metadata={"source_file": "new.pdf", "page": 1})
    with patch("app.ingestion.index.get_embeddings", return_value=_fake_embeddings()):
        store = create_store([old], str(tmp_path))
        os.remove(tmp_path / "chunks.jsonl")
        store, backfilled = load_store(str(tmp_path))
        assert len(backfilled) == 1

        add_to_store(store, [new], str(tmp_path))

    records = load_docstore(str(tmp_path))
    assert store.index.ntotal == 2
    assert len(records) == 2
    assert {record["metadata"]["source_file"] for record in records} == {
        "old.pdf",
        "new.pdf",
    }


def test_duplicate_upload_on_legacy_index_persists_backfill(tmp_path):
    old = Document(page_content="old", metadata={"source_file": "old.pdf", "page": 1})
    with patch("app.ingestion.index.get_embeddings", return_value=_fake_embeddings()):
        store = create_store([old], str(tmp_path))
        os.remove(tmp_path / "chunks.jsonl")
        store, _ = load_store(str(tmp_path))

        add_to_store(store, [old], str(tmp_path))

    assert store.index.ntotal == 1
    assert os.path.exists(tmp_path / "chunks.jsonl")
    assert len(load_docstore(str(tmp_path))) == 1


def test_load_store_repairs_rows_without_chunk_ids(tmp_path):
    with patch("app.ingestion.index.get_embeddings", return_value=_fake_embeddings()):
        create_store(_docs(), str(tmp_path))

    with open(tmp_path / "chunks.jsonl", "w", encoding="utf-8") as fh:
        for doc in _docs():
            fh.write(
                json.dumps(
                    {
                        "page_content": doc.page_content,
                        "metadata": {"source_file": "a.pdf", "page": 1},
                    }
                )
                + "\n"
            )

    with patch("app.ingestion.index.get_embeddings", return_value=_fake_embeddings()):
        store, records = load_store(str(tmp_path))

    assert len(records) == 2
    assert all(record["chunk_id"] for record in records)
    assert all(
        doc.metadata.get("chunk_id") for doc in store.docstore._dict.values()
    )