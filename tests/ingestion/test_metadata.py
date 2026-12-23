"""Tests for deterministic chunk metadata."""

from langchain_core.documents import Document

from app.ingestion.metadata import ensure_chunk_metadata, ensure_chunks_metadata


def test_chunk_id_is_deterministic_and_namespaced():
    a = Document(
        page_content="Hello   world",
        metadata={"source_file": "a.pdf", "page": 2},
    )
    b = Document(
        page_content="Hello world",
        metadata={"source_file": "a.pdf", "page": 2},
    )
    assert ensure_chunk_metadata(a, 0).metadata["chunk_id"] == ensure_chunk_metadata(
        b, 0
    ).metadata["chunk_id"]
    assert a.metadata["chunk_id"].startswith("sha1:")
    assert len(a.metadata["chunk_id"]) == 21


def test_same_text_on_different_pages_gets_different_ids():
    a = Document(page_content="same", metadata={"source_file": "a.pdf", "page": 1})
    b = Document(page_content="same", metadata={"source_file": "a.pdf", "page": 2})
    ensure_chunk_metadata(a, 0)
    ensure_chunk_metadata(b, 0)
    assert a.metadata["chunk_id"] != b.metadata["chunk_id"]


def test_missing_metadata_and_unicode_are_safe():
    doc = Document(page_content="  café\n\nresearch  ", metadata={})
    ensure_chunk_metadata(doc, 0)
    assert doc.metadata["source_file"] == "Unknown Document"
    assert doc.metadata["page"] == "?"
    assert doc.metadata["ordinal"] == 0
    assert doc.metadata["chunk_id"]


def test_ordinals_are_per_source_and_page():
    docs = [
        Document(page_content=str(i), metadata={"source_file": "a.pdf", "page": 1})
        for i in range(2)
    ]
    docs += [Document(page_content="x", metadata={"source_file": "a.pdf", "page": 2})]
    result = ensure_chunks_metadata(docs)
    assert [d.metadata["ordinal"] for d in result] == [0, 1, 0]


def test_existing_chunk_id_is_preserved():
    doc = Document(
        page_content="text",
        metadata={"source_file": "a.pdf", "page": 1, "chunk_id": "sha1:existing"},
    )
    ensure_chunk_metadata(doc, 0)
    assert doc.metadata["chunk_id"] == "sha1:existing"
    assert doc.metadata["content_hash"]


def test_ordinals_handle_unhashable_pages_and_string_int_equivalence():
    docs = [
        Document(page_content="a", metadata={"source_file": "a.pdf", "page": [1]}),
        Document(page_content="b", metadata={"source_file": "a.pdf", "page": [1]}),
        Document(page_content="c", metadata={"source_file": "a.pdf", "page": "1"}),
        Document(page_content="d", metadata={"source_file": "a.pdf", "page": 1}),
    ]
    ensure_chunks_metadata(docs)
    assert [doc.metadata["ordinal"] for doc in docs] == [0, 1, 0, 1]


def test_reingestion_drift_changes_only_changed_content():
    first = Document(
        page_content="same text", metadata={"source_file": "a.pdf", "page": 1}
    )
    second = Document(
        page_content="same text", metadata={"source_file": "a.pdf", "page": 1}
    )
    ensure_chunk_metadata(first, 0)
    ensure_chunk_metadata(second, 0)
    assert first.metadata["chunk_id"] == second.metadata["chunk_id"]

    second.page_content = "changed text"
    ensure_chunk_metadata(second, 0)
    assert second.metadata["chunk_id"] != first.metadata["chunk_id"]
    assert second.metadata["content_hash"] != first.metadata["content_hash"]


def test_malformed_existing_chunk_id_is_replaced():
    doc = Document(
        page_content="text",
        metadata={"source_file": "a.pdf", "page": 1, "chunk_id": 123},
    )
    ensure_chunk_metadata(doc, 0)
    assert isinstance(doc.metadata["chunk_id"], str)
    assert doc.metadata["chunk_id"].startswith("sha1:")