from langchain_core.documents import Document

from app.ingestion.index import append_docstore, load_docstore, write_docstore


def test_docstore_roundtrip_and_append_deduplicates(tmp_path):
    docs = [Document(page_content="alpha", metadata={"source_file": "a.pdf", "page": 1})]
    write_docstore(docs, str(tmp_path))
    loaded = load_docstore(str(tmp_path))
    assert loaded[0]["page_content"] == "alpha"
    assert loaded[0]["metadata"]["chunk_id"]
    same = Document(page_content="alpha", metadata={"source_file": "a.pdf", "page": 1})
    new = Document(page_content="beta", metadata={"source_file": "a.pdf", "page": 2})
    append_docstore([same, new], str(tmp_path))
    assert len(load_docstore(str(tmp_path))) == 2


def test_load_docstore_missing_returns_empty(tmp_path):
    assert load_docstore(str(tmp_path)) == []


def test_docstore_writes_metadata_fields(tmp_path):
    docs = [Document(page_content="  hello   world ", metadata={"source_file": "b.pdf", "page": "3"})]
    write_docstore(docs, str(tmp_path))
    rec = load_docstore(str(tmp_path))[0]
    assert rec["metadata"]["source_file"] == "b.pdf"
    assert rec["metadata"]["page"] == "3"
    assert rec["metadata"]["ordinal"] == 0
    assert rec["metadata"]["content_hash"]
    assert rec["chunk_id"] == rec["metadata"]["chunk_id"]
