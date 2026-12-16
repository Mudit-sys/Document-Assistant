"""Persistent JSONL docstore for ingested chunks.

The docstore is the single source of truth for chunk text and metadata: the
vector store and BM25 index can always be rebuilt from it. Rows are stored one
JSON object per line so the file stays append-friendly and diffable.
"""

import json
import os

from langchain_core.documents import Document

from app import config
from app.ingestion.metadata import ensure_chunks_metadata

DOCSTORE_FILENAME = "chunks.jsonl"
BM25_FILENAME = "bm25.pkl"


def docstore_path(db_path: str | None = None) -> str:
    """Path to the docstore file inside the index directory."""
    return os.path.join(db_path or config.DB_PATH, DOCSTORE_FILENAME)


def docs_to_records(docs: list[Document]) -> list[dict]:
    """Convert documents to JSONL-ready records with full metadata."""
    return [
        {
            "chunk_id": doc.metadata.get("chunk_id"),
            "page_content": doc.page_content,
            "metadata": dict(doc.metadata),
        }
        for doc in docs
    ]


def _write_records(records: list[dict], path: str) -> None:
    """Atomically write records as JSONL (tmp file then os.replace)."""
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    tmp_path = path + ".tmp"
    with open(tmp_path, "w", encoding="utf-8") as fh:
        for record in records:
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")
    os.replace(tmp_path, path)


def write_docstore(docs: list[Document], db_path: str | None = None) -> str:
    """Overwrite the docstore with ``docs``. Returns the file path."""
    ensure_chunks_metadata(docs)
    path = docstore_path(db_path)
    _write_records(docs_to_records(docs), path)
    return path


def append_docstore(docs: list[Document], db_path: str | None = None) -> str:
    """Append unseen chunks, keeping existing rows. Returns the file path."""
    ensure_chunks_metadata(docs)
    path = docstore_path(db_path)

    records = load_docstore(db_path)
    seen = {record.get("chunk_id") for record in records}
    for record in docs_to_records(docs):
        chunk_id = record.get("chunk_id")
        if chunk_id in seen:
            continue
        seen.add(chunk_id)
        records.append(record)

    _write_records(records, path)
    return path


def load_docstore(db_path: str | None = None) -> list[dict]:
    """Load all docstore records; a missing file yields an empty list."""
    path = docstore_path(db_path)
    if not os.path.exists(path):
        return []

    records: list[dict] = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records
