"""Deterministic chunk metadata.

Chunk IDs are stable across re-ingestion of the same source/page/text and are
the backbone for citations, BM25, and the evaluation gold set.
"""

import hashlib
import unicodedata

from langchain_core.documents import Document

DEFAULT_SOURCE_FILE = "Unknown Document"
DEFAULT_PAGE = "?"


def normalize_text(text: str) -> str:
    """Normalize text so trivial whitespace/Unicode differences share IDs."""
    return " ".join(unicodedata.normalize("NFKC", text or "").split())


def content_hash(text: str) -> str:
    """Full SHA-1 hex digest of normalized text."""
    return hashlib.sha1(normalize_text(text).encode("utf-8")).hexdigest()


def chunk_id_for(source_file: str, page: object, text: str, chat_id: str | None = None) -> str:
    """Deterministic ID: source_file + page + normalized text [+ chat_id when non-empty]."""
    payload = f"{source_file}\0{page}\0{normalize_text(text)}"
    # Only include non-empty chat_id in hash payload
    if chat_id and chat_id.strip():
        payload += f"\0{chat_id}"
    digest = hashlib.sha1(payload.encode("utf-8")).hexdigest()[:16]
    return f"sha1:{digest}"


def ensure_chunk_metadata(doc: Document, ordinal: int) -> Document:
    """Fill deterministic citation metadata on a document in place."""
    source_file = doc.metadata.get("source_file") or DEFAULT_SOURCE_FILE
    page = doc.metadata.get("page", DEFAULT_PAGE)
    if page is None:
        page = DEFAULT_PAGE

    chat_id = doc.metadata.get("chat_id")

    existing_id = doc.metadata.get("chunk_id")
    existing_hash = doc.metadata.get("content_hash")
    new_hash = content_hash(doc.page_content)

    doc.metadata["source_file"] = source_file
    doc.metadata["page"] = page
    doc.metadata["ordinal"] = ordinal
    doc.metadata["content_hash"] = new_hash
    if not existing_id or not isinstance(existing_id, str):
        doc.metadata["chunk_id"] = chunk_id_for(source_file, page, doc.page_content, chat_id)
    elif (
        existing_id.startswith("sha1:")
        and existing_hash
        and existing_hash != new_hash
    ):
        # Content changed: keep the ID in sync with what the chunk now says.
        doc.metadata["chunk_id"] = chunk_id_for(source_file, page, doc.page_content, chat_id)
    return doc


def ensure_chunks_metadata(docs: list[Document]) -> list[Document]:
    """Assign metadata with ordinals scoped to (source_file, page)."""
    ordinals: dict[tuple, int] = {}
    for doc in docs:
        source_file = doc.metadata.get("source_file") or DEFAULT_SOURCE_FILE
        page = doc.metadata.get("page", DEFAULT_PAGE)
        if page is None:
            page = DEFAULT_PAGE
        key = (source_file, str(page))
        ordinal = ordinals.get(key, 0)
        ensure_chunk_metadata(doc, ordinal)
        ordinals[key] = ordinal + 1
    return docs