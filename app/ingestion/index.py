"""Persistent JSONL docstore for ingested chunks.

The docstore is the single source of truth for chunk text and metadata: the
vector store and BM25 index can always be rebuilt from it. Rows are stored one
JSON object per line so the file stays append-friendly and diffable.
"""

import json
import ntpath
import os
import tempfile
import shutil

from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document

from app import config
from app.ingestion.metadata import ensure_chunks_metadata
from app.llm import get_embeddings
from app.retrieval.scope import LEGACY_CHAT_ID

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
    """Atomically write records as JSONL using a unique temp file."""
    directory = os.path.dirname(path) or "."
    os.makedirs(directory, exist_ok=True)
    fd, tmp_path = tempfile.mkstemp(prefix=".chunks-", suffix=".tmp", dir=directory)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            for record in records:
                fh.write(json.dumps(record, ensure_ascii=False) + "\n")
        os.replace(tmp_path, path)
    except Exception:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)
        raise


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


def create_store(
    chunks: list[Document], db_path: str | None = None
) -> FAISS:
    """Build a FAISS index and persist it with its docstore."""
    ensure_chunks_metadata(chunks)
    unique_chunks = []
    seen = set()
    for chunk in chunks:
        chunk_id = chunk.metadata.get("chunk_id")
        if chunk_id in seen:
            continue
        seen.add(chunk_id)
        unique_chunks.append(chunk)

    path = db_path or config.DB_PATH
    os.makedirs(path, exist_ok=True)
    vector_store = FAISS.from_documents(unique_chunks, get_embeddings())
    vector_store.save_local(path)
    write_docstore(unique_chunks, path)
    return vector_store


def save_store(
    vector_store: FAISS,
    docs: list[Document] | None = None,
    db_path: str | None = None,
) -> None:
    """Persist FAISS and optionally refresh the docstore."""
    path = db_path or config.DB_PATH
    vector_store.save_local(path)
    if docs is not None:
        write_docstore(docs, path)


def add_to_store(
    vector_store: FAISS,
    docs: list[Document],
    db_path: str | None = None,
) -> FAISS:
    """Add only unseen chunks to FAISS and append them to the docstore.

    If the on-disk docstore is missing or stale (for example an index created
    before docstores existed), reconstruct it from FAISS first so an upload
    never drops the existing chunks from the persisted metadata.
    """
    ensure_chunks_metadata(docs)
    path = db_path or config.DB_PATH

    records = load_docstore(path)
    records_changed = False
    if len(records) != vector_store.index.ntotal:
        records = _backfill_from_faiss(vector_store)
        records_changed = True

    seen = {record.get("chunk_id") for record in records}
    new_docs = []
    for doc in docs:
        chunk_id = doc.metadata.get("chunk_id")
        if chunk_id in seen:
            continue
        seen.add(chunk_id)
        new_docs.append(doc)

    if new_docs:
        vector_store.add_documents(new_docs)
        vector_store.save_local(path)
        records.extend(docs_to_records(new_docs))
        records_changed = True

    if records_changed:
        _write_records(records, docstore_path(path))
    return vector_store


def _faiss_docs_in_order(vector_store: FAISS) -> list[Document]:
    """Return the actual FAISS docstore documents in vector order."""
    docstore = vector_store.docstore
    id_map = getattr(vector_store, "index_to_docstore_id", {}) or {}
    mapping = getattr(docstore, "_dict", {}) or {}
    try:
        order = sorted(id_map, key=lambda key: int(key))
    except (TypeError, ValueError):
        order = list(id_map)
    ordered = [mapping[id_map[i]] for i in order if id_map[i] in mapping]
    if not ordered:
        ordered = list(mapping.values())
    return ordered


def _backfill_from_faiss(vector_store: FAISS) -> list[dict]:
    """Rebuild docstore records from an existing FAISS index in place.

    The original documents in the FAISS docstore are mutated so retrieval
    returns the same deterministic metadata that is written to JSONL.
    """
    try:
        docs = _faiss_docs_in_order(vector_store)
    except Exception as exc:
        print(f"Warning: could not backfill docstore from FAISS: {exc}")
        docs = []

    ensure_chunks_metadata(docs)
    return docs_to_records(docs)


def _reconcile_faiss_metadata(vector_store: FAISS, records: list[dict]) -> bool:
    """Copy JSONL citation metadata onto the retrievable FAISS documents."""
    docs = _faiss_docs_in_order(vector_store)
    if len(docs) != len(records):
        return False

    ensure_chunks_metadata(docs)
    by_id = {
        record.get("chunk_id"): record
        for record in records
        if record.get("chunk_id")
    }
    for doc in docs:
        record = by_id.get(doc.metadata.get("chunk_id"))
        if record and record.get("metadata"):
            doc.metadata = dict(record["metadata"])
    return True


def _records_have_chunk_ids(records: list[dict]) -> bool:
    return all(
        isinstance(record, dict)
        and isinstance(record.get("chunk_id"), str)
        and bool(record["chunk_id"])
        for record in records
    )


def _is_inside_corpus(resolved_path: str) -> bool:
    """True only if resolved_path is strictly inside config.CORPUS_DIR."""
    try:
        corpus_root = os.path.realpath(os.path.abspath(config.CORPUS_DIR))
    except (OSError, ValueError):
        return False
    path_norm = os.path.normcase(resolved_path)
    root_norm = os.path.normcase(corpus_root)
    if path_norm == root_norm:
        return False
    try:
        return os.path.commonpath([path_norm, root_norm]) == root_norm
    except ValueError:
        return False


def _resolve_corpus_path(value: str) -> str | None:
    """Resolve a metadata path to a corpus path, or None if it is not inside.

    Absolute paths are normalized directly. Relative paths are tried against
    the project base, the corpus parent directory, and the working directory;
    bare filenames therefore never match corpus by name alone.
    """
    raw = value.strip()
    if not raw:
        return None
    candidates = []
    if os.path.isabs(raw):
        candidates.append(raw)
    else:
        bases = [
            config.BASE_DIR,
            os.path.dirname(os.path.abspath(config.CORPUS_DIR)),
            os.getcwd(),
        ]
        candidates.extend(os.path.join(base, raw) for base in bases)
    for candidate in candidates:
        try:
            resolved = os.path.realpath(os.path.abspath(candidate))
        except (OSError, ValueError):
            continue
        if _is_inside_corpus(resolved):
            return resolved

    # A bundled index built on another OS can carry that machine's absolute
    # paths (for example Windows paths running inside a Linux container).
    # Re-anchor only the suffix after the corpus directory name onto the
    # current corpus root, rejecting any traversal or mismatched location.
    try:
        corpus_root = os.path.realpath(os.path.abspath(config.CORPUS_DIR))
    except (OSError, ValueError):
        return None
    corpus_name = os.path.basename(corpus_root)
    if not corpus_name:
        return None

    drive, _ = ntpath.splitdrive(raw)
    if not drive:
        return None
    normalized = ntpath.normpath(raw).replace("\\", "/")
    parts = [part for part in normalized.split("/") if part and part != "."]
    corpus_indexes = [
        index
        for index, part in enumerate(parts[:-1])
        if part.casefold() == corpus_name.casefold()
    ]
    if not corpus_indexes:
        return None
    relative_parts = parts[corpus_indexes[-1] + 1 :]
    if not relative_parts or any(part == ".." for part in relative_parts):
        return None
    try:
        resolved = os.path.realpath(
            os.path.abspath(os.path.join(corpus_root, *relative_parts))
        )
    except (OSError, ValueError):
        return None
    return resolved if _is_inside_corpus(resolved) else None


def _is_bundled_corpus_record(metadata: dict) -> bool:
    """Return True only when path metadata confidently identifies a corpus file.

    A filename match alone is not sufficient: ``source``/``file_path`` must
    resolve strictly inside ``config.CORPUS_DIR``. Missing, malformed, or
    conflicting paths are treated as ambiguous and quarantined.

    Additionally, the resolved path must be an existing regular file,
    ideally with a .pdf extension. Nonexistent paths and existing non-PDF
    files must be quarantined.
    """
    candidates = []
    for key in ("source", "file_path"):
        value = metadata.get(key)
        if value is None:
            continue
        if not isinstance(value, str) or not value.strip():
            return False
        candidates.append(value.strip())

    if not candidates:
        return False

    resolved_paths = []
    for value in candidates:
        resolved = _resolve_corpus_path(value)
        if resolved is None:
            return False

        # Check if the resolved path exists and is a regular file
        if not os.path.isfile(resolved):
            return False

        # Check if it's a PDF file (case-insensitive)
        if not resolved.lower().endswith(".pdf"):
            # Not a PDF - quarantine
            return False

        resolved_paths.append(resolved)

    source_file = metadata.get("source_file")
    if source_file is not None:
        if not isinstance(source_file, str) or not source_file.strip():
            return False
        basename = os.path.basename(source_file.strip())
        if not any(
            os.path.normcase(os.path.basename(path)) == os.path.normcase(basename)
            for path in resolved_paths
        ):
            return False

    return True


def _migrate_legacy_chat_ids(records: list[dict], db_path: str | None = None) -> tuple[list[dict], bool]:
    """Migrate legacy records lacking chat_id metadata.

    For each record missing a chat_id metadata key:
    - If its original source/file_path lies inside CORPUS_DIR -> chat_id=None
    - Otherwise (including ambiguous/missing paths) -> chat_id=LEGACY_CHAT_ID

    Persists migrated records to chunks.jsonl after creating a one-time backup.
    If the original docstore exists and its backup cannot be created, raises
    before writing so chunks.jsonl stays unchanged.
    Returns (updated_records, changed).
    """
    changed = False

    for record in records:
        metadata = record.get("metadata", {})
        # Skip if chat_id already present
        if "chat_id" in metadata:
            continue

        if _is_bundled_corpus_record(metadata):
            metadata["chat_id"] = None
        else:
            metadata["chat_id"] = LEGACY_CHAT_ID

        record["metadata"] = metadata
        changed = True

    # Persist migrated records to chunks.jsonl, backing up the original once.
    if changed:
        path = docstore_path(db_path)
        backup_path = path + ".pre-scope.bak"
        if os.path.exists(path) and not os.path.exists(backup_path):
            # Let backup failures abort migration before the docstore is touched.
            shutil.copy2(path, backup_path)
        _write_records(records, path)

    return records, changed


def load_store(db_path: str | None = None) -> tuple[FAISS, list[dict]]:
    """Load FAISS and its docstore, repairing metadata in both directions."""
    path = db_path or config.DB_PATH
    vector_store = FAISS.load_local(
        path,
        get_embeddings(),
        allow_dangerous_deserialization=True,
    )
    records = load_docstore(path)
    if not records:
        records = _backfill_from_faiss(vector_store)
    elif not _records_have_chunk_ids(records):
        print(
            "Warning: docstore rows are missing chunk_id; "
            "rebuilding docstore from the index."
        )
        records = _backfill_from_faiss(vector_store)
    elif vector_store.index.ntotal != len(records):
        print(
            "Warning: FAISS vector count does not match docstore rows; "
            "rebuilding docstore from the index."
        )
        records = _backfill_from_faiss(vector_store)

    # Apply legacy migration before reconciling FAISS metadata.
    records, _ = _migrate_legacy_chat_ids(records, path)
    _reconcile_faiss_metadata(vector_store, records)
    return vector_store, records
