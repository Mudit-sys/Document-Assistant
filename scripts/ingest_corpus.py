"""Rebuild the bundled research-paper index from a PDF corpus."""

import argparse
import sys
from pathlib import Path

# Allow `python scripts/ingest_corpus.py` from the repo root.
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ingest import load_all_pdfs, chunk_documents
from vector_store import create_vector_store


def parse_args(argv=None) -> argparse.Namespace:
    """Parse command-line arguments for the corpus rebuild."""
    parser = argparse.ArgumentParser(
        description="Rebuild the FAISS index from a directory of PDFs."
    )
    parser.add_argument(
        "--corpus",
        default="research-papers",
        help="Directory containing the source PDFs (default: research-papers).",
    )
    parser.add_argument(
        "--db-path",
        default="faiss_index",
        help="Directory where the index and docstore are written (default: faiss_index).",
    )
    parser.add_argument(
        "--chunk-size",
        type=int,
        default=1000,
        help="Maximum characters per chunk (default: 1000).",
    )
    parser.add_argument(
        "--chunk-overlap",
        type=int,
        default=200,
        help="Characters of overlap between chunks (default: 200).",
    )
    return parser.parse_args(argv)


def main(argv=None) -> int:
    """Load, chunk, and embed the corpus. Returns a process exit code."""
    args = parse_args(argv)
    base = REPO_ROOT

    corpus = Path(args.corpus)
    if not corpus.is_absolute():
        corpus = base / corpus

    db_path = Path(args.db_path)
    if not db_path.is_absolute():
        db_path = base / db_path

    pages = load_all_pdfs(str(corpus))
    if not pages:
        print("No PDFs found.")
        return 1

    chunks = chunk_documents(
        pages,
        chunk_size=args.chunk_size,
        chunk_overlap=args.chunk_overlap,
    )
    create_vector_store(chunks, str(db_path))

    docstore = db_path / "chunks.jsonl"
    print("\n=== Rebuild complete ===")
    print(f"Pages loaded: {len(pages)}")
    print(f"Chunks indexed: {len(chunks)}")
    print(f"Docstore: {docstore}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
