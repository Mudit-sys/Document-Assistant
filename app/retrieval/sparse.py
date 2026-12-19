"""Sparse BM25 retrieval over the chunk docstore."""

import re

from langchain_core.documents import Document
from rank_bm25 import BM25Okapi

from app import config
from app.retrieval.dense import ScoredDocument


def tokenize(text: str) -> list[str]:
    """Lowercase word tokenizer shared by index and query."""
    return re.findall(r"\w+", (text or "").lower())


def build_bm25(records: list[dict]) -> BM25Okapi | None:
    """Build a BM25 index from docstore records; None when empty."""
    if not records:
        return None
    corpus = [tokenize(record.get("page_content", "")) for record in records]
    if not any(corpus):
        return None
    return BM25Okapi(corpus)


def bm25_search(
    index: BM25Okapi | None,
    records: list[dict],
    query: str,
    k: int = config.RETRIEVAL_TOP_N,
    chat_id: str | None = None,
) -> list[ScoredDocument]:
    """Return the k highest-scoring BM25 documents, filtered by chat scope."""
    from app.retrieval.scope import is_chunk_visible

    if index is None or not records or k <= 0:
        return []

    query_tokens = tokenize(query)
    if not query_tokens or not any(token in index.idf for token in query_tokens):
        return []

    scores = index.get_scores(query_tokens)

    # First collect indices with scores, then filter by visibility
    scored_indices = list(range(len(scores)))
    scored_indices.sort(key=lambda i: scores[i], reverse=True)  # descending

    # Filter by chat scope (chat_id=None means global-only) and collect top k visible
    filtered = []
    for i in scored_indices:
        metadata = dict(records[i].get("metadata") or {})
        if is_chunk_visible(metadata, chat_id):
            filtered.append(i)
        if len(filtered) >= k:
            break

    return [
        {
            "document": Document(
                page_content=records[i].get("page_content", ""),
                metadata=dict(records[i].get("metadata") or {}),
            ),
            "score": float(scores[i]),
            "channel": "sparse",
            "rank": rank,
        }
        for rank, i in enumerate(filtered)
    ]