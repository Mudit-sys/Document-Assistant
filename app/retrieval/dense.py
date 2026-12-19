"""Dense FAISS retrieval."""

from typing import TypedDict

from langchain_core.documents import Document

from app import config


class ScoredDocument(TypedDict):
    document: Document
    score: float
    channel: str
    rank: int


def dense_search(
    vector_store, query: str, k: int = config.RETRIEVAL_TOP_N, chat_id: str | None = None
) -> list[ScoredDocument]:
    """Return the k nearest FAISS documents as scored documents, filtered by chat scope."""
    from app.retrieval.scope import is_chunk_visible

    if k <= 0:
        return []

    max_available = None
    index = getattr(vector_store, "index", None)
    ntotal = getattr(index, "ntotal", None)
    if isinstance(ntotal, int) and ntotal > 0:
        max_available = ntotal

    fetch_k = k
    previous_raw_count = -1
    filtered_results = []
    while True:
        request_k = fetch_k
        if max_available is not None:
            request_k = min(fetch_k, max_available)
        results = vector_store.similarity_search_with_score(query, k=request_k)
        raw_count = len(results)

        # Filter by chat scope unconditionally (chat_id=None means global-only).
        filtered_results = [
            (document, score)
            for document, score in results
            if is_chunk_visible(document.metadata or {}, chat_id)
        ]
        if (
            len(filtered_results) >= k
            or raw_count < request_k
            or raw_count <= previous_raw_count
            or (max_available is not None and request_k >= max_available)
        ):
            break
        previous_raw_count = raw_count
        fetch_k *= 2

    filtered_results = filtered_results[:k]

    return [
        {
            "document": document,
            "score": float(score),
            "channel": "dense",
            "rank": rank,
        }
        for rank, (document, score) in enumerate(filtered_results)
    ]