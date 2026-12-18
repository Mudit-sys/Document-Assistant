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
    vector_store, query: str, k: int = config.RETRIEVAL_TOP_N
) -> list[ScoredDocument]:
    """Return the k nearest FAISS documents as scored documents."""
    if k <= 0:
        return []
    results = vector_store.similarity_search_with_score(query, k=k)
    return [
        {
            "document": document,
            "score": float(score),
            "channel": "dense",
            "rank": rank,
        }
        for rank, (document, score) in enumerate(results)
    ]