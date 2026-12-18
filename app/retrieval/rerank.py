"""Cross-encoder reranking."""

from app import config
from app.llm import get_reranker
from app.retrieval.dense import ScoredDocument


def rerank(
    query: str,
    candidates: list[ScoredDocument],
    top_k: int = config.RERANK_FINAL_K,
) -> list[ScoredDocument]:
    """Rerank candidates with the cross-encoder and keep top_k."""
    if not candidates or top_k <= 0:
        return []

    reranker = get_reranker()
    pairs = [(query, candidate["document"].page_content) for candidate in candidates]
    scores = reranker.predict(pairs)
    order = sorted(
        range(len(candidates)), key=lambda i: float(scores[i]), reverse=True
    )[:top_k]
    return [
        {
            "document": candidates[i]["document"],
            "score": float(scores[i]),
            "channel": "reranked",
            "rank": rank,
        }
        for rank, i in enumerate(order)
    ]