"""Reciprocal rank fusion of dense and sparse retrieval."""

from app import config
from app.retrieval.dense import ScoredDocument


def _doc_key(item: ScoredDocument) -> str:
    document = item["document"]
    chunk_id = document.metadata.get("chunk_id")
    if chunk_id:
        return str(chunk_id)
    return "|".join(
        [
            str(document.metadata.get("source_file", "")),
            str(document.metadata.get("page", "")),
            document.page_content,
        ]
    )


def reciprocal_rank_fusion(
    dense: list[ScoredDocument],
    sparse: list[ScoredDocument],
    k: int = 60,
    top_n: int = config.RETRIEVAL_TOP_N,
) -> list[ScoredDocument]:
    """Fuse dense and sparse rankings with reciprocal rank fusion."""
    scores: dict[str, float] = {}
    documents: dict[str, object] = {}

    for channel in (dense, sparse):
        seen = set()
        for item in sorted(channel, key=lambda entry: entry["rank"]):
            key = _doc_key(item)
            if key in seen:
                continue
            seen.add(key)
            scores[key] = scores.get(key, 0.0) + 1.0 / (k + item["rank"] + 1)
            documents.setdefault(key, item["document"])

    fused = [
        {
            "document": documents[key],
            "score": score,
            "channel": "hybrid",
            "rank": rank,
        }
        for rank, (key, score) in enumerate(
            sorted(scores.items(), key=lambda pair: (-pair[1], pair[0]))[:top_n]
        )
    ]
    return fused