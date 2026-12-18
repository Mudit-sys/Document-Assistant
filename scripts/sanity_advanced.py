"""Sanity-check advanced retrieval without calling the LLM."""

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from app.ingestion.index import load_store
from app.retrieval.dense import dense_search
from app.retrieval.hybrid import reciprocal_rank_fusion
from app.retrieval.sparse import bm25_search, build_bm25
from app import config


def main() -> int:
    query = "What is retrieval-augmented generation?"
    vector_store, records = load_store()
    bm25 = build_bm25(records)

    dense = dense_search(vector_store, query, k=config.RETRIEVAL_TOP_N)
    sparse = bm25_search(bm25, records, query, k=config.RETRIEVAL_TOP_N)
    fused = reciprocal_rank_fusion(dense, sparse, top_n=config.RETRIEVAL_TOP_N)
    reranked = fused[: config.RERANK_FINAL_K]

    print(f"Query: {query}")
    print(
        f"dense={len(dense)} sparse={len(sparse)} "
        f"fused={len(fused)} reranked={len(reranked)}"
    )
    for item in reranked:
        metadata = item["document"].metadata
        print(
            f"  {item['rank']}: {metadata.get('chunk_id')} "
            f"{metadata.get('source_file')} p.{metadata.get('page')} "
            f"rrf={item['score']:.4f}"
        )
    return 0 if fused else 1


if __name__ == "__main__":
    raise SystemExit(main())