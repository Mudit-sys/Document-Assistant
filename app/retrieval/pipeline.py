"""Shared retrieval pipeline used by advanced and agentic modes."""

import time

from app import config
from app.retrieval.dense import ScoredDocument, dense_search
from app.retrieval.hybrid import reciprocal_rank_fusion
from app.retrieval.rerank import rerank
from app.retrieval.sparse import bm25_search, build_bm25
from app.state import brain


def _stage(step: str, started: float, decision: str, detail: dict) -> dict:
    return {
        "step": step,
        "decision": decision,
        "latency_ms": int((time.perf_counter() - started) * 1000),
        "detail": detail,
    }


def retrieve_candidates(
    query: str,
    *,
    trace: list[dict] | None = None,
    include_stages: bool = True,
    dense_k: int = config.RETRIEVAL_TOP_N,
    sparse_k: int = config.RETRIEVAL_TOP_N,
    rerank_k: int = config.RERANK_FINAL_K,
    chat_id: str | None = None,
) -> list[ScoredDocument]:
    """Run dense + BM25 + RRF + rerank and return scored documents.

    When ``trace`` is provided, stage entries are appended. With
    ``include_stages=False`` a single ``retrieve`` entry is appended instead,
    which keeps the agentic graph trace compact.
    """
    dense_started = time.perf_counter()
    dense = (
        dense_search(brain.vector_store, query, k=dense_k, chat_id=chat_id)
        if brain.vector_store is not None
        else []
    )

    sparse_started = time.perf_counter()
    sparse_error = None
    if brain.bm25 is None and brain.docstore:
        try:
            brain.bm25 = build_bm25(brain.docstore)
        except Exception as exc:
            brain.bm25 = None
            sparse_error = f"{type(exc).__name__}: {exc}"
    if brain.bm25 is not None:
        try:
            sparse = bm25_search(brain.bm25, brain.docstore, query, k=sparse_k, chat_id=chat_id)
        except Exception as exc:
            sparse = []
            sparse_error = f"{type(exc).__name__}: {exc}"
    else:
        sparse = []

    fused_started = time.perf_counter()
    fused = reciprocal_rank_fusion(
        dense,
        sparse,
        top_n=dense_k,
        dense_weight=config.DENSE_WEIGHT,
        sparse_weight=config.SPARSE_WEIGHT,
    )

    rerank_started = time.perf_counter()
    rerank_error = None
    try:
        reranked = rerank(query, fused, top_k=rerank_k)
        rerank_decision = f"{len(reranked)} kept"
    except Exception as exc:
        reranked = [
            {**item, "channel": "rrf_fallback", "rank": rank}
            for rank, item in enumerate(fused[:rerank_k])
        ]
        rerank_decision = f"fallback to fused ({type(exc).__name__})"
        rerank_error = f"{type(exc).__name__}: {exc}"

    if trace is not None:
        if include_stages:
            trace.append(
                _stage(
                    "dense",
                    dense_started,
                    f"{len(dense)} candidates",
                    {"k": dense_k},
                )
            )
            sparse_detail = {"k": sparse_k}
            if sparse_error:
                sparse_detail["error"] = sparse_error
            trace.append(
                _stage(
                    "sparse",
                    sparse_started,
                    f"{len(sparse)} candidates",
                    sparse_detail,
                )
            )
            trace.append(
                _stage("rrf", fused_started, f"{len(fused)} fused", {"k": 60})
            )
            rerank_detail = {"top_k": rerank_k}
            if rerank_error:
                rerank_detail["error"] = rerank_error
            trace.append(
                _stage(
                    "rerank", rerank_started, rerank_decision, rerank_detail
                )
            )
        else:
            detail = {
                "dense": len(dense),
                "sparse": len(sparse),
                "fused": len(fused),
                "candidates": len(reranked),
            }
            if sparse_error:
                detail["sparse_error"] = sparse_error
            if rerank_error:
                detail["rerank_error"] = rerank_error
            trace.append(
                _stage("retrieve", rerank_started, rerank_decision, detail)
            )

    return reranked