"""DEV-only retrieval experiments over the frozen baseline index.

Compares raw sparse/dense/hybrid rankings, weighted reciprocal rank fusion,
direct sparse/dense/hybrid reranking, candidate-pool sizes and final rerank k.
Metric functions are reused from ``eval/retrieval.py`` so Recall@k and MRR keep
raw page-key rank semantics (no dedupe before cutoff).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from app import config  # noqa: E402
from app.retrieval.dense import dense_search  # noqa: E402
from app.retrieval.hybrid import reciprocal_rank_fusion  # noqa: E402
from app.retrieval.rerank import rerank  # noqa: E402
from app.retrieval.sparse import bm25_search, build_bm25  # noqa: E402
from app.state import brain  # noqa: E402
from eval.retrieval import (  # noqa: E402
    _group_for,
    _latency_stats,
    _load_questions,
    _normalize_type,
    _page_dict,
    _parse_gold,
    _query_for,
    _result_page_keys,
    recall_at,
    reciprocal_rank,
)

CHAT_ID = "eval"
CANDIDATE_K = 20
RRF_K = 60
CUTOFFS = (3, 5, 8, 12, 20)
TYPE_ORDER = ("fact", "exact", "multi")


def _doc_key(item: dict) -> str:
    document = item["document"]
    metadata = document.metadata or {}
    chunk_id = metadata.get("chunk_id")
    if chunk_id:
        return str(chunk_id)
    return "|".join(
        [
            str(metadata.get("source_file", "")),
            str(metadata.get("page", "")),
            document.page_content,
        ]
    )


def weighted_rrf(
    dense: list[dict],
    sparse: list[dict],
    *,
    dense_weight: float = 1.0,
    sparse_weight: float = 1.0,
    k: int = RRF_K,
    top_n: int = CANDIDATE_K,
) -> list[dict]:
    """Weighted reciprocal rank fusion matching the app's dedupe/tie rules."""
    scores: dict[str, float] = {}
    documents: dict[str, object] = {}
    for channel, weight in ((dense, dense_weight), (sparse, sparse_weight)):
        seen = set()
        for item in sorted(channel, key=lambda entry: entry["rank"]):
            key = _doc_key(item)
            if key in seen:
                continue
            seen.add(key)
            scores[key] = scores.get(key, 0.0) + float(weight) / (
                k + item["rank"] + 1
            )
            documents.setdefault(key, item["document"])
    return [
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


def _cfg(
    name: str,
    source: str,
    *,
    rerank: bool = False,
    final_k: int = 20,
    pool_n: int = CANDIDATE_K,
    dense_weight: float = 1.0,
    sparse_weight: float = 1.0,
) -> dict:
    return {
        "name": name,
        "source": source,
        "rerank": rerank,
        "final_k": final_k,
        "pool_n": pool_n,
        "dense_weight": dense_weight,
        "sparse_weight": sparse_weight,
    }


def experiment_configs() -> list[dict]:
    configs = [
        _cfg("dense_top20", "dense"),
        _cfg("sparse_top20", "sparse"),
        _cfg("hybrid_top20", "hybrid"),
        _cfg(
            "weighted_rrf_d1_s2_top20",
            "weighted",
            dense_weight=1.0,
            sparse_weight=2.0,
        ),
        _cfg(
            "weighted_rrf_d1_s3_top20",
            "weighted",
            dense_weight=1.0,
            sparse_weight=3.0,
        ),
    ]
    for k in (5, 8, 12):
        configs.append(_cfg(f"rerank_sparse_k{k}", "sparse", rerank=True, final_k=k))
    for k in (5, 8, 12):
        configs.append(_cfg(f"rerank_dense_k{k}", "dense", rerank=True, final_k=k))
    for k in (5, 8, 12):
        configs.append(
            _cfg(
                f"rerank_hybrid_pool20_k{k}",
                "hybrid",
                rerank=True,
                final_k=k,
                pool_n=20,
            )
        )
    configs.append(
        _cfg(
            "rerank_hybrid_pool10_k8",
            "hybrid",
            rerank=True,
            final_k=8,
            pool_n=10,
        )
    )
    for k in (5, 8, 12):
        configs.append(
            _cfg(
                f"rerank_weighted_d1_s2_k{k}",
                "weighted",
                rerank=True,
                final_k=k,
                pool_n=20,
                dense_weight=1.0,
                sparse_weight=2.0,
            )
        )
    for k in (5, 8, 12):
        configs.append(
            _cfg(
                f"rerank_weighted_d1_s3_k{k}",
                "weighted",
                rerank=True,
                final_k=k,
                pool_n=20,
                dense_weight=1.0,
                sparse_weight=3.0,
            )
        )
    return configs


def run_config(cfg: dict, query: str) -> list[dict]:
    source = cfg["source"]
    if source == "dense":
        items = dense_search(
            brain.vector_store, query, k=CANDIDATE_K, chat_id=CHAT_ID
        )
        return rerank(query, items, top_k=cfg["final_k"]) if cfg["rerank"] else items
    if source == "sparse":
        items = bm25_search(
            brain.bm25, brain.docstore, query, k=CANDIDATE_K, chat_id=CHAT_ID
        )
        return rerank(query, items, top_k=cfg["final_k"]) if cfg["rerank"] else items

    dense_items = dense_search(
        brain.vector_store, query, k=CANDIDATE_K, chat_id=CHAT_ID
    )
    sparse_items = bm25_search(
        brain.bm25, brain.docstore, query, k=CANDIDATE_K, chat_id=CHAT_ID
    )
    if source == "hybrid":
        fused = reciprocal_rank_fusion(
            dense_items, sparse_items, top_n=cfg["pool_n"]
        )
    elif source == "weighted":
        fused = weighted_rrf(
            dense_items,
            sparse_items,
            dense_weight=cfg["dense_weight"],
            sparse_weight=cfg["sparse_weight"],
            top_n=cfg["pool_n"],
        )
    else:
        raise ValueError(f"unknown source for {cfg['name']!r}: {source!r}")
    return rerank(query, fused, top_k=cfg["final_k"]) if cfg["rerank"] else fused


def _metrics_for(results: list[dict], gold_pages: set, cfg: dict) -> dict:
    page_keys = _result_page_keys(results)
    max_cutoff = cfg["final_k"]
    metrics = {}
    for k in CUTOFFS:
        metrics[f"recall@{k}"] = (
            recall_at(page_keys, gold_pages, k) if k <= max_cutoff else None
        )
    metrics["mrr"] = reciprocal_rank(page_keys, gold_pages)
    return metrics


def _ranking_payload(results: list[dict]) -> list[dict]:
    payload = []
    for rank, item in enumerate(results, start=1):
        metadata = item["document"].metadata or {}
        payload.append(
            {
                "rank": rank,
                "chunk_id": metadata.get("chunk_id"),
                "source_file": metadata.get("source_file"),
                "page": metadata.get("page"),
                "score": item.get("score"),
            }
        )
    return payload


def _mean(values):
    values = [value for value in values if value is not None]
    return sum(values) / len(values) if values else None


def _aggregate(rows: list[dict], configs: list[dict]) -> dict:
    aggregate = {
        "n": len(rows),
        "n_scored": sum(1 for row in rows if row["gold_pages"]),
    }
    for cfg in configs:
        name = cfg["name"]
        entry = {
            "source": cfg["source"],
            "rerank": cfg["rerank"],
            "final_k": cfg["final_k"],
            "pool_n": cfg["pool_n"],
            "dense_weight": cfg["dense_weight"],
            "sparse_weight": cfg["sparse_weight"],
        }
        for k in CUTOFFS:
            value = _mean(
                row["configs"][name]["metrics"].get(f"recall@{k}") for row in rows
            )
            entry[f"recall@{k}"] = round(value, 4) if value is not None else None
        mrr = _mean(row["configs"][name]["metrics"].get("mrr") for row in rows)
        entry["mrr"] = round(mrr, 4) if mrr is not None else None
        median_ms, p95_ms = _latency_stats(
            [row["configs"][name]["latency_ms"] for row in rows]
        )
        entry["median_latency_ms"] = median_ms
        entry["p95_latency_ms"] = p95_ms
        aggregate[name] = entry
    return aggregate


def _print_aggregate(title: str, aggregate: dict, configs: list[dict]) -> None:
    print(f"\n{title} (n={aggregate['n']}, scored={aggregate['n_scored']})")
    print(
        f"{'config':<29} {'R@3':>6} {'R@5':>6} {'R@8':>6} {'R@12':>6} "
        f"{'R@20':>6} {'MRR':>6} {'med_ms':>8} {'p95_ms':>8}"
    )

    def fmt(value, digits=4):
        return "-" if value is None else f"{value:.{digits}f}"

    for cfg in configs:
        entry = aggregate[cfg["name"]]
        print(
            f"{cfg['name']:<29} {fmt(entry['recall@3']):>6} "
            f"{fmt(entry['recall@5']):>6} {fmt(entry['recall@8']):>6} "
            f"{fmt(entry['recall@12']):>6} {fmt(entry['recall@20']):>6} "
            f"{fmt(entry['mrr']):>6} "
            f"{fmt(entry['median_latency_ms'], 2):>8} "
            f"{fmt(entry['p95_latency_ms'], 2):>8}"
        )


def _self_check() -> None:
    # Corrected metric semantics: repeated pages consume raw rank slots.
    ranked = [("a.pdf", 0), ("a.pdf", 0), ("b.pdf", 1)]
    assert recall_at(ranked, {("b.pdf", 1)}, 2) == 0.0
    assert recall_at(ranked, {("b.pdf", 1)}, 3) == 1.0
    assert reciprocal_rank(ranked, {("b.pdf", 1)}) == 1.0 / 3.0

    def item(chunk_id: str, rank: int) -> dict:
        document = SimpleNamespace(
            page_content=chunk_id,
            metadata={
                "chunk_id": chunk_id,
                "source_file": f"{chunk_id}.pdf",
                "page": 0,
            },
        )
        return {
            "document": document,
            "score": 0.0,
            "channel": "test",
            "rank": rank,
        }

    dense = [item("a", 0), item("b", 1)]
    sparse = [item("b", 0), item("a", 1)]
    fused = weighted_rrf(dense, sparse, dense_weight=1.0, sparse_weight=2.0)
    assert [entry["document"].metadata["chunk_id"] for entry in fused] == ["b", "a"]
    tied = weighted_rrf(dense, sparse, dense_weight=1.0, sparse_weight=1.0)
    assert [entry["document"].metadata["chunk_id"] for entry in tied] == ["a", "b"]


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--index",
        default=str(REPO_ROOT / ".eval" / "indexes" / "baseline"),
        help="Index directory containing FAISS + chunks.jsonl.",
    )
    parser.add_argument(
        "--questions",
        default=str(REPO_ROOT / "eval" / "questions.jsonl"),
        help="Question JSONL (only DEV main questions are evaluated).",
    )
    parser.add_argument(
        "--out-dir",
        default=str(REPO_ROOT / "eval" / "runs" / "retrieval-experiments"),
        help="Ignored output directory for summary.json and per_question.jsonl.",
    )
    parser.add_argument(
        "--self-check", action="store_true", help="Run local checks and exit."
    )
    args = parser.parse_args(argv)

    _self_check()
    if args.self_check:
        print("experiment self-check passed")
        return 0

    questions_path = Path(args.questions)
    if not questions_path.is_file():
        print(f"Questions file not found: {questions_path}", file=sys.stderr)
        return 2
    questions = [
        row
        for row in _load_questions(questions_path)
        if str(row.get("split", "")) == "dev"
        and _group_for(_normalize_type(row.get("type"))) == "main"
    ]
    if not questions:
        print("No DEV main questions found.", file=sys.stderr)
        return 2

    index_path = Path(args.index)
    if not index_path.is_absolute():
        index_path = (Path.cwd() / index_path).resolve()
    else:
        index_path = index_path.resolve()

    config.DB_PATH = str(index_path)
    brain.ensure_loaded()
    if brain.vector_store is None:
        print(
            f"Failed to load index at {index_path}: {brain.load_error}",
            file=sys.stderr,
        )
        return 1
    brain.bm25 = build_bm25(brain.docstore)
    records_by_id = {
        record.get("chunk_id"): (record.get("metadata") or {})
        for record in brain.docstore
        if record.get("chunk_id")
    }

    configs = experiment_configs()
    warmup_query = _query_for(questions[0]) or "retrieval augmented generation"
    warm_dense = dense_search(
        brain.vector_store, warmup_query, k=CANDIDATE_K, chat_id=CHAT_ID
    )
    warm_sparse = bm25_search(
        brain.bm25, brain.docstore, warmup_query, k=CANDIDATE_K, chat_id=CHAT_ID
    )
    warm_fused = reciprocal_rank_fusion(
        warm_dense, warm_sparse, top_n=CANDIDATE_K
    )
    weighted_rrf(
        warm_dense,
        warm_sparse,
        dense_weight=1.0,
        sparse_weight=2.0,
        top_n=CANDIDATE_K,
    )
    rerank(warmup_query, warm_fused, top_k=8)

    per_question = []
    for row in questions:
        qtype = _normalize_type(row.get("type"))
        group = _group_for(qtype)
        query = _query_for(row)
        if not query:
            raise ValueError(f"Question {row.get('id')!r} has no question/retrieval_query")
        gold_pages = _parse_gold(row.get("gold"), records_by_id, row.get("id"))
        if not gold_pages:
            raise ValueError(
                f"question {row.get('id')}: answerable type {qtype!r} has no gold pages"
            )
        config_results = {}
        for cfg in configs:
            started = time.perf_counter()
            results = run_config(cfg, query)
            latency_ms = (time.perf_counter() - started) * 1000.0
            config_results[cfg["name"]] = {
                "metrics": _metrics_for(results, gold_pages, cfg),
                "latency_ms": latency_ms,
                "ranking": _ranking_payload(results),
            }
        per_question.append(
            {
                "id": row.get("id"),
                "split": row.get("split"),
                "type": qtype,
                "group": group,
                "question": row.get("question"),
                "retrieval_query": row.get("retrieval_query"),
                "query_used": query,
                "gold_pages": [_page_dict(page) for page in sorted(gold_pages)],
                "configs": config_results,
            }
        )

    by_type = {}
    present_types = {row["type"] for row in per_question}
    ordered_types = [qtype for qtype in TYPE_ORDER if qtype in present_types]
    ordered_types.extend(sorted(present_types - set(ordered_types)))
    for qtype in ordered_types:
        by_type[qtype] = _aggregate(
            [row for row in per_question if row["type"] == qtype], configs
        )

    summary = {
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "index": str(index_path),
        "questions": str(questions_path.resolve()),
        "split_filter": "dev",
        "group_filter": "main",
        "questions_total": len(per_question),
        "question_ids": [row["id"] for row in per_question],
        "params": {
            "candidate_k": CANDIDATE_K,
            "rrf_k": RRF_K,
            "cutoffs": list(CUTOFFS),
            "chat_id": CHAT_ID,
        },
        "configs": configs,
        "overall": _aggregate(per_question, configs),
        "by_type": by_type,
    }

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "per_question.jsonl", "w", encoding="utf-8") as handle:
        for row in per_question:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    with open(out_dir / "summary.json", "w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2, ensure_ascii=False)
        handle.write("\n")

    print(
        f"DEV main questions: {len(per_question)}; configs: {len(configs)}; "
        f"index: {index_path}"
    )
    _print_aggregate("Overall", summary["overall"], configs)
    for qtype in ordered_types:
        _print_aggregate(f"Type: {qtype}", by_type[qtype], configs)
    print(f"\nSaved results to: {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
