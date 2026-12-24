"""Final TEST-only retrieval comparison on the frozen baseline index.

Evaluates exactly two configurations once per TEST question:
1. Production: dense20 + sparse20 RRF top20 -> rerank top8.
2. Candidate: dense20 + sparse20 weighted RRF (dense 1, sparse 2)
   top20 -> rerank top8.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from app import config  # noqa: E402
from app.retrieval.sparse import build_bm25  # noqa: E402
from app.state import brain  # noqa: E402
from eval.retrieval import (  # noqa: E402
    _group_for,
    _load_questions,
    _normalize_type,
    _page_dict,
    _parse_gold,
    _query_for,
    recall_at,
    reciprocal_rank,
)
from eval.retrieval_experiments import (  # noqa: E402
    _aggregate,
    _cfg,
    _metrics_for,
    _ranking_payload,
    run_config,
)

PRODUCTION = "production_rrf_pool20_k8"
CANDIDATE = "candidate_weighted_d1_s2_pool20_k8"
CONFIGS = [
    _cfg(
        PRODUCTION,
        "hybrid",
        rerank=True,
        final_k=8,
        pool_n=20,
    ),
    _cfg(
        CANDIDATE,
        "weighted",
        rerank=True,
        final_k=8,
        pool_n=20,
        dense_weight=1.0,
        sparse_weight=2.0,
    ),
]
TYPE_ORDER = ("fact", "exact", "multi")


def _load_baseline(index_path: Path) -> None:
    config.DB_PATH = str(index_path)
    brain.reset()
    brain.ensure_loaded()
    if brain.vector_store is None:
        raise RuntimeError(
            f"Failed to load index at {index_path}: {brain.load_error}"
        )
    brain.bm25 = build_bm25(brain.docstore)
    if brain.bm25 is None:
        raise RuntimeError(f"Failed to build BM25 index at {index_path}")


def _outcome(candidate: float, production: float) -> str:
    if abs(candidate - production) <= 1e-12:
        return "tie"
    return "win" if candidate > production else "loss"


def _compare_rows(rows: list[dict]) -> dict:
    comparisons = {}
    for metric_key in ("recall@8", "mrr"):
        buckets = {"wins": [], "losses": [], "ties": []}
        for row in rows:
            candidate = row["configs"][CANDIDATE]["metrics"][metric_key]
            production = row["configs"][PRODUCTION]["metrics"][metric_key]
            outcome = _outcome(candidate, production)
            bucket = {"win": "wins", "loss": "losses", "tie": "ties"}[outcome]
            buckets[bucket].append(row["id"])
        comparisons[metric_key] = {
            "counts": {
                "wins": len(buckets["wins"]),
                "losses": len(buckets["losses"]),
                "ties": len(buckets["ties"]),
            },
            "win_ids": buckets["wins"],
            "loss_ids": buckets["losses"],
            "tie_ids": buckets["ties"],
        }
    return comparisons


def _attach_comparison(rows: list[dict]) -> None:
    for row in rows:
        comparisons = {}
        for metric_key in ("recall@8", "mrr"):
            candidate = row["configs"][CANDIDATE]["metrics"][metric_key]
            production = row["configs"][PRODUCTION]["metrics"][metric_key]
            comparisons[metric_key] = {
                "production": production,
                "candidate": candidate,
                "delta_candidate_minus_production": candidate - production,
                "outcome": _outcome(candidate, production),
            }
        row["comparison"] = comparisons


def _print_scope(title: str, overall: dict, by_type: dict) -> None:
    print(f"\n{title} (n={overall['n']}, scored={overall['n_scored']})")
    print(
        f"{'scope':<11} {'config':<34} {'R@3':>6} {'R@5':>6} "
        f"{'R@8':>6} {'MRR':>6} {'med_ms':>8} {'p95_ms':>8}"
    )

    def fmt(value, digits=4):
        return "-" if value is None else f"{value:.{digits}f}"

    scopes = [("overall", overall)]
    ordered_types = [t for t in TYPE_ORDER if t in by_type]
    ordered_types.extend(sorted(set(by_type) - set(ordered_types)))
    scopes.extend((qtype, by_type[qtype]) for qtype in ordered_types)
    for scope, aggregate in scopes:
        for cfg in CONFIGS:
            metrics = aggregate[cfg["name"]]
            print(
                f"{scope:<11} {cfg['name']:<34} "
                f"{fmt(metrics['recall@3']):>6} "
                f"{fmt(metrics['recall@5']):>6} "
                f"{fmt(metrics['recall@8']):>6} "
                f"{fmt(metrics['mrr']):>6} "
                f"{fmt(metrics['median_latency_ms'], 2):>8} "
                f"{fmt(metrics['p95_latency_ms'], 2):>8}"
            )


def _print_comparisons(comparisons: dict) -> None:
    print("\nPer-question candidate vs production (wins-losses-ties)")
    for scope, metrics in comparisons.items():
        for metric_key in ("recall@8", "mrr"):
            entry = metrics[metric_key]
            counts = entry["counts"]
            print(
                f"{scope:<9} {metric_key:<8} "
                f"{counts['wins']}-{counts['losses']}-{counts['ties']}  "
                f"wins={','.join(entry['win_ids']) or '-'}  "
                f"losses={','.join(entry['loss_ids']) or '-'}  "
                f"ties={','.join(entry['tie_ids']) or '-'}"
            )


def _self_check() -> None:
    assert _outcome(0.5, 0.5) == "tie"
    assert _outcome(0.6, 0.5) == "win"
    assert _outcome(0.4, 0.5) == "loss"
    assert len(CONFIGS) == 2
    assert {cfg["name"] for cfg in CONFIGS} == {PRODUCTION, CANDIDATE}
    ranked = [("a.pdf", 0), ("a.pdf", 0), ("b.pdf", 1)]
    assert recall_at(ranked, {("b.pdf", 1)}, 2) == 0.0
    assert recall_at(ranked, {("b.pdf", 1)}, 3) == 1.0
    assert reciprocal_rank(ranked, {("b.pdf", 1)}) == 1.0 / 3.0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--index",
        default=str(REPO_ROOT / ".eval" / "indexes" / "baseline"),
        help="Frozen baseline index directory.",
    )
    parser.add_argument(
        "--questions",
        default=str(REPO_ROOT / "eval" / "questions.jsonl"),
        help="Question JSONL (TEST main and followup rows only).",
    )
    parser.add_argument(
        "--out-dir",
        default=str(REPO_ROOT / "eval" / "runs" / "retrieval-experiments"),
        help="Ignored output directory for final_test.json/.jsonl.",
    )
    parser.add_argument(
        "--self-check", action="store_true", help="Run local checks and exit."
    )
    args = parser.parse_args(argv)

    _self_check()
    if args.self_check:
        print("final test retrieval self-check passed")
        return 0

    questions_path = Path(args.questions)
    rows = _load_questions(questions_path)
    selected = []
    for row in rows:
        if str(row.get("split", "")) != "test":
            continue
        qtype = _normalize_type(row.get("type"))
        group = _group_for(qtype)
        if group in {"main", "followup"}:
            selected.append((row, qtype, group))
    if not selected:
        print("No TEST main/followup questions found.", file=sys.stderr)
        return 2

    out_dir = Path(args.out_dir)
    final_json = out_dir / "final_test.json"
    final_jsonl = out_dir / "final_test.jsonl"
    if final_json.exists() or final_jsonl.exists():
        print(
            "final_test outputs already exist; refusing to rerun TEST.",
            file=sys.stderr,
        )
        return 2

    index_path = Path(args.index)
    _load_baseline(index_path)
    warmup_query = "retrieval augmented generation"
    for cfg in CONFIGS:
        run_config(cfg, warmup_query)

    records_by_id = {
        record.get("chunk_id"): (record.get("metadata") or {})
        for record in brain.docstore
        if record.get("chunk_id")
    }
    per_question = []
    for row, qtype, group in selected:
        query = _query_for(row)
        if not query:
            raise ValueError(f"Question {row.get('id')!r} has no query")
        gold_pages = _parse_gold(row.get("gold"), records_by_id, row.get("id"))
        if not gold_pages:
            raise ValueError(
                f"question {row.get('id')}: answerable type {qtype!r} "
                "has no gold pages"
            )
        config_results = {}
        for cfg in CONFIGS:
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
                "chat_history": row.get("chat_history", ""),
                "retrieval_query": row.get("retrieval_query"),
                "query_used": query,
                "gold_pages": [_page_dict(page) for page in sorted(gold_pages)],
                "configs": config_results,
            }
        )
    _attach_comparison(per_question)

    main_rows = [row for row in per_question if row["group"] == "main"]
    followup_rows = [row for row in per_question if row["group"] == "followup"]
    main_overall = _aggregate(main_rows, CONFIGS)
    main_types = {}
    for qtype in TYPE_ORDER:
        subset = [row for row in main_rows if row["type"] == qtype]
        if subset:
            main_types[qtype] = _aggregate(subset, CONFIGS)
    for qtype in sorted({row["type"] for row in main_rows} - set(main_types)):
        main_types[qtype] = _aggregate(
            [row for row in main_rows if row["type"] == qtype], CONFIGS
        )
    followup_overall = _aggregate(followup_rows, CONFIGS)
    followup_types = {"followup": followup_overall}

    summary = {
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "index": str(index_path),
        "questions": str(questions_path.resolve()),
        "split_filter": "test",
        "group_filter": ["main", "followup"],
        "questions_total": len(per_question),
        "question_ids": {
            "main": [row["id"] for row in main_rows],
            "followup": [row["id"] for row in followup_rows],
        },
        "params": {
            "candidate_k": 20,
            "hybrid_top_n": 20,
            "rerank_final_k": 8,
            "rrf_k": 60,
            "chat_id": "eval",
        },
        "configs": CONFIGS,
        "main": {
            "overall": main_overall,
            "by_type": main_types,
        },
        "followup": {
            "overall": followup_overall,
            "by_type": followup_types,
        },
        "comparison": {
            "main": _compare_rows(main_rows),
            "followup": _compare_rows(followup_rows),
            "all_evaluated": _compare_rows(per_question),
        },
    }

    out_dir.mkdir(parents=True, exist_ok=True)
    with open(final_jsonl, "w", encoding="utf-8") as handle:
        for row in per_question:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    with open(final_json, "w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2, ensure_ascii=False)
        handle.write("\n")

    print(
        f"TEST questions: {len(per_question)} "
        f"(main={len(main_rows)}, followups={len(followup_rows)}); "
        f"index: {index_path}"
    )
    _print_scope("Main answerable", main_overall, main_types)
    _print_scope("Followups", followup_overall, followup_types)
    _print_comparisons(summary["comparison"])
    print(f"\nSaved results to: {final_json} and {final_jsonl}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
