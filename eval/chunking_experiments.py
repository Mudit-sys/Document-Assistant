"""DEV-only chunk-size retrieval comparison over local indexes.

Evaluates chunk500 (500/100) and chunk1500 (1500/300) indexes through
``app.state.brain`` and compares them with the existing baseline (1000/200)
results from ``eval/retrieval_experiments.py``. Metric helpers are reused so
Recall@k and MRR keep raw page-key order before top-k filtering.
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

BASELINE_LABEL = "baseline_1000_200"
INDEX_SPECS = (
    ("chunk500_100", REPO_ROOT / ".eval" / "indexes" / "chunk500"),
    ("chunk1500_300", REPO_ROOT / ".eval" / "indexes" / "chunk1500"),
)
CONFIGS = [
    _cfg(
        "rerank_hybrid_pool20_k8",
        "hybrid",
        rerank=True,
        final_k=8,
        pool_n=20,
    ),
    _cfg("rerank_sparse_k8", "sparse", rerank=True, final_k=8),
    _cfg(
        "rerank_weighted_d1_s2_k8",
        "weighted",
        rerank=True,
        final_k=8,
        pool_n=20,
        dense_weight=1.0,
        sparse_weight=2.0,
    ),
]
TYPE_ORDER = ("fact", "exact", "multi")


def _load_index(index_path: Path) -> int:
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
    return len(brain.docstore)


def _evaluate_chunk_index(
    label: str, index_path: Path, questions: list[dict]
) -> tuple[dict, list[dict]]:
    chunk_count = _load_index(index_path)
    warmup_query = _query_for(questions[0]) or "retrieval augmented generation"
    for cfg in CONFIGS:
        run_config(cfg, warmup_query)

    records_by_id = {
        record.get("chunk_id"): (record.get("metadata") or {})
        for record in brain.docstore
        if record.get("chunk_id")
    }
    rows = []
    for question in questions:
        qtype = _normalize_type(question.get("type"))
        query = _query_for(question)
        if not query:
            raise ValueError(f"Question {question.get('id')!r} has no query")
        gold_pages = _parse_gold(
            question.get("gold"), records_by_id, question.get("id")
        )
        if not gold_pages:
            raise ValueError(
                f"question {question.get('id')}: answerable type {qtype!r} "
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
        rows.append(
            {
                "index": label,
                "id": question.get("id"),
                "split": question.get("split"),
                "type": qtype,
                "group": _group_for(qtype),
                "question": question.get("question"),
                "retrieval_query": question.get("retrieval_query"),
                "query_used": query,
                "gold_pages": [_page_dict(page) for page in sorted(gold_pages)],
                "configs": config_results,
            }
        )

    present_types = {row["type"] for row in rows}
    ordered_types = [t for t in TYPE_ORDER if t in present_types]
    ordered_types.extend(sorted(present_types - set(ordered_types)))
    result = {
        "label": label,
        "index": str(index_path),
        "chunk_count": chunk_count,
        "overall": _aggregate(rows, CONFIGS),
        "by_type": {
            qtype: _aggregate(
                [row for row in rows if row["type"] == qtype], CONFIGS
            )
            for qtype in ordered_types
        },
    }
    return result, rows


def _count_chunks(index_path: str | None) -> int | None:
    if not index_path:
        return None
    docstore = Path(index_path) / "chunks.jsonl"
    if not docstore.is_file():
        return None
    with open(docstore, encoding="utf-8") as handle:
        return sum(1 for line in handle if line.strip())


def _load_baseline_results(
    summary_path: Path, questions: list[dict]
) -> dict:
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    expected_ids = [row.get("id") for row in questions]
    if summary.get("question_ids") != expected_ids:
        raise ValueError(
            f"Baseline summary {summary_path} does not cover the same questions"
        )
    names = [cfg["name"] for cfg in CONFIGS]

    def subset(aggregate: dict) -> dict:
        missing = [name for name in names if name not in aggregate]
        if missing:
            raise ValueError(
                f"Baseline summary {summary_path} is missing configs: {missing}"
            )
        selected = {
            "n": aggregate["n"],
            "n_scored": aggregate["n_scored"],
        }
        for name in names:
            selected[name] = aggregate[name]
        return selected

    return {
        "label": BASELINE_LABEL,
        "index": summary.get("index"),
        "chunk_count": _count_chunks(summary.get("index")),
        "source_summary": str(summary_path),
        "overall": subset(summary["overall"]),
        "by_type": {
            qtype: subset(summary["by_type"][qtype])
            for qtype in TYPE_ORDER
            if qtype in summary.get("by_type", {})
        },
    }


def _print_table(
    title: str, indexes: dict[str, dict], scope: str
) -> None:
    def aggregate_for(entry: dict) -> dict:
        return entry["overall"] if scope == "overall" else entry["by_type"][scope]

    first = next(iter(indexes.values()))
    sample = aggregate_for(first)
    print(f"\n{title} (n={sample['n']}, scored={sample['n_scored']})")
    print(
        f"{'index':<18} {'config':<28} {'R@3':>6} {'R@5':>6} {'R@8':>6} "
        f"{'R@12':>6} {'R@20':>6} {'MRR':>6} {'med_ms':>8} {'p95_ms':>8}"
    )

    def fmt(value, digits=4):
        return "-" if value is None else f"{value:.{digits}f}"

    for label, entry in indexes.items():
        aggregate = aggregate_for(entry)
        for cfg in CONFIGS:
            name = cfg["name"]
            metrics = aggregate[name]
            print(
                f"{label:<18} {name:<28} "
                f"{fmt(metrics['recall@3']):>6} "
                f"{fmt(metrics['recall@5']):>6} "
                f"{fmt(metrics['recall@8']):>6} "
                f"{fmt(metrics['recall@12']):>6} "
                f"{fmt(metrics['recall@20']):>6} "
                f"{fmt(metrics['mrr']):>6} "
                f"{fmt(metrics['median_latency_ms'], 2):>8} "
                f"{fmt(metrics['p95_latency_ms'], 2):>8}"
            )


def _self_check() -> None:
    assert len({cfg["name"] for cfg in CONFIGS}) == len(CONFIGS)
    ranked = [("a.pdf", 0), ("a.pdf", 0), ("b.pdf", 1)]
    assert recall_at(ranked, {("b.pdf", 1)}, 2) == 0.0
    assert recall_at(ranked, {("b.pdf", 1)}, 3) == 1.0
    assert reciprocal_rank(ranked, {("b.pdf", 1)}) == 1.0 / 3.0
    metrics = _metrics_for([], {("a.pdf", 0)}, CONFIGS[0])
    assert metrics["recall@8"] == 0.0
    assert metrics["recall@12"] is None
    assert metrics["recall@20"] is None


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--questions",
        default=str(REPO_ROOT / "eval" / "questions.jsonl"),
        help="Question JSONL (only DEV main questions are evaluated).",
    )
    parser.add_argument(
        "--baseline-summary",
        default=str(
            REPO_ROOT
            / "eval"
            / "runs"
            / "retrieval-experiments"
            / "summary.json"
        ),
        help="Existing retrieval_experiments.py summary for the 1000/200 baseline.",
    )
    parser.add_argument(
        "--out-dir",
        default=str(
            REPO_ROOT / "eval" / "runs" / "retrieval-experiments"
        ),
        help="Ignored output directory for chunking results.",
    )
    parser.add_argument(
        "--self-check", action="store_true", help="Run local checks and exit."
    )
    args = parser.parse_args(argv)

    _self_check()
    if args.self_check:
        print("chunking experiment self-check passed")
        return 0

    questions_path = Path(args.questions)
    questions = [
        row
        for row in _load_questions(questions_path)
        if str(row.get("split", "")) == "dev"
        and _group_for(_normalize_type(row.get("type"))) == "main"
    ]
    if not questions:
        print("No DEV main questions found.", file=sys.stderr)
        return 2

    baseline_path = Path(args.baseline_summary)
    if not baseline_path.is_file():
        print(f"Baseline summary not found: {baseline_path}", file=sys.stderr)
        return 2
    baseline = _load_baseline_results(baseline_path, questions)

    indexes = {BASELINE_LABEL: baseline}
    per_question_rows = []
    for label, index_path in INDEX_SPECS:
        if not index_path.is_dir():
            print(f"Index directory not found: {index_path}", file=sys.stderr)
            return 2
        result, rows = _evaluate_chunk_index(label, index_path, questions)
        indexes[label] = result
        per_question_rows.extend(rows)

    summary = {
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "split_filter": "dev",
        "group_filter": "main",
        "questions_total": len(questions),
        "question_ids": [row.get("id") for row in questions],
        "params": {
            "candidate_k": 20,
            "rrf_k": 60,
            "cutoffs": [3, 5, 8, 12, 20],
            "chat_id": "eval",
            "final_k": 8,
        },
        "configs": CONFIGS,
        "baseline_source": str(baseline_path),
        "indexes": indexes,
    }

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(
        out_dir / "chunking_per_question.jsonl", "w", encoding="utf-8"
    ) as handle:
        for row in per_question_rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    with open(out_dir / "chunking_summary.json", "w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2, ensure_ascii=False)
        handle.write("\n")

    counts = ", ".join(
        f"{label}={entry.get('chunk_count')}"
        for label, entry in indexes.items()
    )
    print(
        f"DEV main questions: {len(questions)}; chunk counts: {counts}; "
        f"configs: {len(CONFIGS)}"
    )
    _print_table("Overall", indexes, "overall")
    for qtype in TYPE_ORDER:
        if all(qtype in entry["by_type"] for entry in indexes.values()):
            _print_table(f"Type: {qtype}", indexes, qtype)
    print(f"\nSaved results to: {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
