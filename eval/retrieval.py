"""Retrieval-only evaluation for the Document Assistant baseline index.

Reads ``eval/questions.jsonl`` and evaluates dense, sparse, hybrid and reranked
retrieval with direct retrieval primitives (no LLM calls, no reranker fallback
hiding exceptions). Per-question rankings/metrics and the aggregate summary are
written under ``eval/runs/``.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import statistics
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from app import config  # noqa: E402
from app.retrieval.dense import dense_search  # noqa: E402
from app.retrieval.hybrid import reciprocal_rank_fusion  # noqa: E402
from app.retrieval.rerank import rerank  # noqa: E402
from app.retrieval.sparse import bm25_search, build_bm25  # noqa: E402
from app.state import brain  # noqa: E402

CHAT_ID = "eval"
DENSE_K = 20
SPARSE_K = 20
HYBRID_TOP_N = 20
RERANK_TOP_K = 8
ALL_KS = (3, 8, 20)
METHODS = ("dense", "sparse", "hybrid", "reranked")
# Reranked retrieval intentionally returns only the top 8 candidates.
APPLICABLE_KS = {
    "dense": (3, 8, 20),
    "sparse": (3, 8, 20),
    "hybrid": (3, 8, 20),
    "reranked": (3, 8),
}


def _page_key(source, page):
    if source is None or page is None:
        return None
    name = os.path.basename(str(source).strip())
    if not name:
        return None
    value = str(page).strip()
    if value.isdigit():
        value = int(value)
    return (name.casefold(), value)


def _page_dict(key):
    return {"source_file": key[0], "page": key[1]}


def _parse_gold(raw_gold, records_by_id, question_id="?"):
    """Strictly normalize gold specs into a set of page keys.

    Supports ``[[file, page], ...]``, ``[{"source_file", "page"}, ...]``,
    chunk-id references, and ``{"pages": [...]}`` objects. Empty ``[]`` is
    valid (intended for unanswerable/smalltalk questions). Any unsupported or
    malformed entry raises ``ValueError`` naming the question.
    """
    pages = set()

    def fail(message):
        raise ValueError(f"question {question_id}: invalid gold: {message}")

    def coerce_source(source):
        if not isinstance(source, str) or not source.strip():
            fail(f"source must be a non-empty string, got {source!r}")
        return source.strip()

    def coerce_page(page):
        if isinstance(page, bool):
            fail(f"page must be a non-negative integer, got {page!r}")
        if isinstance(page, int):
            value = page
        elif isinstance(page, str) and page.strip().isdigit():
            value = int(page.strip())
        else:
            fail(f"page must be a non-negative integer, got {page!r}")
        if value < 0:
            fail(f"page must be non-negative, got {value!r}")
        return value

    def add(source, page):
        key = _page_key(coerce_source(source), coerce_page(page))
        pages.add(key)

    def add_item(item, parent_source=None):
        if isinstance(item, str):
            if item in records_by_id:
                metadata = records_by_id[item]
                add(metadata.get("source_file"), metadata.get("page"))
                return
            match = re.match(r"^(.*?)(?::|#)p?(?:age[=:]?)?(\d+)$", item, re.I)
            if match:
                add(match.group(1), match.group(2))
                return
            fail(f"unsupported string gold entry {item!r}")

        if isinstance(item, (list, tuple)):
            if not item:
                fail("empty list entry")
            if len(item) == 2 and not isinstance(item[0], (dict, list, tuple)):
                add(item[0], item[1])
                return
            for entry in item:
                add_item(entry, parent_source)
            return

        if isinstance(item, dict):
            raw_metadata = item.get("metadata")
            if raw_metadata is not None and not isinstance(raw_metadata, dict):
                fail(f"metadata must be an object, got {raw_metadata!r}")
            metadata = raw_metadata or {}
            chunk_id = item.get("chunk_id") or metadata.get("chunk_id")
            source = (
                item.get("source_file")
                or item.get("source")
                or item.get("file")
                or item.get("document")
                or metadata.get("source_file")
                or parent_source
            )
            if "pages" in item:
                page_list = item["pages"]
                if not isinstance(page_list, list) or not page_list:
                    fail(f"'pages' must be a non-empty list, got {page_list!r}")
                for page in page_list:
                    add(source, page)
                return
            if "page" in item:
                add(source, item["page"])
                return
            if chunk_id:
                if chunk_id not in records_by_id:
                    fail(f"unknown chunk_id {chunk_id!r}")
                resolved = records_by_id[chunk_id]
                add(resolved.get("source_file"), resolved.get("page"))
                return
            fail(f"unsupported object entry {item!r}")

        fail(f"unsupported entry {item!r}")

    if isinstance(raw_gold, list):
        if not raw_gold:
            return pages
        if (
            len(raw_gold) == 2
            and isinstance(raw_gold[0], str)
            and (isinstance(raw_gold[1], int) or str(raw_gold[1]).isdigit())
        ):
            add_item(raw_gold)
        else:
            for item in raw_gold:
                add_item(item)
    elif raw_gold is None:
        fail("missing gold field")
    else:
        add_item(raw_gold)
    return pages


def _result_page_key(item):
    metadata = item["document"].metadata or {}
    return _page_key(
        metadata.get("source_file") or metadata.get("source"),
        metadata.get("page"),
    )


def _result_page_keys(results):
    """Raw page key per retrieved chunk, preserving duplicate pages and ranks."""
    return [_result_page_key(item) for item in results]


def recall_at(ranked_pages, gold_pages, k):
    if not gold_pages:
        return None
    return len(set(ranked_pages[:k]) & set(gold_pages)) / len(set(gold_pages))


def reciprocal_rank(ranked_pages, gold_pages):
    if not gold_pages:
        return None
    gold = set(gold_pages)
    for rank, page in enumerate(ranked_pages, start=1):
        if page in gold:
            return 1.0 / rank
    return 0.0


def _self_check():
    ranked = [("a.pdf", 0), ("b.pdf", 1), ("c.pdf", 2), ("d.pdf", 3),
              ("e.pdf", 4), ("f.pdf", 5), ("g.pdf", 6), ("h.pdf", 7)]
    gold = {("c.pdf", 2), ("h.pdf", 7), ("z.pdf", 9)}
    assert recall_at(ranked, gold, 3) == 1 / 3
    assert recall_at(ranked, gold, 8) == 2 / 3
    assert recall_at(ranked, gold, 20) == 2 / 3
    assert reciprocal_rank(ranked, gold) == 1 / 3
    assert recall_at(ranked, set(), 3) is None
    assert reciprocal_rank(ranked, set()) is None
    assert recall_at([], gold, 3) == 0.0
    assert reciprocal_rank([], gold) == 0.0

    # Repeated pages before a gold page must consume raw rank slots and MRR
    # rank positions; deduplicating first would inflate both.
    repeated = [("a.pdf", 0), ("a.pdf", 0), ("b.pdf", 1), ("c.pdf", 2)]
    assert recall_at(repeated, {("c.pdf", 2)}, 3) == 0.0
    assert recall_at(repeated, {("c.pdf", 2)}, 4) == 1.0
    assert reciprocal_rank(repeated, {("c.pdf", 2)}) == 0.25
    twice_gold = [("a.pdf", 0), ("a.pdf", 0)]
    assert recall_at(twice_gold, {("a.pdf", 0), ("b.pdf", 1)}, 2) == 0.5

    assert _page_key("dir/File.PDF", "3") == ("file.pdf", 3)
    assert _parse_gold([["a.pdf", 1]], {}, "q") == {("a.pdf", 1)}
    assert _parse_gold(["a.pdf:1"], {}, "q") == {("a.pdf", 1)}
    assert _parse_gold({"source_file": "a.pdf", "page": 1}, {}, "q") == {
        ("a.pdf", 1)
    }
    assert _parse_gold(
        ["sha1:x"], {"sha1:x": {"source_file": "a.pdf", "page": 2}}, "q"
    ) == {("a.pdf", 2)}
    assert _parse_gold([], {}, "q") == set()
    bad_golds = [
        None,
        ["not-a-ref"],
        [["a.pdf"]],
        [["a.pdf", -1]],
        [["a.pdf", "x"]],
        [[None, 1]],
        [["", 1]],
        [{}],
        [{"page": 1}],
        [{"source_file": "a.pdf"}],
        [{"source_file": "a.pdf", "page": True}],
        [{"source_file": "a.pdf", "pages": []}],
        [{"chunk_id": "sha1:missing"}],
        ["sha1:missing"],
    ]
    for bad in bad_golds:
        try:
            _parse_gold(bad, {}, "q")
        except ValueError as exc:
            assert "question q" in str(exc)
        else:
            raise AssertionError(f"expected ValueError for malformed gold {bad!r}")


def _normalize_type(value):
    return re.sub(r"[\s-]+", "_", str(value or "unknown").strip().lower())


def _group_for(qtype):
    if qtype in {"unanswerable"}:
        return "unanswerable"
    if qtype in {"smalltalk", "small_talk"}:
        return "smalltalk"
    if "follow" in qtype:
        return "followup"
    return "main"


def _query_for(row):
    return str(row.get("retrieval_query") or row.get("question") or "").strip()


def _load_questions(path):
    questions = []
    with open(path, encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            row = json.loads(line)
            if not isinstance(row, dict):
                raise ValueError(f"{path}:{line_no}: expected JSON object")
            questions.append(row)
    return questions


def _timed(fn):
    started = time.perf_counter()
    value = fn()
    return value, (time.perf_counter() - started) * 1000.0


def _retrieve(query):
    """Run each strategy independently with direct retrieval primitives."""
    dense, dense_ms = _timed(
        lambda: dense_search(brain.vector_store, query, k=DENSE_K, chat_id=CHAT_ID)
    )
    sparse, sparse_ms = _timed(
        lambda: bm25_search(brain.bm25, brain.docstore, query, k=SPARSE_K, chat_id=CHAT_ID)
    )

    def hybrid_once():
        dense_items = dense_search(
            brain.vector_store, query, k=DENSE_K, chat_id=CHAT_ID
        )
        sparse_items = bm25_search(
            brain.bm25, brain.docstore, query, k=SPARSE_K, chat_id=CHAT_ID
        )
        return reciprocal_rank_fusion(dense_items, sparse_items, top_n=HYBRID_TOP_N)

    hybrid, hybrid_ms = _timed(hybrid_once)

    def reranked_once():
        # Full advanced retrieval path; direct rerank() call keeps exceptions visible.
        fused = hybrid_once()
        return rerank(query, fused, top_k=RERANK_TOP_K)

    reranked, reranked_ms = _timed(reranked_once)
    return (
        {"dense": dense, "sparse": sparse, "hybrid": hybrid, "reranked": reranked},
        {
            "dense": dense_ms,
            "sparse": sparse_ms,
            "hybrid": hybrid_ms,
            "reranked": reranked_ms,
        },
    )


def _ranking_payload(results):
    payload = []
    for item in results:
        metadata = item["document"].metadata or {}
        payload.append(
            {
                "rank": item.get("rank"),
                "chunk_id": metadata.get("chunk_id"),
                "source_file": metadata.get("source_file"),
                "page": metadata.get("page"),
                "score": item.get("score"),
            }
        )
    return payload


def _metrics_for(results, gold_pages):
    metrics = {}
    for method, items in results.items():
        page_keys = _result_page_keys(items)
        method_metrics = {}
        for k in ALL_KS:
            key = f"recall@{k}"
            method_metrics[key] = (
                recall_at(page_keys, gold_pages, k)
                if k in APPLICABLE_KS[method]
                else None
            )
        method_metrics["mrr"] = reciprocal_rank(page_keys, gold_pages)
        metrics[method] = method_metrics
    return metrics


def _mean(values):
    values = [value for value in values if value is not None]
    return sum(values) / len(values) if values else None


def _latency_stats(values):
    if not values:
        return None, None
    ordered = sorted(values)
    p95_index = max(0, math.ceil(0.95 * len(ordered)) - 1)
    return round(statistics.median(ordered), 2), round(ordered[p95_index], 2)


def _aggregate(rows):
    aggregate = {"n": len(rows), "n_scored": sum(1 for row in rows if row["gold_pages"])}
    for method in METHODS:
        entry = {}
        for k in ALL_KS:
            key = f"recall@{k}"
            value = _mean(row["metrics"][method].get(key) for row in rows)
            entry[key] = round(value, 4) if value is not None else None
        mrr = _mean(row["metrics"][method].get("mrr") for row in rows)
        entry["mrr"] = round(mrr, 4) if mrr is not None else None
        median_ms, p95_ms = _latency_stats(
            [row["latencies_ms"][method] for row in rows]
        )
        entry["median_latency_ms"] = median_ms
        entry["p95_latency_ms"] = p95_ms
        aggregate[method] = entry
    return aggregate


def _print_aggregate(title, aggregate):
    print(f"\n{title} (n={aggregate['n']}, scored={aggregate['n_scored']})")
    print(
        f"{'method':<9} {'R@3':>7} {'R@8':>7} {'R@20':>7} {'MRR':>7} "
        f"{'median_ms':>10} {'p95_ms':>9}"
    )

    def fmt(value, digits=4):
        return "-" if value is None else f"{value:.{digits}f}"

    for method in METHODS:
        entry = aggregate[method]
        print(
            f"{method:<9} {fmt(entry['recall@3']):>7} {fmt(entry['recall@8']):>7} "
            f"{fmt(entry['recall@20']):>7} {fmt(entry['mrr']):>7} "
            f"{fmt(entry['median_latency_ms'], 2):>10} {fmt(entry['p95_latency_ms'], 2):>9}"
        )


def _new_run_dir(out_dir, split, run_id):
    stamp = time.strftime("%Y%m%d-%H%M%S", time.gmtime())
    name = run_id or f"{stamp}-{split or 'all'}"
    candidate = out_dir / name
    suffix = 1
    while candidate.exists():
        candidate = out_dir / f"{name}-{suffix}"
        suffix += 1
    candidate.mkdir(parents=True)
    return candidate


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "index_pos",
        nargs="?",
        help="Index directory containing FAISS + chunks.jsonl (default: .eval/indexes/baseline).",
    )
    parser.add_argument("--index", dest="index_opt", help="Same as positional index argument.")
    parser.add_argument(
        "--questions",
        default=str(REPO_ROOT / "eval" / "questions.jsonl"),
        help="JSONL question file (default: eval/questions.jsonl).",
    )
    parser.add_argument(
        "--split",
        help="Optional split filter (for example dev or test).",
    )
    parser.add_argument(
        "--out-dir",
        default=str(REPO_ROOT / "eval" / "runs"),
        help="Directory for run outputs (default: eval/runs).",
    )
    parser.add_argument("--run-id", help="Optional run directory name.")
    parser.add_argument(
        "--self-check", action="store_true", help="Run metric self-check and exit."
    )
    args = parser.parse_args(argv)

    _self_check()
    if args.self_check:
        print("metric self-check passed")
        return 0

    questions_path = Path(args.questions)
    if not questions_path.is_file():
        print(f"Questions file not found: {questions_path}", file=sys.stderr)
        return 2
    questions = _load_questions(questions_path)
    if args.split:
        questions = [row for row in questions if str(row.get("split", "")) == args.split]
    if not questions:
        print("No questions selected.", file=sys.stderr)
        return 2

    index_path = Path(args.index_opt or args.index_pos or REPO_ROOT / ".eval/indexes/baseline")
    if not index_path.is_absolute():
        index_path = Path.cwd() / index_path
    index_path = index_path.resolve()

    # Must be set before brain.ensure_loaded().
    config.DB_PATH = str(index_path)
    brain.ensure_loaded()
    if brain.vector_store is None:
        print(
            f"Failed to load index at {index_path}: {brain.load_error}", file=sys.stderr
        )
        return 1

    brain.bm25 = build_bm25(brain.docstore)
    records_by_id = {
        record.get("chunk_id"): (record.get("metadata") or {})
        for record in brain.docstore
        if record.get("chunk_id")
    }

    # Warm up embeddings, BM25, fusion, and reranker without recording timings.
    warmup_query = _query_for(questions[0]) or "retrieval augmented generation"
    _retrieve(warmup_query)

    per_question = []
    for row in questions:
        qtype = _normalize_type(row.get("type"))
        group = _group_for(qtype)
        query = _query_for(row)
        if not query:
            raise ValueError(f"Question {row.get('id')!r} has no question/retrieval_query")
        gold_pages = _parse_gold(row.get("gold"), records_by_id, row.get("id"))
        if not gold_pages and group in {"main", "followup"}:
            raise ValueError(
                f"question {row.get('id')}: answerable type {qtype!r} has no gold pages"
            )
        results, latencies = _retrieve(query)
        metrics = _metrics_for(results, gold_pages)
        per_question.append(
            {
                "id": row.get("id"),
                "split": row.get("split"),
                "type": qtype,
                "group": group,
                "question": row.get("question"),
                "chat_history": row.get("chat_history", ""),
                "reference": row.get("reference"),
                "retrieval_query": row.get("retrieval_query"),
                "query_used": query,
                "gold_pages": [_page_dict(page) for page in sorted(gold_pages)],
                "rankings": {
                    method: _ranking_payload(items) for method, items in results.items()
                },
                "metrics": metrics,
                "latencies_ms": latencies,
            }
        )

    main_rows = [row for row in per_question if row["group"] == "main"]
    followup_rows = [row for row in per_question if row["group"] == "followup"]
    counts = {
        group: sum(1 for row in per_question if row["group"] == group)
        for group in ("main", "followup", "unanswerable", "smalltalk")
    }
    by_type = {}
    for qtype in sorted({row["type"] for row in main_rows}):
        by_type[qtype] = _aggregate([row for row in main_rows if row["type"] == qtype])

    summary = {
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "index": str(index_path),
        "questions": str(questions_path.resolve()),
        "split_filter": args.split,
        "questions_total": len(per_question),
        "group_counts": counts,
        "params": {
            "dense_k": DENSE_K,
            "sparse_k": SPARSE_K,
            "hybrid_top_n": HYBRID_TOP_N,
            "reranked_top_k": RERANK_TOP_K,
            "chat_id": CHAT_ID,
        },
        "overall": _aggregate(main_rows),
        "by_type": by_type,
        "followups": _aggregate(followup_rows),
    }

    run_dir = _new_run_dir(Path(args.out_dir), args.split, args.run_id)
    with open(run_dir / "per_question.jsonl", "w", encoding="utf-8") as handle:
        for row in per_question:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    with open(run_dir / "summary.json", "w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2, ensure_ascii=False)
        handle.write("\n")

    print(f"Split filter: {args.split or 'all'}; questions: {len(per_question)}; groups: {counts}")
    _print_aggregate("Main retrieval (excludes unanswerable/smalltalk/followups)", summary["overall"])
    for qtype, aggregate in by_type.items():
        _print_aggregate(f"Type: {qtype}", aggregate)
    _print_aggregate("Followups (separate)", summary["followups"])
    print(f"\nSaved run to: {run_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
