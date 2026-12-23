"""Answer-evaluation capture harness for the Document Assistant.

Runs direct pipeline calls (naive, advanced, advanced-top3, agentic) or a
no-retrieval baseline over ``eval/questions.jsonl`` with evaluation-safe
parameters, captures raw answers plus full context/citations/trace/usage, and
writes resumable JSONL rows under ignored ``eval/runs/``.

No LLM judging happens here; see ``eval/judge.py`` for judge request building,
verdict parsing and metric aggregation.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from eval import judge  # noqa: E402

from app import config  # noqa: E402
from app.llm import get_selected_model, get_selected_provider  # noqa: E402
from app.pipelines import advanced, naive  # noqa: E402
from app.pipelines.agentic import pipeline as agentic_pipeline  # noqa: E402
from app.pipelines.base import empty_result  # noqa: E402
from app.retrieval.dense import dense_search  # noqa: E402
from app.retrieval.rerank import rerank  # noqa: E402
from app.retrieval.sparse import build_bm25  # noqa: E402
from app.state import brain  # noqa: E402
from app.suggestions import split_raw_answer  # noqa: E402

CHAT_ID = "eval"
MODES = ("naive", "advanced", "advanced-top3", "agentic", "no-retrieval")
MARKER_PATTERN = re.compile(r"\[C(\d+)\]", re.IGNORECASE)

NO_RETRIEVAL_PROMPT = """You are a helpful assistant. Answer the question using your own knowledge.
If you do not know the answer, say that you do not know. Do not invent citations.

Chat History:
{chat_history}

Question:
{question}

Answer:"""


def _normalize_type(value) -> str:
    return re.sub(r"[\s-]+", "_", str(value or "unknown").strip().lower())


def _group_for(qtype: str) -> str:
    if qtype == "unanswerable":
        return "unanswerable"
    if qtype in {"smalltalk", "small_talk"}:
        return "smalltalk"
    if "follow" in qtype:
        return "followup"
    return "main"


def _page_key(source, page):
    import os

    if source is None or page is None:
        return None
    name = os.path.basename(str(source).strip())
    if not name:
        return None
    value = str(page).strip()
    if value.isdigit():
        value = int(value)
    return (name.casefold(), value)


def _normalized_gold(row: dict) -> list[dict]:
    """Strictly normalize gold page pairs for citation metrics."""
    question_id = row.get("id")
    raw_gold = row.get("gold")
    if raw_gold is None:
        raise ValueError(f"question {question_id}: missing gold field")
    if not isinstance(raw_gold, list):
        raise ValueError(f"question {question_id}: gold must be a list")
    pages = []
    seen = set()
    for item in raw_gold:
        if isinstance(item, (list, tuple)) and len(item) == 2:
            source, page = item
        elif isinstance(item, dict) and "source_file" in item and "page" in item:
            source, page = item["source_file"], item["page"]
        else:
            raise ValueError(
                f"question {question_id}: unsupported gold entry {item!r}"
            )
        if not isinstance(source, str) or not source.strip():
            raise ValueError(
                f"question {question_id}: invalid gold source {source!r}"
            )
        if isinstance(page, bool):
            raise ValueError(f"question {question_id}: invalid gold page {page!r}")
        if isinstance(page, int):
            page_value = page
        elif isinstance(page, str) and page.strip().isdigit():
            page_value = int(page.strip())
        else:
            raise ValueError(f"question {question_id}: invalid gold page {page!r}")
        if page_value < 0:
            raise ValueError(f"question {question_id}: invalid gold page {page_value!r}")
        key = _page_key(source, page_value)
        if key not in seen:
            seen.add(key)
            pages.append(
                {"source_file": source.strip(), "page": page_value}
            )
    return pages


def _load_questions(path: Path) -> list[dict]:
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


def _load_rows(path: Path) -> list[dict]:
    if not path.exists():
        return []
    rows = []
    with open(path, encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            row = json.loads(line)
            if not isinstance(row, dict):
                raise ValueError(f"{path}:{line_no}: expected JSON object")
            rows.append(row)
    return rows


def _completed_keys(rows: list[dict]) -> set[tuple]:
    return {
        (row.get("mode"), row.get("id"))
        for row in rows
        if row.get("completed") is True
    }


def parse_inline_markers(answer: str, context: list[dict]) -> tuple[list[int], list[dict], list[dict]]:
    """Resolve inline [C#] markers against captured context, never fallback citations."""
    markers = [int(match.group(1)) for match in MARKER_PATTERN.finditer(answer or "")]
    inline_citations = []
    invalid_markers = []
    seen = set()
    for index in markers:
        if index < 1 or index > len(context):
            invalid_markers.append(
                {"marker": f"[C{index}]", "index": index, "reason": "out_of_range"}
            )
            continue
        if index in seen:
            continue
        seen.add(index)
        document = context[index - 1]
        inline_citations.append(
            {
                "marker": f"[C{index}]",
                "index": index,
                "valid": True,
                "chunk_id": document.get("chunk_id", ""),
                "source_file": document.get("source_file"),
                "page": document.get("page"),
            }
        )
    return markers, inline_citations, invalid_markers


def _trace_entries(result: dict | None):
    if not result:
        return []
    trace = result.get("trace")
    return trace if isinstance(trace, list) else []


def detect_system_errors(result: dict | None = None, exc: Exception | None = None) -> list[str]:
    """Flag pipeline error/timeout/sparse_error/rerank_error conditions."""
    flags = set()
    if exc is not None:
        flags.add("error")
    for step in _trace_entries(result):
        if not isinstance(step, dict):
            continue
        name = str(step.get("step", "")).strip().lower()
        decision = str(step.get("decision", "")).strip().lower()
        detail = step.get("detail") if isinstance(step.get("detail"), dict) else {}
        if name == "timeout" or "timed out" in decision:
            flags.add("timeout")
        if name == "error":
            flags.add("error")
        if detail.get("sparse_error") or (name == "sparse" and detail.get("error")):
            flags.add("sparse_error")
        if detail.get("rerank_error") or (name == "rerank" and detail.get("error")):
            flags.add("rerank_error")
    return sorted(flags)


def collect_trace_errors(result: dict | None) -> list[str]:
    messages = []
    for step in _trace_entries(result):
        if not isinstance(step, dict):
            continue
        name = str(step.get("step", "")).strip().lower()
        decision = str(step.get("decision", "")).strip()
        detail = step.get("detail") if isinstance(step.get("detail"), dict) else {}
        if name in {"timeout", "error"}:
            messages.append(
                str(detail.get("error") or decision or name)
            )
        elif name in {"sparse", "rerank"} and detail.get("error"):
            messages.append(f"{name}: {detail['error']}")
        else:
            for key in ("sparse_error", "rerank_error"):
                if detail.get(key):
                    messages.append(f"{key}: {detail[key]}")
    unique = []
    for message in messages:
        if message not in unique:
            unique.append(message)
    return unique


def _run_no_retrieval(question: dict) -> dict:
    from langchain_core.output_parsers import StrOutputParser
    from langchain_core.prompts import PromptTemplate

    from app.llm import get_llm

    started = time.perf_counter()
    chain = PromptTemplate.from_template(NO_RETRIEVAL_PROMPT) | get_llm(
        temperature=0
    ) | StrOutputParser()
    raw_answer = chain.invoke(
        {
            "question": question.get("question", ""),
            "chat_history": question.get("chat_history", "") or "",
        }
    )
    answer, suggestions = split_raw_answer(raw_answer)
    latency_ms = int((time.perf_counter() - started) * 1000)
    result = empty_result(
        answer,
        suggestions=suggestions,
        citations=[],
        trace=[
            {
                "step": "generate",
                "decision": "no retrieval",
                "latency_ms": latency_ms,
                "detail": {"llm_calls": 1},
            }
        ],
        latency_ms=latency_ms,
        usage={"llm_calls": 1, "retries": 0},
    )
    result["captured_context"] = []
    return result


def run_pipeline(mode: str, question: dict) -> dict:
    """Call a pipeline directly with evaluation-only parameters and capture enabled."""
    if mode == "no-retrieval":
        return _run_no_retrieval(question)

    request = {
        "query": question.get("question", ""),
        "prompt_suffix": "",
        "chat_history": question.get("chat_history", "") or "",
        "language": "English",
        "mode": mode,
        "allow_web_fallback": False,
        "chat_id": CHAT_ID,
        "capture_context": True,
    }
    if mode == "naive":
        return naive.run(request)
    if mode == "advanced":
        return advanced.run(request)
    if mode == "advanced-top3":
        request["rerank_k"] = 3
        return advanced.run(request)
    if mode == "agentic":
        return agentic_pipeline.run(request)
    raise ValueError(f"Unsupported answer evaluation mode: {mode}")


def run_question(mode: str, question: dict, attempts: int = 1, runner=None):
    """Run one question, recording every attempt and wall latency."""
    runner = runner or run_pipeline
    overall_started = time.perf_counter()
    attempt_records = []
    result = None
    for attempt_no in range(1, max(1, int(attempts)) + 1):
        started = time.perf_counter()
        exc = None
        try:
            result = runner(mode, question)
        except Exception as error:  # captured as a system error for the row
            result = None
            exc = error
        wall_ms = (time.perf_counter() - started) * 1000.0
        flags = detect_system_errors(result, exc)
        error_message = None
        if exc is not None:
            error_message = f"{type(exc).__name__}: {exc}"
        else:
            trace_errors = collect_trace_errors(result)
            if trace_errors:
                error_message = "; ".join(trace_errors)
            elif "timeout" in flags:
                error_message = "timeout"
        attempt_records.append(
            {
                "attempt": attempt_no,
                "wall_latency_ms": round(wall_ms, 2),
                "pipeline_latency_ms": result.get("latency_ms") if result else None,
                "ok": result is not None,
                "error": error_message,
                "system_error_flags": flags,
            }
        )
        if result is not None:
            break
    total_wall_ms = (time.perf_counter() - overall_started) * 1000.0
    return result, attempt_records, total_wall_ms


def build_row(
    question: dict,
    mode: str,
    result: dict | None,
    attempt_records: list[dict],
    total_wall_ms: float,
    provider: str | None = None,
    model: str | None = None,
) -> dict:
    if result is not None and "captured_context" not in result:
        raise RuntimeError(
            "pipeline result is missing captured_context despite capture_context=True"
        )
    context = list(result.get("captured_context") or []) if result else []
    answer = result.get("answer", "") if result else ""
    markers, inline_citations, invalid_markers = parse_inline_markers(answer, context)
    qtype = _normalize_type(question.get("type"))
    flags = sorted(
        {
            flag
            for record in attempt_records
            for flag in (record.get("system_error_flags") or [])
        }
    )
    errors = []
    for record in attempt_records:
        error = record.get("error")
        if error and error not in errors:
            errors.append(error)

    return {
        "id": question.get("id"),
        "split": question.get("split"),
        "type": qtype,
        "group": _group_for(qtype),
        "question": question.get("question"),
        "chat_history": question.get("chat_history", ""),
        "reference": question.get("reference"),
        "gold": question.get("gold"),
        "gold_pages": _normalized_gold(question),
        "mode": mode,
        "completed": True,
        "provider": provider,
        "model": model,
        "answer": answer,
        "suggestions": result.get("suggestions", []) if result else [],
        "citations": result.get("citations", []) if result else [],
        "inline_markers": markers,
        "inline_citations": inline_citations,
        "invalid_markers": invalid_markers,
        "trace": result.get("trace", []) if result else [],
        "context": context,
        "usage": result.get("usage", {}) if result else {},
        "attempts": attempt_records,
        "errors": errors,
        "system_error_flags": flags,
        "system_error": bool(flags),
        "pipeline_latency_ms": result.get("latency_ms") if result else None,
        "attempt_wall_latencies_ms": [
            record.get("wall_latency_ms") for record in attempt_records
        ],
        "total_wall_latency_ms": round(total_wall_ms, 2),
    }


def _warmup_retrieval(needs_rerank: bool) -> None:
    dense = dense_search(
        brain.vector_store,
        "retrieval augmented generation",
        k=3,
        chat_id=CHAT_ID,
    )
    if needs_rerank and dense:
        try:
            rerank("retrieval augmented generation", dense, top_k=1)
        except Exception:
            # The real pipeline call records reranker failures as system errors.
            pass


def _parse_modes(values) -> list[str]:
    modes = []
    for value in values or []:
        for part in str(value).split(","):
            mode = part.strip()
            if not mode:
                continue
            if mode not in MODES:
                raise ValueError(
                    f"unknown mode {mode!r}; choose from {', '.join(MODES)}"
                )
            if mode not in modes:
                modes.append(mode)
    if not modes:
        raise ValueError("at least one mode is required")
    return modes


def _resolve_run_dir(out_dir: Path, run_id: str | None, split, modes) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    if run_id:
        name = Path(run_id).name
        if not name:
            raise ValueError("--run-id must not be empty")
        run_dir = out_dir / name
        run_dir.mkdir(parents=True, exist_ok=True)
        return run_dir
    stamp = time.strftime("%Y%m%d-%H%M%S", time.gmtime())
    base = f"{stamp}-{split or 'all'}-{'+'.join(modes)}"
    candidate = out_dir / base
    suffix = 1
    while candidate.exists():
        candidate = out_dir / f"{base}-{suffix}"
        suffix += 1
    candidate.mkdir(parents=True)
    return candidate


def _write_summary(path: Path, payload: dict) -> None:
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, ensure_ascii=False)
        handle.write("\n")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--mode",
        action="append",
        required=True,
        help=(
            "Pipeline mode(s): naive, advanced, advanced-top3, agentic, "
            "no-retrieval. Repeat or comma-separate."
        ),
    )
    parser.add_argument(
        "--questions",
        default=str(REPO_ROOT / "eval" / "questions.jsonl"),
        help="JSONL question file (default: eval/questions.jsonl).",
    )
    parser.add_argument("--split", help="Optional split filter (dev or test).")
    parser.add_argument(
        "--ids",
        help="Optional comma-separated question ids to run.",
    )
    parser.add_argument("--limit", type=int, help="Optional limit after filtering.")
    parser.add_argument(
        "--index",
        default=str(REPO_ROOT / ".eval" / "indexes" / "baseline"),
        help="Index directory containing FAISS + chunks.jsonl.",
    )
    parser.add_argument(
        "--out-dir",
        default=str(REPO_ROOT / "eval" / "runs" / "answers"),
        help="Directory for answer-evaluation run outputs.",
    )
    parser.add_argument(
        "--run-id",
        help="Run directory name; reusing an existing id resumes and skips completed rows.",
    )
    parser.add_argument(
        "--attempts",
        type=int,
        default=1,
        help="Maximum pipeline attempts per row when an invocation raises (default 1).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="List pending modes/questions without loading the index or calling LLMs.",
    )
    args = parser.parse_args(argv)

    try:
        modes = _parse_modes(args.mode)
    except ValueError as exc:
        parser.error(str(exc))

    questions_path = Path(args.questions)
    if not questions_path.is_file():
        print(f"Questions file not found: {questions_path}", file=sys.stderr)
        return 2
    questions = _load_questions(questions_path)
    if args.split:
        questions = [
            row for row in questions if str(row.get("split", "")) == args.split
        ]
    if args.ids:
        wanted = {
            item.strip() for item in args.ids.split(",") if item.strip()
        }
        questions = [row for row in questions if row.get("id") in wanted]
    if args.limit is not None:
        questions = questions[: max(0, args.limit)]
    if not questions:
        print("No questions selected.", file=sys.stderr)
        return 2
    for question in questions:
        _normalized_gold(question)

    run_dir = _resolve_run_dir(Path(args.out_dir), args.run_id, args.split, modes)
    rows_path = run_dir / "answers.jsonl"
    existing_rows = _load_rows(rows_path)
    completed = _completed_keys(existing_rows)
    pending = [
        (mode, question)
        for mode in modes
        for question in questions
        if (mode, question.get("id")) not in completed
    ]
    if args.dry_run:
        print(
            f"Dry run: {len(questions)} questions, modes={modes}, "
            f"pending={len(pending)}, completed={len(completed)}, run_dir={run_dir}"
        )
        return 0

    index_path = Path(args.index)
    if not index_path.is_absolute():
        index_path = (Path.cwd() / index_path).resolve()
    needs_index = any(mode != "no-retrieval" for mode, _ in pending)
    needs_rerank = any(
        mode in {"advanced", "advanced-top3", "agentic"} for mode, _ in pending
    )

    provider = get_selected_provider()
    model = get_selected_model()

    if pending and needs_index:
        config.DB_PATH = str(index_path)
        brain.ensure_loaded()
        if brain.vector_store is None:
            print(
                f"Failed to load index at {index_path}: {brain.load_error}",
                file=sys.stderr,
            )
            return 1
        brain.bm25 = build_bm25(brain.docstore)
        if needs_index:
            _warmup_retrieval(needs_rerank)

    skipped = sum(1 for mode in modes for question in questions if (mode, question.get("id")) in completed)
    if skipped:
        print(f"Resuming {run_dir}: skipping {skipped} completed row(s).")

    all_rows = list(existing_rows)
    for mode, question in pending:
        result, attempts, total_wall_ms = run_question(
            mode, question, attempts=args.attempts
        )
        row = build_row(
            question,
            mode,
            result,
            attempts,
            total_wall_ms,
            provider=provider,
            model=model,
        )
        with open(rows_path, "a", encoding="utf-8") as handle:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        all_rows.append(row)
        flags = ",".join(row["system_error_flags"]) or "ok"
        print(
            f"[{mode}] {row['id']} wall={row['total_wall_latency_ms']:.0f}ms "
            f"flags={flags} citations={len(row['inline_citations'])}",
            flush=True,
        )

    summary_path = run_dir / "summary.json"
    summary_payload = {
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "run_dir": str(run_dir),
        "questions": str(questions_path.resolve()),
        "split_filter": args.split,
        "modes": modes,
        "provider": provider,
        "model": model,
        "judge_config": judge.judge_metadata(judge.load_config()),
        "summary": judge.summarize_rows(all_rows)["modes"],
    }
    _write_summary(summary_path, summary_payload)

    print(
        f"\nSaved {len(all_rows)} row(s) to {rows_path} and summary to {summary_path}"
    )
    for mode, entry in sorted(summary_payload["summary"].items()):
        print(
            f"  {mode}: n={entry['n']} system_errors={entry['n_system_errors']} "
            f"refusal_accuracy={entry['refusal_accuracy']} "
            f"inline_citations={entry['mean_inline_citations']}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
