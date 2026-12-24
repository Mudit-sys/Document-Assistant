"""Run the configured LLM judge over captured answer rows.

The runner is resumable at row granularity: records already present in
``judge_records.jsonl`` are validated against the configured judge metadata and
skipped, and each new verdict is flushed before moving to the next row.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from app.llm import get_llm  # noqa: E402
from eval.judge import (  # noqa: E402
    build_judge_request,
    judge_metadata,
    load_config,
    make_judge_record,
    parse_judge_response,
    summarize_rows,
    validate_judge_records,
)

DEFAULT_RUN_DIR = REPO_ROOT / "eval" / "runs" / "answers" / "answers-dev-gptoss"
JUDGE_MODEL = "openai/gpt-oss-20b"
JUDGE_PROMPT_VERSION = "answer-judge-v1-gpt-oss-20b"
# gpt-oss-20b spends completion tokens on hidden reasoning; 500 tokens can end
# before the JSON verdict is emitted.
JUDGE_MAX_TOKENS = 3072
MAX_ATTEMPTS = 5
_RETRY_AFTER = re.compile(r"try again in\s+([0-9.]+)\s*(ms|s|m|h)?", re.I)


class JudgeResponseError(RuntimeError):
    """A response that cannot be fixed by retrying the same request."""


def judge_config() -> dict:
    config = load_config()
    config["model"] = JUDGE_MODEL
    config["max_tokens"] = JUDGE_MAX_TOKENS
    config["prompt_version"] = JUDGE_PROMPT_VERSION
    return config


def _retry_delay(exc: Exception, attempt: int) -> float | None:
    match = _RETRY_AFTER.search(str(exc))
    if match:
        value = float(match.group(1))
        unit = (match.group(2) or "s").lower()
        if unit == "ms":
            seconds = value / 1000.0
        elif unit == "m":
            seconds = value * 60.0
        elif unit == "h":
            seconds = value * 3600.0
        else:
            seconds = value
        if seconds > 120.0:
            return None
        return max(1.0, seconds + 0.25)
    return min(2.0**attempt, 60.0)


def _load_existing_records(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def run_judge(
    run_dir: Path = DEFAULT_RUN_DIR,
    config: dict | None = None,
    llm=None,
) -> dict:
    run_dir = Path(run_dir)
    rows_path = run_dir / "answers.jsonl"
    out_path = run_dir / "judge_records.jsonl"
    config = config or judge_config()
    rows = [
        json.loads(line)
        for line in rows_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    existing = _load_existing_records(out_path)
    if existing:
        validate_judge_records(existing, judge_metadata(config))
    completed = {
        f"{record.get('mode')}:{record.get('id')}" for record in existing
    }
    pending = [
        row
        for row in rows
        if f"{row.get('mode')}:{row.get('id')}" not in completed
    ]
    print(
        f"Judging {len(pending)} pending of {len(rows)} rows with "
        f"{config['provider']}/{config['model']}",
        flush=True,
    )
    llm = llm or get_llm(
        model_name=config["model"],
        temperature=0,
        max_tokens=config["max_tokens"],
    )

    with out_path.open("a", encoding="utf-8") as handle:
        for index, row in enumerate(pending, 1):
            request = build_judge_request(row, config)
            for attempt in range(MAX_ATTEMPTS):
                try:
                    response = llm.invoke(request["prompt"])
                    metadata = getattr(response, "response_metadata", {}) or {}
                    if metadata.get("finish_reason") == "length":
                        raise JudgeResponseError(
                            "judge response hit max_tokens before emitting JSON"
                        )
                    text = (
                        response.content
                        if hasattr(response, "content")
                        else str(response)
                    )
                    verdict = parse_judge_response(text)
                    record = make_judge_record(row, verdict, config)
                    record["raw_response"] = text
                    handle.write(json.dumps(record, ensure_ascii=False) + "\n")
                    handle.flush()
                    print(
                        f"[{index}/{len(pending)}] {row.get('mode')}:{row.get('id')} "
                        f"correctness={record['correctness']} "
                        f"faithfulness={record['faithfulness']} "
                        f"refusal={record['refusal']}",
                        flush=True,
                    )
                    break
                except JudgeResponseError:
                    raise
                except Exception as exc:
                    delay = _retry_delay(exc, attempt)
                    if delay is None or attempt == MAX_ATTEMPTS - 1:
                        raise RuntimeError(
                            f"Judge failed for {row.get('mode')}:{row.get('id')}: {exc}"
                        ) from exc
                    time.sleep(delay)
            else:  # pragma: no cover - loop always breaks or raises
                raise RuntimeError(
                    f"Judge failed for {row.get('mode')}:{row.get('id')}"
                )

    records = _load_existing_records(out_path)
    record_keys = {
        f"{record.get('mode')}:{record.get('id')}" for record in records
    }
    missing = [
        f"{row.get('mode')}:{row.get('id')}"
        for row in rows
        if f"{row.get('mode')}:{row.get('id')}" not in record_keys
    ]
    if missing:
        raise RuntimeError(f"Missing judge records for {len(missing)} row(s)")

    summary = summarize_rows(rows, records, judge_config=config)
    summary_path = run_dir / "judge_summary.json"
    summary_path.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(f"Wrote {summary_path}", flush=True)
    return summary


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--run-dir",
        default=str(DEFAULT_RUN_DIR),
        help="Answer-evaluation run directory containing answers.jsonl.",
    )
    args = parser.parse_args(argv)
    run_judge(Path(args.run_dir))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
