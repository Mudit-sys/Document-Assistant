"""Answer-evaluation judge helpers and deterministic metrics.

This module never calls an LLM. It loads the recorded judge configuration
(model + prompt), builds judge requests, parses judge verdicts, and computes
correctness, faithfulness, refusal and citation metrics once verdicts exist.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import statistics
from pathlib import Path
from string import Template

DEFAULT_CONFIG_PATH = Path(__file__).with_name("judge_config.json")
REQUIRED_PLACEHOLDERS = ("$question", "$reference", "$answer", "$context")
REQUIRED_CONFIG_KEYS = (
    "provider",
    "model",
    "temperature",
    "max_tokens",
    "prompt_version",
    "prompt",
)
JUDGE_METADATA_KEYS = (
    "provider",
    "model",
    "temperature",
    "max_tokens",
    "prompt_version",
    "prompt_sha256",
)

_DOCUMENT_SUBJECT = (
    r"(?:the )?provided "
    r"(?:documents?|papers?|context|sources?|(?:source )?text)"
)

REFUSAL_PATTERN = re.compile(
    "(?:"
    r"i (?:do not|don't) know"
    r"|i (?:do not|don't) (?:have|know) (?:that|this|the) information"
    r"|not present in the (?:provided )?(?:documents?|papers?|context|sources?|(?:source )?text)"
    r"|not (?:specified|stated|mentioned|provided|available|included|covered|addressed|discussed|found) (?:in|by|within) "
    + _DOCUMENT_SUBJECT
    + r"|"
    + _DOCUMENT_SUBJECT
    + r" (?:do not|does not|don't|doesn't) (?:specify|mention|say|state|provide|contain|include|cover|address|discuss|give|have)"
    + r"|"
    + _DOCUMENT_SUBJECT
    + r" (?:lack|lacks|omit|omits)"
    + r"|(?:there (?:is|are) )?no (?:relevant )?(?:information|mention|details?|data)"
    r"(?: (?:is|are))? (?:available|provided|given|present|found|reported)"
    r"(?: (?:in|from|within) "
    + _DOCUMENT_SUBJECT
    + r")?"
    r"|(?:there (?:is|are) )?no (?:relevant )?(?:information|mention|details?|data) (?:in|from|within) "
    + _DOCUMENT_SUBJECT
    + r"|no mention of [^.\n]{0,120}?(?:in|within) "
    + _DOCUMENT_SUBJECT
    + r"|not enough (?:information|context|details?)"
    r"|(?:i )?(?:cannot|can't|can not|unable to) (?:answer|determine|find|establish)"
    r"|(?:cannot|can't|can not) be (?:determined|answered|found|established|provided)"
    r")",
    re.IGNORECASE,
)


def load_config(path=None) -> dict:
    path = Path(path) if path else DEFAULT_CONFIG_PATH
    with open(path, encoding="utf-8") as handle:
        config = json.load(handle)
    if not isinstance(config, dict):
        raise ValueError(f"{path}: judge config must be a JSON object")
    missing = [key for key in REQUIRED_CONFIG_KEYS if key not in config]
    if missing:
        raise ValueError(f"{path}: judge config missing keys: {missing}")
    missing_tokens = [
        token for token in REQUIRED_PLACEHOLDERS if token not in str(config["prompt"])
    ]
    if missing_tokens:
        raise ValueError(
            f"{path}: judge prompt missing placeholders: {missing_tokens}"
        )
    return config


def prompt_sha256(prompt: str) -> str:
    return hashlib.sha256(prompt.encode("utf-8")).hexdigest()


def judge_metadata(config: dict) -> dict:
    return {
        "provider": config["provider"],
        "model": config["model"],
        "temperature": config["temperature"],
        "max_tokens": config["max_tokens"],
        "prompt_version": config["prompt_version"],
        "prompt_sha256": prompt_sha256(str(config["prompt"])),
    }


def render_context(context: list[dict]) -> str:
    if not context:
        return "(no context provided)"
    blocks = []
    for index, document in enumerate(context, start=1):
        blocks.append(
            f"[C{index}] {document.get('source_file', 'Unknown Document')} "
            f"p.{document.get('page', '?')}\n"
            f"{document.get('page_content', '')}"
        )
    return "\n\n".join(blocks)


def build_judge_request(row: dict, config: dict | None = None) -> dict:
    """Build one judge request for a captured answer row. Makes no LLM call."""
    config = config or load_config()
    prompt = Template(str(config["prompt"])).substitute(
        question=row.get("question", ""),
        reference=row.get("reference") or "(none)",
        answer=row.get("answer", ""),
        context=render_context(row.get("context") or []),
    )
    return {
        "id": row.get("id"),
        "mode": row.get("mode"),
        "split": row.get("split"),
        "type": row.get("type"),
        "group": row.get("group"),
        "judge": judge_metadata(config),
        "prompt": prompt,
    }


def parse_judge_response(text: str) -> dict:
    """Parse the strict JSON verdict requested by the judge prompt."""
    if not isinstance(text, str) or not text.strip():
        raise ValueError("judge response must be a non-empty string")
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.I)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    start, end = cleaned.find("{"), cleaned.rfind("}")
    if start == -1 or end == -1 or end < start:
        raise ValueError("judge response does not contain a JSON object")
    try:
        parsed = json.loads(cleaned[start : end + 1])
    except json.JSONDecodeError as exc:
        raise ValueError(f"judge response is not valid JSON: {exc}") from exc
    if not isinstance(parsed, dict):
        raise ValueError("judge response must be a JSON object")

    def binary(key):
        value = parsed.get(key)
        if isinstance(value, bool) or not isinstance(value, int) or value not in (0, 1):
            raise ValueError(f"judge field {key!r} must be 0 or 1, got {value!r}")
        return value

    refusal = parsed.get("refusal")
    if not isinstance(refusal, bool):
        raise ValueError(f"judge field 'refusal' must be a bool, got {refusal!r}")
    rationale = parsed.get("rationale", "")
    if not isinstance(rationale, str):
        raise ValueError("judge field 'rationale' must be a string")
    return {
        "correctness": binary("correctness"),
        "faithfulness": binary("faithfulness"),
        "refusal": refusal,
        "rationale": rationale,
    }


def make_judge_record(row: dict, verdict: dict | str, config: dict | None = None) -> dict:
    """Attach judge model/prompt metadata to a parsed verdict."""
    config = config or load_config()
    if isinstance(verdict, str):
        parsed = parse_judge_response(verdict)
    else:
        parsed = parse_judge_response(json.dumps(verdict))
    return {
        "id": row.get("id"),
        "mode": row.get("mode"),
        "split": row.get("split"),
        "type": row.get("type"),
        "group": row.get("group"),
        "judge": judge_metadata(config),
        "correctness": parsed["correctness"],
        "faithfulness": parsed["faithfulness"],
        "refusal": parsed["refusal"],
        "rationale": parsed.get("rationale", ""),
    }


def is_refusal(answer: str) -> bool:
    return bool(REFUSAL_PATTERN.search(answer or ""))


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


def _gold_page_keys(row: dict) -> set:
    keys = set()
    for item in row.get("gold_pages") or []:
        if isinstance(item, dict):
            key = _page_key(item.get("source_file"), item.get("page"))
        elif isinstance(item, (list, tuple)) and len(item) == 2:
            key = _page_key(item[0], item[1])
        else:
            key = None
        if key is not None:
            keys.add(key)
    return keys


def citation_metrics(row: dict) -> dict:
    """Deterministic citation metrics from inline [C#] markers only."""
    markers = list(row.get("inline_markers") or [])
    inline = list(row.get("inline_citations") or [])
    invalid = list(row.get("invalid_markers") or [])
    valid = [citation for citation in inline if citation.get("valid", True)]
    total_resolved = len(valid) + len(invalid)
    resolution_rate = (
        len(valid) / total_resolved if total_resolved else None
    )

    cited_pages = []
    seen = set()
    for citation in valid:
        key = _page_key(citation.get("source_file"), citation.get("page"))
        if key is not None and key not in seen:
            seen.add(key)
            cited_pages.append(key)

    gold = _gold_page_keys(row)
    matched = seen & gold
    return {
        "has_inline_citation": bool(markers),
        "inline_marker_count": len(markers),
        "inline_citation_count": len(valid),
        "invalid_marker_count": len(invalid),
        "citation_resolution_rate": resolution_rate,
        "cited_pages": [
            {"source_file": key[0], "page": key[1]} for key in cited_pages
        ],
        "cites_gold_page": bool(matched) if gold else None,
        "cited_gold_page_recall": (
            len(matched) / len(gold) if gold else None
        ),
    }


def _mean(values):
    values = [value for value in values if value is not None]
    return round(sum(values) / len(values), 4) if values else None


def _latency_stats(values):
    if not values:
        return None, None
    ordered = sorted(values)
    p95_index = max(0, math.ceil(0.95 * len(ordered)) - 1)
    return round(statistics.median(ordered), 2), round(ordered[p95_index], 2)


def _judge_record_for(row: dict, judge_records) -> dict | None:
    if judge_records is None:
        return row.get("judge_result")
    key = f"{row.get('mode')}:{row.get('id')}"
    if isinstance(judge_records, dict):
        return judge_records.get(key) or judge_records.get((row.get("mode"), row.get("id")))
    for record in judge_records:
        if record.get("mode") == row.get("mode") and record.get("id") == row.get("id"):
            return record
    return None


def _expected_refusal(row: dict) -> bool:
    return row.get("group") == "unanswerable"


def _validate_judge_record(record: dict, index: int) -> tuple:
    if not isinstance(record, dict):
        raise ValueError(f"judge record {index} must be a JSON object")
    metadata = record.get("judge")
    if not isinstance(metadata, dict):
        raise ValueError(f"judge record {index} is missing judge metadata")
    missing = [key for key in JUDGE_METADATA_KEYS if metadata.get(key) is None]
    if missing:
        raise ValueError(
            f"judge record {index} judge metadata missing keys: {missing}"
        )
    for key in ("correctness", "faithfulness"):
        value = record.get(key)
        if isinstance(value, bool) or not isinstance(value, int) or value not in (0, 1):
            raise ValueError(
                f"judge record {index} field {key!r} must be 0 or 1, got {value!r}"
            )
    if not isinstance(record.get("refusal"), bool):
        raise ValueError(
            f"judge record {index} field 'refusal' must be a bool, got "
            f"{record.get('refusal')!r}"
        )
    return tuple(metadata.get(key) for key in JUDGE_METADATA_KEYS)


def validate_judge_records(judge_records, expected_judge: dict | None = None):
    """Reject mixed judge models/prompts (and malformed metadata) loudly."""
    if not judge_records:
        return
    records = (
        list(judge_records.values())
        if isinstance(judge_records, dict)
        else list(judge_records)
    )
    if not records:
        return
    expected = expected_judge
    expected_key = None
    if expected is not None:
        missing = [key for key in JUDGE_METADATA_KEYS if expected.get(key) is None]
        if missing:
            raise ValueError(f"expected judge metadata missing keys: {missing}")
        expected_key = tuple(expected.get(key) for key in JUDGE_METADATA_KEYS)
    seen = set()
    for index, record in enumerate(records, start=1):
        key = _validate_judge_record(record, index)
        seen.add(key)
        if expected_key is not None and key != expected_key:
            metadata = record["judge"]
            raise ValueError(
                "judge metadata mismatch: "
                f"record uses {metadata.get('provider')}/{metadata.get('model')} "
                f"prompt={metadata.get('prompt_version')} "
                f"sha={metadata.get('prompt_sha256')}, expected "
                f"{expected.get('provider')}/{expected.get('model')} "
                f"prompt={expected.get('prompt_version')} "
                f"sha={expected.get('prompt_sha256')}"
            )
    if len(seen) > 1:
        raise ValueError(
            "mixed judge models/prompts in judge records; refusing aggregation"
        )


def _matched_refusal(row: dict, record: dict | None) -> bool:
    """Prefer the judge's refusal verdict; fall back to the heuristic."""
    if isinstance(record, dict) and isinstance(record.get("refusal"), bool):
        return record["refusal"]
    return is_refusal(row.get("answer") or "")


def _aggregate(rows, judge_records=None):
    total = len(rows)
    error_counts = {}
    citation_rows = []
    refusal_flags = []
    refusal_hits = []
    smalltalk_routing = []
    latencies = []
    judge_pairs = []
    judge_refusals = []
    judge_metadata_seen = []

    for row in rows:
        flags = row.get("system_error_flags") or (
            ["error"] if row.get("system_error") else []
        )
        for flag in flags:
            error_counts[flag] = error_counts.get(flag, 0) + 1
        cit = citation_metrics(row)
        citation_rows.append(cit)
        record = _judge_record_for(row, judge_records)
        refused = _matched_refusal(row, record)
        refusal_flags.append(refused)
        if row.get("group") == "smalltalk":
            smalltalk_routing.append(not refused)
        else:
            refusal_hits.append(refused == _expected_refusal(row))
        latencies.append(row.get("total_wall_latency_ms"))

        if record:
            if "correctness" in record and "faithfulness" in record:
                judge_pairs.append(
                    (record.get("correctness"), record.get("faithfulness"))
                )
            if "refusal" in record:
                judge_refusals.append(bool(record["refusal"]))
            if record.get("judge"):
                judge_metadata_seen.append(record["judge"])

    median_ms, p95_ms = _latency_stats(
        [value for value in latencies if value is not None]
    )
    aggregate = {
        "n": total,
        "n_completed": sum(1 for row in rows if row.get("completed")),
        "n_system_errors": sum(1 for row in rows if row.get("system_error")),
        "system_error_counts": error_counts,
        "median_total_wall_latency_ms": median_ms,
        "p95_total_wall_latency_ms": p95_ms,
        "refusal_rate": _mean(1.0 if value else 0.0 for value in refusal_flags),
        "refusal_accuracy": _mean(1.0 if value else 0.0 for value in refusal_hits),
        "refusal_evaluated_n": len(refusal_hits),
        "smalltalk_routing_accuracy": (
            _mean(1.0 if value else 0.0 for value in smalltalk_routing)
            if smalltalk_routing
            else None
        ),
        "smalltalk_n": len(smalltalk_routing),
        "has_inline_citation_rate": _mean(
            1.0 if item["has_inline_citation"] else 0.0 for item in citation_rows
        ),
        "mean_inline_citations": _mean(
            item["inline_citation_count"] for item in citation_rows
        ),
        "mean_citation_resolution_rate": _mean(
            item["citation_resolution_rate"] for item in citation_rows
        ),
        "mean_cited_gold_page_recall": _mean(
            item["cited_gold_page_recall"] for item in citation_rows
        ),
        "cites_gold_page_rate": _mean(
            1.0 if item["cites_gold_page"] else 0.0
            for item in citation_rows
            if item["cites_gold_page"] is not None
        ),
        "correctness": (
            _mean(pair[0] for pair in judge_pairs) if judge_pairs else None
        ),
        "faithfulness": (
            _mean(pair[1] for pair in judge_pairs) if judge_pairs else None
        ),
        "judge_refusal_rate": (
            _mean(1.0 if value else 0.0 for value in judge_refusals)
            if judge_refusals
            else None
        ),
        "judge": judge_metadata_seen[0] if judge_metadata_seen else None,
    }
    return aggregate


def summarize_rows(rows, judge_records=None, judge_config=None) -> dict:
    """Summarize captured answer rows, with optional judge verdict records."""
    config = judge_config or load_config()
    expected_judge = judge_metadata(config)
    if judge_records is not None:
        validate_judge_records(judge_records, expected_judge)
    else:
        embedded = [
            row.get("judge_result")
            for row in rows
            if row.get("judge_result") is not None
        ]
        validate_judge_records(embedded, expected_judge)
    modes = sorted({row.get("mode") for row in rows})
    summary = {
        "judge_config": expected_judge,
        "modes": {},
    }
    for mode in modes:
        mode_rows = [row for row in rows if row.get("mode") == mode]
        entry = _aggregate(mode_rows, judge_records)
        entry["by_group"] = {
            group: _aggregate(
                [row for row in mode_rows if row.get("group") == group],
                judge_records,
            )
            for group in ("main", "followup", "unanswerable", "smalltalk")
            if any(row.get("group") == group for row in mode_rows)
        }
        summary["modes"][mode] = entry
    return summary
