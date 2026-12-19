"""Structured-output helpers for agentic nodes."""

import json
import re


def parse_json(text: str) -> dict | None:
    """Parse a JSON object from an LLM response, tolerating code fences."""
    if not text:
        return None
    cleaned = text.strip()
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
    cleaned = re.sub(r"\s*```$", "", cleaned)
    try:
        value = json.loads(cleaned)
        return value if isinstance(value, dict) else None
    except json.JSONDecodeError:
        pass

    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start == -1 or end == -1 or end <= start:
        return None
    try:
        value = json.loads(cleaned[start : end + 1])
        return value if isinstance(value, dict) else None
    except json.JSONDecodeError:
        return None


def invoke_json(
    chain, inputs: dict, retries: int = 1, on_call=None
) -> dict | None:
    """Invoke a chain and parse a JSON object, retrying malformed output."""
    for _ in range(retries + 1):
        if on_call is not None:
            on_call()
        parsed = parse_json(chain.invoke(inputs))
        if parsed is not None:
            return parsed
    return None