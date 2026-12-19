"""Telemetry logging tests."""

import json
import logging

from app import telemetry


def test_record_emits_json_event(caplog):
    with caplog.at_level(logging.INFO, logger="rag.telemetry"):
        telemetry.record(mode="naive", latency_ms=5, llm_calls=1)

    payload = json.loads(caplog.records[-1].message)
    assert payload["event"] == "rag_request"
    assert payload["mode"] == "naive"
    assert payload["latency_ms"] == 5
    assert payload["llm_calls"] == 1