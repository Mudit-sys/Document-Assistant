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


def test_record_swallows_logger_failures(monkeypatch):
    def fail(*args, **kwargs):
        raise RuntimeError("log sink down")

    monkeypatch.setattr(telemetry.logger, "info", fail)
    telemetry.record(mode="naive")