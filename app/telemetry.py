"""Structured request telemetry.

Logs one JSON line per completed RAG request. LangSmith/Langfuse can be added
later; the default is plain structured logging with no external dependency.
"""

import json
import logging

logger = logging.getLogger("rag.telemetry")


def record(**fields) -> None:
    """Emit a telemetry event as a single JSON log line.

    Telemetry is best-effort: logging/serialization failures must never turn
    a successful answer into an API error.
    """
    try:
        payload = {"event": "rag_request", **fields}
        logger.info(json.dumps(payload, ensure_ascii=False, default=str))
    except Exception:
        try:
            logger.warning("telemetry_record_failed", exc_info=True)
        except Exception:
            pass