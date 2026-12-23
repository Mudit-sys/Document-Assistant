"""Public agentic pipeline wrapper."""

import threading
import time
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FuturesTimeout

from app import config
from app.pipelines.agentic.graph import get_graph
from app.pipelines.base import (
    PipelineRequest,
    PipelineResult,
    empty_result,
    serialize_context,
)
from app.retrieval.scope import normalize_optional_chat_id


def _usage(state: dict) -> dict:
    usage = {
        "llm_calls": state.get("_llm_calls", 0),
        "retries": state.get("retrieval_attempts", 0)
        + state.get("generation_attempts", 0),
        "fallback_used": bool(state.get("used_web_fallback", False)),
    }
    if state.get("unverified"):
        usage["unverified"] = True
        usage["grounded"] = False
    elif "grounded" in state:
        usage["grounded"] = state["grounded"]
    return usage


def run(request: PipelineRequest) -> PipelineResult:
    started = time.perf_counter()
    cancel_event = threading.Event()
    capture = bool(request.get("capture_context"))

    # Get chat_id from request, handling empty string case
    chat_id_raw = request.get("chat_id")
    if chat_id_raw == "":
        chat_id_raw = None

    state = {
        "question": request.get("query", ""),
        "chat_history": request.get("chat_history", ""),
        "language": request.get("language", "English"),
        "prompt_suffix": request.get("prompt_suffix", ""),
        # Normalize chat_id if provided
        "chat_id": normalize_optional_chat_id(chat_id_raw),
        "allow_web_fallback": request.get("allow_web_fallback", True),
        "retrieval_attempts": 0,
        "generation_attempts": 0,
        "_llm_calls": 0,
        "_cancel_event": cancel_event,
        "trace": [],
    }

    executor = None
    try:
        graph = get_graph()
        executor = ThreadPoolExecutor(max_workers=1)
        future = executor.submit(graph.invoke, state)
        final_state = future.result(timeout=config.AGENT_TOTAL_TIMEOUT_S)
        trace = list(final_state.get("trace", []))
        result = empty_result(
            final_state.get("generation", ""),
            suggestions=final_state.get("suggestions", []),
            citations=final_state.get("citations", []),
            trace=trace,
            latency_ms=int((time.perf_counter() - started) * 1000),
            usage=_usage(final_state),
        )
        if capture:
            result["captured_context"] = serialize_context(
                final_state.get("documents", [])
            )
        return result
    except FuturesTimeout:
        cancel_event.set()
        if future is not None:
            future.cancel()
        trace = list(state.get("trace", []))
        trace.append(
            {"step": "timeout", "decision": "agent timed out", "detail": {}}
        )
        result = empty_result(
            "I don't know based on the provided documents.",
            citations=[],
            suggestions=[],
            trace=trace,
            latency_ms=int((time.perf_counter() - started) * 1000),
            usage=_usage(state),
        )
        if capture:
            result["captured_context"] = []
        return result
    except Exception as exc:
        trace = list(state.get("trace", []))
        trace.append(
            {
                "step": "error",
                "decision": "agent failed",
                "detail": {"error": f"{type(exc).__name__}: {exc}"},
            }
        )
        result = empty_result(
            "I don't know based on the provided documents.",
            citations=[],
            suggestions=[],
            trace=trace,
            latency_ms=int((time.perf_counter() - started) * 1000),
            usage=_usage(state),
        )
        if capture:
            result["captured_context"] = []
        return result
    finally:
        if executor is not None:
            executor.shutdown(wait=False)