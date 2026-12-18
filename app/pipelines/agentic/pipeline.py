"""Public agentic pipeline wrapper."""

import time
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FuturesTimeout

from app import config
from app.pipelines.agentic.graph import get_graph
from app.pipelines.base import PipelineRequest, PipelineResult, empty_result

LLM_STEPS = {"analyze", "rewrite", "grade", "generate", "check", "direct"}


def _usage(
    trace: list[dict],
    retrieval_attempts: int,
    generation_attempts: int,
    used_web_fallback: bool = False,
) -> dict:
    llm_calls = sum(1 for step in trace if step.get("step") in LLM_STEPS)
    if used_web_fallback:
        llm_calls += 1
    return {
        "llm_calls": llm_calls,
        "retries": retrieval_attempts + generation_attempts,
    }


def run(request: PipelineRequest) -> PipelineResult:
    started = time.perf_counter()
    state = {
        "question": request.get("query", ""),
        "chat_history": request.get("chat_history", ""),
        "language": request.get("language", "English"),
        "prompt_suffix": request.get("prompt_suffix", ""),
        "allow_web_fallback": request.get("allow_web_fallback", True),
        "retrieval_attempts": 0,
        "generation_attempts": 0,
        "trace": [],
    }

    executor = ThreadPoolExecutor(max_workers=1)
    future = executor.submit(get_graph().invoke, state)
    try:
        final_state = future.result(timeout=config.AGENT_TOTAL_TIMEOUT_S)
        trace = list(final_state.get("trace", []))
        return empty_result(
            final_state.get("generation", ""),
            suggestions=final_state.get("suggestions", []),
            citations=final_state.get("citations", []),
            trace=trace,
            latency_ms=int((time.perf_counter() - started) * 1000),
            usage=_usage(
                trace,
                final_state.get("retrieval_attempts", 0),
                final_state.get("generation_attempts", 0),
                final_state.get("used_web_fallback", False),
            ),
        )
    except FuturesTimeout:
        trace = list(state.get("trace", []))
        trace.append({"step": "timeout", "decision": "agent timed out", "detail": {}})
        return empty_result(
            "I don't know based on the provided documents.",
            citations=[],
            suggestions=[],
            trace=trace,
            latency_ms=int((time.perf_counter() - started) * 1000),
            usage=_usage(trace, 0, 0),
        )
    except Exception as exc:
        trace = list(state.get("trace", []))
        trace.append(
            {
                "step": "error",
                "decision": "agent failed",
                "detail": {"error": f"{type(exc).__name__}: {exc}"},
            }
        )
        return empty_result(
            "I don't know based on the provided documents.",
            citations=[],
            suggestions=[],
            trace=trace,
            latency_ms=int((time.perf_counter() - started) * 1000),
            usage=_usage(trace, 0, 0),
        )
    finally:
        executor.shutdown(wait=False)