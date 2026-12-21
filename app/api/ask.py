"""Chat/ask endpoint with mode dispatch.

`search_mode=web` remains the explicit web-search path. Otherwise the request
is routed to a RAG pipeline variant. Presentation concerns that used to live
inside the chain (follow-up suggestions, `sources` shaping) are handled here
for every mode.
"""

import time
from typing import Literal

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field

from app import config, telemetry
from app.llm import get_selected_provider_key_env, is_selected_provider_configured
from app.pipelines import advanced, naive
from app.pipelines.agentic import pipeline as agentic_pipeline
from app.pipelines.base import PipelineRequest
from app.rate_limit import enforce_rate_limit
from app.retrieval.scope import normalize_chat_id
from app.state import brain
from app.suggestions import DELIMITER, split_raw_answer, suggestion_suffix

router = APIRouter()


class ChatRequest(BaseModel):
    query: str = Field(max_length=config.MAX_QUERY_CHARS)
    chat_history: str = Field(
        default="", max_length=config.MAX_CHAT_HISTORY_CHARS
    )
    language: str = "English"
    search_mode: str = "pdf"  # 'pdf' or 'web'
    mode: Literal["naive", "advanced", "agentic"] = "naive"
    allow_web_fallback: bool = True
    chat_id: str = Field(default="", max_length=100)


PIPELINES = {
    "naive": naive.run,
    "advanced": advanced.run,
    "agentic": agentic_pipeline.run,
}


def _sources_from_citations(citations):
    return [
        {
            "page_content": c.get("excerpt", ""),
            "source_file": c.get("source_file", "Unknown Document"),
            "page": c.get("page", "?"),
        }
        for c in citations
    ]


def _explicit_web_search(request: ChatRequest, started: float):
    """Existing explicit web mode, preserved verbatim in behavior."""
    from langchain_core.prompts import PromptTemplate

    from app.llm import get_llm
    from app.web_search import ddgs_search_simplified

    try:
        web_results = ddgs_search_simplified(request.query, max_results=5)
    except Exception as e:
        web_results = f"DuckDuckGo Search Engine blocked the request (Rate Limit / Connection Error). Unable to fetch live data. Error trace: {str(e)}"

    llm = get_llm(temperature=0.4)
    lang_instruction = (
        f" You MUST translate your entire answer and output perfectly into {request.language}."
        if request.language != "English"
        else ""
    )
    fallback_prompt = PromptTemplate.from_template(
        "You are an AI Web Engine. The user asked: '{query}'. Answer carefully relying ONLY on this real-time scraped web data: {web_data}\n\n(IMPORTANT:{lang_instruction} After your answer, append '|||' and 3 short follow-up questions separated by '|||'.)"
    )
    fallback_ans = (fallback_prompt | llm).invoke(
        {
            "query": request.query,
            "web_data": web_results[:3000],
            "lang_instruction": lang_instruction,
        }
    )

    answer_body, suggestions = split_raw_answer(fallback_ans.content)
    answer = "🌐 *Explicit Web Search Mode Triggered*\n\n" + answer_body
    sources = [
        {
            "page_content": web_results[:400] + "...",
            "source_file": "DuckDuckGo Web Scraper Engine",
            "page": "Live Internet Data",
        }
    ]
    latency_ms = int((time.perf_counter() - started) * 1000)
    telemetry.record(
        mode="web",
        latency_ms=latency_ms,
        llm_calls=1,
        retries=0,
        unverified=False,
        fallback_used=False,
    )
    return {
        "answer": answer,
        "sources": sources,
        "citations": [],
        "suggestions": suggestions,
        "trace": [{"step": "web_search", "decision": "explicit", "detail": {}}],
        "latency_ms": latency_ms,
        "usage": {"llm_calls": 1, "retries": 0},
        "mode": "web",
    }


def _web_fallback(request: ChatRequest, answer: str, suggestions: list[str]):
    """Legacy 'don't know' web fallback, gated by allow_web_fallback."""
    from langchain_core.prompts import PromptTemplate

    from app.llm import get_llm
    from app.web_search import ddgs_search_simplified

    try:
        web_results = ddgs_search_simplified(request.query, max_results=5)

        llm = get_llm(temperature=0.4)
        fallback_prompt = PromptTemplate.from_template(
            "You are an AI. The user asked: '{query}'. Answer this using entirely live internet data: {web_data}\nAfter your answer, append '|||' and 3 short follow-up questions separated by '|||'."
        )
        fallback_ans = (fallback_prompt | llm).invoke(
            {"query": request.query, "web_data": web_results[:3000]}
        )
        fallback_body, fallback_suggestions = split_raw_answer(fallback_ans.content)
        answer = "🌐 *Web Search Fallback Triggered*\n\n" + fallback_body
        if DELIMITER in fallback_ans.content:
            suggestions = fallback_suggestions
        sources = [
            {
                "page_content": web_results[:400] + "...",
                "source_file": "Live Internet (DuckDuckGo Engine)",
                "page": "Web Search",
            }
        ]
        return answer, sources, suggestions, True
    except Exception:
        return answer, [], suggestions, False


@router.post("/api/chat", dependencies=[Depends(enforce_rate_limit)])
async def chat_endpoint(request: ChatRequest):
    started = time.perf_counter()
    try:
        # Validate/canonicalize chat_id based on search_mode before loading brain.
        chat_id = request.chat_id
        if request.search_mode == "pdf" or request.chat_id:
            try:
                chat_id = normalize_chat_id(request.chat_id)
            except ValueError as exc:
                raise HTTPException(status_code=422, detail=str(exc))

        if request.search_mode == "web":
            return _explicit_web_search(request, started)

        brain.ensure_loaded()

        if request.mode not in PIPELINES:
            raise HTTPException(
                status_code=501,
                detail=f"Mode '{request.mode}' is not available yet. Use 'naive' or 'advanced' for now.",
            )

        if not brain.rag_chain:
            if not is_selected_provider_configured():
                key_env = get_selected_provider_key_env()
                detail = f"{key_env} is not configured on the backend. Add it to the backend .env file and restart the server."
            else:
                detail = "No document or website has been ingested into the AI brain yet. Paste a website URL, upload a PDF, or add a YouTube link first."
            raise HTTPException(status_code=503, detail=detail)

        # Presentation: the API owns the suggestion instruction; pipelines
        # parse the `|||` delimiter via app.suggestions and return the
        # structured suggestions field.
        pipeline_request = PipelineRequest(
            query=request.query,
            prompt_suffix=suggestion_suffix(request.language),
            chat_history=request.chat_history,
            language=request.language,
            mode=request.mode,
            allow_web_fallback=request.allow_web_fallback,
            chat_id=chat_id,
        )
        result = PIPELINES[request.mode](pipeline_request)
        answer = result["answer"]
        suggestions = result.get("suggestions", [])

        citations = result["citations"]
        sources = _sources_from_citations(citations)
        usage = dict(result.get("usage", {}))

        used_web = bool(usage.get("fallback_used", False))
        if (
            request.mode != "agentic"
            and request.allow_web_fallback
            and (
                "don't know" in answer.lower()
                or "not present in the context" in answer.lower()
            )
        ):
            answer, web_sources, suggestions, used_web = _web_fallback(
                request, answer, suggestions
            )
            # The original endpoint returned only the web source on fallback
            # success and no sources when the fallback failed. Document
            # citations must not be shown for a web-generated answer.
            citations = []
            sources = web_sources if used_web else []
            if used_web:
                usage["llm_calls"] = usage.get("llm_calls", 0) + 1
                result["trace"].append(
                    {"step": "web_fallback", "decision": "triggered", "detail": {}}
                )

        latency_ms = int((time.perf_counter() - started) * 1000)
        telemetry.record(
            mode=request.mode,
            latency_ms=latency_ms,
            llm_calls=usage.get("llm_calls", 0),
            retries=usage.get("retries", 0),
            unverified=usage.get("unverified", False),
            fallback_used=used_web,
        )
        return {
            "answer": answer,
            "sources": sources,
            "citations": citations,
            "suggestions": suggestions,
            "trace": result["trace"],
            "latency_ms": latency_ms,
            "usage": usage,
            "mode": request.mode,
        }
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))