"""Metrics and chat title endpoints."""

import os
import time

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel

from app import config
from app.rate_limit import enforce_rate_limit
from app.state import brain
from app import llm

router = APIRouter()

START_TIME = time.time()


class TitleRequest(BaseModel):
    query: str


class LLMConfigRequest(BaseModel):
    provider: str
    model: str


@router.get("/api/config")
async def get_llm_config():
    return llm.get_llm_config()


@router.post("/api/config/llm", dependencies=[Depends(enforce_rate_limit)])
async def update_llm_config(request: LLMConfigRequest):
    try:
        return llm.set_selected_llm(request.provider, request.model)
    except llm.ProviderNotConfiguredError as exc:
        raise HTTPException(status_code=409, detail=str(exc))
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@router.get("/api/metrics")
async def get_metrics():
    brain.ensure_loaded()
    uptime_seconds = int(time.time() - START_TIME)

    vec_count = 0
    if brain.vector_store and hasattr(brain.vector_store, "index"):
        vec_count = brain.vector_store.index.ntotal

    pdf_count = 0
    if os.path.exists(config.DATASET_DIR):
        pdf_count = len(
            [f for f in os.listdir(config.DATASET_DIR) if f.endswith(".pdf")]
        )

    return {
        "uptime": uptime_seconds,
        "vectors": vec_count,
        "pdfs": pdf_count,
        "model": llm.get_selected_model()
    }


@router.post("/api/title", dependencies=[Depends(enforce_rate_limit)])
async def generate_title(request: TitleRequest):
    try:
        from langchain_core.prompts import PromptTemplate
        from app.llm import get_llm
        llm = get_llm(temperature=0.7)
        prompt = PromptTemplate.from_template("Generate a very short, clever 3-5 word title summarizing this specific chat topic. DO NOT USE QUOTES or extra text. Topic: {query}")
        ans = (prompt | llm).invoke({"query": request.query})
        return {"title": ans.content.strip().replace('"', '')}
    except Exception as e:
        return {"title": request.query[:15] + "..."}
