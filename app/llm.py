"""Model factory.

Singleton accessors for embeddings and the chat LLM. Kept behavior-compatible
with the historical shared_resources.py so Phase 0 does not change outputs.
"""

import os

# Limit threading to save RAM on memory-constrained servers (512MB)
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"
os.environ["ORT_INTRA_OP_NUM_THREADS"] = "1"
os.environ["ORT_INTER_OP_NUM_THREADS"] = "1"
os.environ["MALLOC_TRIM_THRESHOLD_"] = "131072"

from langchain_community.embeddings.fastembed import FastEmbedEmbeddings
from langchain_groq import ChatGroq

from app import config

_embeddings = None
_llm = None
_reranker = None


def get_embeddings():
    global _embeddings
    if _embeddings is None:
        print(f"Loading shared embedding model: {config.EMBEDDING_MODEL}...")
        _embeddings = FastEmbedEmbeddings(model_name=config.EMBEDDING_MODEL)
    return _embeddings


def get_llm(model_name=None, temperature=0.4):
    global _llm
    if _llm is None:
        model_name = model_name or config.GROQ_MODEL
        print(f"Initializing shared LLM: {model_name}...")
        _llm = ChatGroq(
            temperature=temperature,
            model_name=model_name,
            request_timeout=config.AGENT_TOTAL_TIMEOUT_S,
        )
    return _llm


def get_reranker():
    global _reranker
    if _reranker is None:
        from sentence_transformers import CrossEncoder

        print(f"Loading shared reranker: {config.RERANKER_MODEL}...")
        _reranker = CrossEncoder(config.RERANKER_MODEL)
    return _reranker