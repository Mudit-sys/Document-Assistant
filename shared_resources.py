"""Compatibility shim: use app.llm."""

from app.llm import get_embeddings, get_llm

__all__ = ["get_embeddings", "get_llm"]