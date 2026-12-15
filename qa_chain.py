"""Compatibility shim: use app.pipelines.naive.

Kept for the Streamlit app (app.py) and any external scripts that import the
original module path.
"""

from app.pipelines.naive import (
    create_rag_chain,
    format_docs,
    load_vector_store,
    run,
)

__all__ = ["create_rag_chain", "format_docs", "load_vector_store", "run"]