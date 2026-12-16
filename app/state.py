"""Process-wide RAG state.

One BrainState owns the vector store, optional BM25 index, docstore and
cached pipeline objects. It is the single owner the API and tests patch
instead of module-global mutable variables.
"""

import os

from app import config
from app.ingestion.index import load_store


class BrainState:
    def __init__(self):
        self.vector_store = None
        self.rag_chain = None
        self.bm25 = None
        self.docstore: list[dict] = []
        self.pipelines: dict = {}
        self.graph = None

    def ensure_loaded(self):
        """Lazy-load the AI brain only when needed to save RAM at startup."""
        if self.vector_store is None:
            print("Lazy-loading AI Brain into memory...")
            try:
                if os.path.exists(config.DB_PATH):
                    from app.pipelines.naive import create_rag_chain

                    self.vector_store, self.docstore = load_store(config.DB_PATH)
                    self.rag_chain = create_rag_chain(self.vector_store)
                else:
                    print("No local database found. Brain will initialize on first upload.")
            except Exception as e:
                print(f"Warning: Failed to lazy-load brain: {e}")
                self.vector_store = None
                self.rag_chain = None
                self.docstore = []
        return self.vector_store

    def reset(self):
        self.vector_store = None
        self.rag_chain = None
        self.bm25 = None
        self.docstore = []
        self.pipelines = {}
        self.graph = None


brain = BrainState()