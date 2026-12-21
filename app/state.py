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
        self.load_error: str | None = None

    def index_exists(self) -> bool:
        """True if any persisted index artifact exists on disk."""
        return any(
            os.path.exists(os.path.join(config.DB_PATH, name))
            for name in ("index.faiss", "index.pkl", "chunks.jsonl")
        )

    def ensure_loaded(self):
        """Lazy-load the AI brain only when needed to save RAM at startup."""
        if self.vector_store is None:
            print("Lazy-loading AI Brain into memory...")
            try:
                if self.index_exists():
                    from app.pipelines.naive import create_rag_chain

                    self.vector_store, self.docstore = load_store(config.DB_PATH)
                    self.rag_chain = create_rag_chain(self.vector_store)
                    self.load_error = None
                else:
                    self.load_error = None
                    print("No local database found. Brain will initialize on first upload.")
            except Exception as e:
                print(f"Warning: Failed to lazy-load brain: {e}")
                self.vector_store = None
                self.rag_chain = None
                self.docstore = []
                self.load_error = str(e)
        elif self.rag_chain is None:
            # The vector store is already loaded, but a provider/model switch
            # cleared the cached chain. Rebuild it instead of reporting that
            # no documents exist.
            try:
                from app.pipelines.naive import create_rag_chain

                self.rag_chain = create_rag_chain(self.vector_store)
                self.load_error = None
            except Exception as e:
                print(f"Warning: Failed to rebuild RAG chain: {e}")
                self.load_error = str(e)
        return self.vector_store

    def reset(self):
        self.vector_store = None
        self.rag_chain = None
        self.bm25 = None
        self.docstore = []
        self.pipelines = {}
        self.graph = None
        self.load_error = None


brain = BrainState()