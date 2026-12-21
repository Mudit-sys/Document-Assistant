"""Centralized configuration.

All environment-derived settings live here so the API, pipelines and tests
share one source of truth. Values intentionally match the historical
server.py defaults to keep Phase 0 behavior identical.
"""

import os

from dotenv import load_dotenv

load_dotenv()


def parse_bool_env(value: str | None, default: bool = False) -> bool:
    """Parse environment variable as boolean.

    Accepts '1', 'true', 'yes', 'on' (case-insensitive) as True.
    Any other value returns False unless default is specified.
    """
    if value is None:
        return default
    value_lower = value.strip().lower()
    return value_lower in ('1', 'true', 'yes', 'on')


BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Storage
DB_PATH = os.path.join(BASE_DIR, "faiss_index")
DATASET_DIR = os.path.join(BASE_DIR, "dataset")
CORPUS_DIR = os.path.join(BASE_DIR, "research-papers")

# HTTP
ALLOWED_FRONTEND_ORIGINS = [
    origin.strip().rstrip("/")
    for origin in os.getenv(
        "FRONTEND_ORIGINS",
        "http://localhost:5173,http://127.0.0.1:5173",
    ).split(",")
    if origin.strip()
]

# Models
GROQ_MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-20b")
EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"
RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"

# Retrieval (Phase 2 defaults)
RETRIEVAL_TOP_N = int(os.getenv("RETRIEVAL_TOP_N", "20"))
RERANK_FINAL_K = int(os.getenv("RERANK_FINAL_K", "8"))

# Agentic guardrails (Phase 3)
# Retrieval passes: 1 initial attempt + up to AGENT_MAX_RETRIEVAL retries (3 total).
AGENT_MAX_RETRIEVAL = int(os.getenv("AGENT_MAX_RETRIEVAL", "2"))
# Generation passes: 1 initial answer + up to AGENT_MAX_GENERATION retries (2 total).
AGENT_MAX_GENERATION = int(os.getenv("AGENT_MAX_GENERATION", "2"))
AGENT_TOTAL_TIMEOUT_S = int(os.getenv("AGENT_TOTAL_TIMEOUT_S", "90"))
MIN_RELEVANT_CHUNKS = int(os.getenv("MIN_RELEVANT_CHUNKS", "1"))

# HTTP limits (Phase 5)
RATE_LIMIT_PER_MINUTE = int(os.getenv("RATE_LIMIT_PER_MINUTE", "30"))
RATE_LIMIT_MAX_KEYS = int(os.getenv("RATE_LIMIT_MAX_KEYS", "10000"))
RATE_LIMIT_IDLE_TTL_S = int(os.getenv("RATE_LIMIT_IDLE_TTL_S", "600"))
MAX_UPLOAD_MB = int(os.getenv("MAX_UPLOAD_MB", "25"))
MAX_UPLOAD_BYTES = MAX_UPLOAD_MB * 1024 * 1024
# Multipart framing adds overhead beyond the file itself; the post-write check
# still enforces the exact file-size limit.
MULTIPART_OVERHEAD_BYTES = 1024 * 1024
MAX_QUERY_CHARS = int(os.getenv("MAX_QUERY_CHARS", "4000"))
MAX_CHAT_HISTORY_CHARS = int(os.getenv("MAX_CHAT_HISTORY_CHARS", "50000"))

# Feature toggles (Phase 5.5)
RATE_LIMIT_ENABLED = parse_bool_env(os.getenv("RATE_LIMIT_ENABLED"), False)
DEMO_MODE = parse_bool_env(os.getenv("DEMO_MODE"), False)