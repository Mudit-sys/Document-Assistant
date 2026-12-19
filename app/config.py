"""Centralized configuration.

All environment-derived settings live here so the API, pipelines and tests
share one source of truth. Values intentionally match the historical
server.py defaults to keep Phase 0 behavior identical.
"""

import os

from dotenv import load_dotenv

load_dotenv()

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Storage
AUTH_DB_PATH = os.getenv("AUTH_DB_PATH", os.path.join(BASE_DIR, "auth.sqlite3"))
DB_PATH = os.path.join(BASE_DIR, "faiss_index")
DATASET_DIR = os.path.join(BASE_DIR, "dataset")

# HTTP / auth
ALLOWED_FRONTEND_ORIGINS = [
    origin.strip().rstrip("/")
    for origin in os.getenv(
        "FRONTEND_ORIGINS",
        "http://localhost:5173,http://127.0.0.1:5173",
    ).split(",")
    if origin.strip()
]
AUTH_COOKIE_SAMESITE = os.getenv("AUTH_COOKIE_SAMESITE", "lax").lower()
AUTH_COOKIE_SECURE = os.getenv(
    "AUTH_COOKIE_SECURE", "true" if os.getenv("RENDER") else "false"
).lower() in {"1", "true", "yes", "on"}
if AUTH_COOKIE_SAMESITE not in {"lax", "strict", "none"}:
    raise RuntimeError("AUTH_COOKIE_SAMESITE must be lax, strict, or none")
if AUTH_COOKIE_SAMESITE == "none" and not AUTH_COOKIE_SECURE:
    raise RuntimeError("AUTH_COOKIE_SECURE must be true when SameSite=None")

AUTH_SESSION_COOKIE = "paper_assistant_session"
AUTH_SESSION_TTL = 60 * 60 * 24 * 7

SCRYPT_N = 2**14
SCRYPT_R = 8
SCRYPT_P = 1
SCRYPT_KEY_LENGTH = 64
SCRYPT_MAX_MEMORY = 64 * 1024 * 1024

# Models
GROQ_MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-20b")
EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"
RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"

# Retrieval (Phase 2 defaults)
RETRIEVAL_TOP_N = int(os.getenv("RETRIEVAL_TOP_N", "20"))
RERANK_FINAL_K = int(os.getenv("RERANK_FINAL_K", "4"))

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