# Personal RAG Research Assistant

Personal local RAG research assistant. No accounts, no sign-in, no server-side chat storage. Chats are saved in browser `localStorage` under `rag_guest_sessions`. This is not a production multi-user service.

It is a small FastAPI + React application for asking questions over a bundled research-paper corpus plus your own PDFs, web pages, and YouTube transcripts. FAISS provides local vector search, BM25 is used for keyword retrieval in advanced and agentic modes, and Groq provides LLM generation. Answers can still be wrong, incomplete, or ungrounded in the retrieved context; the agentic groundedness check is a mitigation, not a guarantee.

## Features

- **Three RAG modes:** naive dense retrieval, advanced hybrid retrieval with reranking, and a bounded LangGraph agentic workflow.
- **Per-chat document scoping:** private uploads, scrapes, and YouTube transcripts are tagged with the browser chat ID and retrieved only in that chat. The bundled `research-papers/` corpus is shared across chats.
- **Local guest history:** chat threads and messages live in browser `localStorage` under `rag_guest_sessions`. Nothing is stored in a server-side chat database.
- **Citations, trace, and usage:** chat responses include `citations`, `trace`, `latency_ms`, and `usage` alongside `answer`, `sources`, and `suggestions`.
- **Explicit web search mode:** a separate DuckDuckGo-backed mode that answers from live web results. It is not RAG over the document corpus.
- **Voice dictation and chart analysis:** optional browser speech input and Groq vision analysis for uploaded chart/diagram images.
- **Optional production-safety limits:** upload-size, query/history length, optional per-IP rate limiting, and a demo mode that disables mutating endpoints.

## Architecture & Tech Stack

**Backend:**

- **FastAPI:** serves JSON HTTP endpoints and multipart upload endpoints.
- **LangChain / LangGraph:** prompt chains and the bounded agentic workflow.
- **FastEmbed:** local embeddings using `BAAI/bge-small-en-v1.5`.
- **FAISS:** local vector index.
- **BM25 (`rank_bm25`):** sparse keyword retrieval over the JSONL docstore.
- **Cross-encoder reranker:** `cross-encoder/ms-marco-MiniLM-L-6-v2` via `sentence-transformers`.
- **Groq (`langchain-groq`):** chat generation; default model `qwen/qwen3.8-27b`.

**Frontend:**

- **React + Vite**
- **Custom CSS**
- **Browser `localStorage`** for chat history

## Setup & Execution

Requires Python 3.11+ and Node.js (for the frontend).

### 1. Initialize the Python backend

```bash
# Required for Groq models; alternatively configure NVIDIA_API_KEY for NVIDIA NIM
export GROQ_API_KEY="your-groq-key"

# Optional: override the default chat model
export GROQ_MODEL="qwen/qwen3.8-27b"

# Optional: choose the startup provider (groq or nvidia)
export LLM_PROVIDER="groq"

# Required only when using NVIDIA NIM models
export NVIDIA_API_KEY="nvapi-your-nvidia-key"

# Install all backend dependencies (includes langgraph, rank_bm25, fastembed, etc.)
pip install -r requirements.txt

# Start the API server on port 8080
python -m app.main
```

On Windows PowerShell, set environment variables with `$env:GROQ_API_KEY="..."` instead of `export`. You can also put them in a local `.env` file; the backend loads it with `python-dotenv`.

### 2. Rebuild the bundled research-paper index (optional)

The repo ships a FAISS index and a chunk docstore in `faiss_index/`. Rebuild them from the PDFs in `research-papers/` (the `CORPUS_DIR` path in `app/config.py`) whenever the corpus or chunking changes:

```bash
python scripts/ingest_corpus.py
# optional: --corpus path --db-path faiss_index --chunk-size 1000 --chunk-overlap 200
```

This writes `faiss_index/index.faiss`, `index.pkl`, and `chunks.jsonl`. Each chunk gets a deterministic `chunk_id`, `source_file`, `page`, `ordinal`, and `content_hash`, so citation IDs stay stable across rebuilds. Bundled corpus chunks are global (`chat_id` absent/empty); private chunks are scoped as described below.

### 3. Launch the React GUI

```bash
cd frontend
npm install
npm run dev
```

Open `http://localhost:5173`. The frontend talks to the backend at `http://localhost:8080` by default; override it with `VITE_API_URL`. The backend allows `http://localhost:5173` and `http://127.0.0.1:5173` by default (`FRONTEND_ORIGINS`).

## Query Modes

`POST /api/chat` accepts `mode` and `search_mode`.

- **`naive` (default):** dense FAISS retrieval of the top 3 chunks, then one LLM generation call. No BM25 and no reranker.
- **`advanced`:** dense FAISS top 20 + BM25 top 20 candidates, reciprocal-rank fusion (RRF), then cross-encoder reranking to the top 8 (`RETRIEVAL_TOP_N=20`, `RERANK_FINAL_K=8`). The prompt asks for inline `[C1]`-style markers; returned `citations` are parsed from markers actually used by the answer (with a fallback to the retrieved set when no markers are parsed).
- **`agentic`:** a LangGraph state machine that routes small talk to a direct answer, rewrites queries, retrieves with the advanced hybrid pipeline, grades relevance, generates, runs an LLM groundedness check, and can retry or fall back to web search. It is bounded: defaults are up to 3 retrieval passes (1 initial + 2 retries), 2 generation passes (1 initial + 1 retry), and `AGENT_TOTAL_TIMEOUT_S=90`. `allow_web_fallback: false` returns an honest "not found" instead of searching the web.

`search_mode: "web"` is a separate explicit web-search mode. It bypasses the document corpus and answers from live DuckDuckGo results; it is not RAG over ingested documents and does not produce document citations. Web results can be wrong, truncated, rate-limited, or unavailable.

Example:

```bash
curl -X POST http://localhost:8080/api/chat \
  -H "Content-Type: application/json" \
  -d '{"query": "What is retrieval-augmented generation?", "mode": "agentic", "chat_id": "chat-1"}'
```

Request body fields include `query`, `chat_history`, `language`, `search_mode` (`"pdf"` or `"web"`), `mode` (`"naive"`, `"advanced"`, or `"agentic"`), `allow_web_fallback`, and `chat_id` (required, trimmed, and non-blank for `search_mode: "pdf"`; the reserved value `__legacy__` is rejected). Responses include `answer`, `sources`, `citations`, `suggestions`, `trace`, `latency_ms`, `usage`, and the resolved `mode`. `usage` includes `llm_calls` and `retries`; agentic responses may also include `grounded`, `unverified`, and `fallback_used`.

Agentic guardrails: structured JSON parsing retries once for router/rewriter/grader/checker nodes. The groundedness check is an LLM-as-judge heuristic; a `grounded: true` result does not prove factual correctness, and an unverified answer can still be returned with a warning when retries are exhausted.

```mermaid
flowchart LR
  A[analyze] -->|direct| D[direct]
  A -->|retrieve| R[rewrite]
  R --> T[retrieve]
  T --> G[grade]
  G -->|relevant| N[generate]
  G -->|retry < 2| R
  G -->|retries exhausted| F[fallback]
  N --> C[check]
  C -->|grounded| E[answer]
  C -->|retry < 2| N
  C -->|retries exhausted| E
```

## Per-Chat Document Scoping

- Private uploads (`POST /api/upload`), website scrapes (`POST /api/scrape`), and YouTube transcripts (`POST /api/youtube`) require a non-empty `chat_id`. The API trims surrounding whitespace, rejects blank/whitespace-only values, and uses the same normalized value for ingestion and retrieval.
- A chat retrieves only global chunks (`chat_id` empty/`null`, such as the bundled `research-papers/` corpus) plus chunks whose normalized `chat_id` exactly matches the requesting chat. `__legacy__` is a reserved chat ID: the API rejects it as a request ID and retrieval always hides chunks carrying it.
- The same file uploaded in two different chats is stored as two distinct scoped chunk sets; uploads in one chat are not visible from another.
- Legacy chunks without a `chat_id` are not treated as global. On load, a record is marked global only when its original `source`/`file_path` resolves inside the bundled `research-papers` corpus directory and its filename matches a bundled PDF. Same-named private uploads, records without usable source/path information, and otherwise ambiguous records are quarantined under `chat_id="__legacy__"` and are not retrieved by normal chats. A pre-migration backup is written next to the docstore as `faiss_index/chunks.jsonl.pre-scope.bak`.
- Deleting a chat removes only its local browser history. Its previously ingested private chunks remain as orphaned chunks hidden from other chats until you use **Wipe All**.

## Persistence, Breaking Change, and Legacy Auth Data

Chat history is guest-only and stored in the browser under `rag_guest_sessions` (the UI also merges the older temporary `rag_chat_sessions` key into it when present). There is no server-side account, session, or chat storage.

The account system was removed. The old `/api/auth/*` and `/api/chats*` endpoints no longer exist (they return 404). If you used accounts, this is a breaking change: server-side saved chats are no longer reachable through the app, and old account flows will not work. Guest browser history is unaffected.

For backup safety, an existing `auth.sqlite3` file is deliberately left untouched and is not read, migrated, or deleted by the app. Its `.gitignore`/`.dockerignore` entries are kept as legacy safety entries so the file is not committed or baked into Docker images. Back it up or remove it manually if you no longer need it.

## Wipe All

`POST /api/wipe` is destructive. It resets in-memory state and deletes the persisted index directory (including the bundled `research-papers/` index, all private uploads/scrapes/YouTube chunks, and any orphaned chunks) plus the temporary `dataset/` upload directory. The UI also clears the local chat list and recreates a fresh chat only after the backend wipe succeeds. If the backend request fails, local chats are left in place.

## Configuration

All settings are read once by `app/config.py` at process start. Rate limiting is **off** unless `RATE_LIMIT_ENABLED=true`. `DEMO_MODE=true` makes mutating endpoints return `403` (upload, scrape, YouTube, wipe); `/api/scrape` only accepts absolute `http://` or `https://` URLs with a hostname.

| Variable | Default | Purpose |
|---|---|---|
| `GROQ_API_KEY` | required for Groq | Groq chat generation, grading, groundedness checks, summaries, titles, vision, and scrape guard |
| `GROQ_MODEL` | `qwen/qwen3.8-27b` | Groq chat model name |
| `LLM_PROVIDER` | `groq` | Startup chat provider (`groq` or `nvidia`) |
| `NVIDIA_API_KEY` | required for NVIDIA | NVIDIA NIM API key; never sent to the browser |
| `NVIDIA_BASE_URL` | `https://integrate.api.nvidia.com/v1` | NVIDIA NIM endpoint |
| `NVIDIA_MODEL` | `nvidia/nemotron-3.5-super-vl-120b-a12b` | Default NVIDIA NIM chat model |
| `FRONTEND_ORIGINS` | `http://localhost:5173,http://127.0.0.1:5173` | Comma-separated CORS allowlist |
| `RATE_LIMIT_ENABLED` | `false` | Enable per-IP token-bucket rate limiting (`true`, `1`, `yes`, `on`) |
| `RATE_LIMIT_PER_MINUTE` | `30` | Per-IP bucket capacity/refill rate when rate limiting is enabled |
| `RATE_LIMIT_MAX_KEYS` | `10000` | Maximum tracked client IPs before eviction |
| `RATE_LIMIT_IDLE_TTL_S` | `600` | Idle seconds before a client bucket is evicted |
| `DEMO_MODE` | `false` | Return `403` for upload, scrape, YouTube, and wipe endpoints |
| `MAX_UPLOAD_MB` | `25` | Maximum PDF upload size (multipart framing adds a 1 MiB allowance to the body limit) |
| `MAX_QUERY_CHARS` | `4000` | Maximum chat query length |
| `MAX_CHAT_HISTORY_CHARS` | `50000` | Maximum chat history length (UI sends the most recent messages within this budget) |
| `RETRIEVAL_TOP_N` | `20` | Dense/BM25 candidate count and fused candidate cap |
| `RERANK_FINAL_K` | `8` | Final cross-encoder document count |
| `AGENT_MAX_RETRIEVAL` | `2` | Retrieval retries after the initial pass (3 total by default) |
| `AGENT_MAX_GENERATION` | `2` | Total generation/check passes before returning an unverified answer |
| `AGENT_TOTAL_TIMEOUT_S` | `90` | Cooperative agent timeout (also used as Groq request timeout) |
| `MIN_RELEVANT_CHUNKS` | `1` | Relevant chunks required after grading to proceed to generation |
| `RENDER` | unset | Skips PDF auto-summary to save memory on Render |
| `LOG_LEVEL` | `INFO` | Python logging level |
| `VITE_API_URL` | `http://localhost:8080` | Frontend API base URL (build-time Vite variable) |

### Switching LLM providers from the app

Open **Settings → LLM provider** and choose **Groq** or **NVIDIA NIM**, then pick a model. The selection is stored in the browser and applied to the backend for subsequent requests. Providers without a configured API key are disabled.

API keys are read only by the backend and are never stored in the browser:

- **Groq:** set `GROQ_API_KEY` in the repo-root `.env` file.
- **NVIDIA NIM:** create a key at [build.nvidia.com](https://build.nvidia.com/), then add `NVIDIA_API_KEY=nvapi-...` to the repo-root `.env` file and restart the backend. The default NVIDIA model is `nvidia/nemotron-3.5-super-vl-120b-a12b`; `NVIDIA_MODEL` can override it.

For Azure Container Apps, add the key as a secret and reference it as `NVIDIA_API_KEY` on the `rag-backend` app, then restart/update the revision.

`CORPUS_DIR` is a fixed config constant in `app/config.py` pointing at `<repo>/research-papers`; it is not an environment variable. Embedding model `BAAI/bge-small-en-v1.5` and reranker model `cross-encoder/ms-marco-MiniLM-L-6-v2` are also fixed in config.

**Rate limiting details (only when enabled):** when `RATE_LIMIT_ENABLED=true`, the backend enforces a shared per-IP in-memory token bucket across chat, upload, scrape, YouTube, vision, and title requests. The limiter is process-local, so multi-worker deployments would not share buckets. Behind a reverse proxy, `request.client.host` is the proxy's address unless the proxy is trusted. Set Uvicorn's `--proxy-headers --forwarded-allow-ips <proxy-ip>` (or the `FORWARDED_ALLOW_IPS` environment variable) only for the exact proxy addresses that can reach the app; never trust `X-Forwarded-For` from arbitrary clients.

## Docker and Hugging Face Spaces

Build and run the API with the bundled Dockerfile:

```bash
docker build -t agentic-rag .
docker run -p 8080:8080 --env-file .env agentic-rag
```

The image uses Python 3.11, installs `requirements.txt`, pre-downloads the embedding model and reranker at build time (`python pre_download.py`), and serves `app.main:app` on port 8080. It contains the API only; run the React frontend separately with `npm run dev` (or your own static build).

For Hugging Face Spaces, create a **Docker** Space and push this repository; set secrets/environment variables such as `GROQ_API_KEY` in the Space settings. The Space must expose port 8080 (set `app_port: 8080` in the Space README metadata if the default 7860 is used). The `auth.sqlite3*` ignore entries in `.gitignore`/`.dockerignore` are retained only as legacy safety, so an old local database is not committed or copied into the image.

## How RAG Works Here

1. **Ingestion:** PDFs are extracted with PyMuPDF, websites with BeautifulSoup, and YouTube links with transcript extraction. Text is split into overlapping chunks and given deterministic metadata (`chunk_id`, `source_file`, `page`, `ordinal`, `content_hash`, and `chat_id` for private sources).
2. **Storage:** Chunks are embedded with FastEmbed (`BAAI/bge-small-en-v1.5`) into a local FAISS index. The same chunks and metadata are persisted in `faiss_index/chunks.jsonl`, which is the source of truth for the docstore and BM25 index.
3. **Retrieval:** Naive mode does dense top-3. Advanced and agentic modes run dense + BM25 retrieval scoped to the chat, fuse rankings with RRF, and rerank with a local cross-encoder.
4. **Generation:** The LLM receives retrieved excerpts and optional chat history and is instructed to answer from the context and cite sources. It can still make mistakes, ignore instructions, or be misled by text inside documents; citations and groundedness checks reduce but do not eliminate this risk.
