# Enterprise GenAI Research Assistant (Multi-Modal RAG Platform)

## Project Overview

This repository contains a production-grade, advanced **GenAI Research Assistant** built for complex academic literature review and multi-modal analysis. Moving far beyond standard text-based retrieval, this system leverages a fully custom **Retrieval-Augmented Generation (RAG)** architecture with integrated audio, visual, and autonomous agent capabilities.

The platform is meticulously engineered to prevent LLM hallucinations by grounding every answer in verified data, making it a critical tool for researchers, scientists, and academics.

## Breakthrough Features

We have completely overhauled the standard RAG pipeline to introduce state-of-the-art enterprise features:

- Voice Dictation: Optional microphone input for composing chat messages, with per-message text-to-speech playback.
- LLaVA Vision Protocol: Integrated with `llama-3.2-11b-vision` to ingest and mathematically analyze screenshots of complex academic charts, graphs, and diagrams.
- Explicit Web-Search Agent: A toggleable fallback agent mode that physically bypasses the FAISS memory banks to perform live, real-time internet queries via `duckduckgo-search`.
- YouTube & Web Scraper Ingestion: Dynamically rip and inject mathematical YouTube transcripts (`youtube-transcript-api`) or HTML website structures (`BeautifulSoup`) straight into the vector space.
- Role-Based Access Control (RBAC): Strict security tiering separating Admin (Write/Wipe Access) and Guest (Read/Chat) roles, mapped to fully decoupled LocalStorage session states.
- Universal Theme Engine: A stunning React UI powered by raw CSS variables supporting **OLED Dark**, **Glassmorphism**, and **Clinical White** environments.
- Auto-Titling Llama-3 Engine: A background pipeline automatically parses your first query to dynamically title your chat threads.

## Architecture & Tech Stack

**Backend (API & AI Inference):**

- **FastAPI:** High-performance async Python backend serving JSON-RPC endpoints.
- **LangChain (Core & Text Splitters):** Orchestration layer for RAG pipelines.
- **FAISS (Facebook AI Similarity Search):** Local vector database for instantaneous sub-millisecond semantic retrieval.
- **HuggingFace Embeddings:** Utilizing `sentence-transformers/all-MiniLM-L6-v2` for dense vector space mapping.
- **Groq LPU Engine:** Running Meta's `llama-3.1-8b-instant` and `llama-3.2-11b-vision-preview` models at 800+ tokens/second.

**Frontend (Client UI):**

- **React + Vite:** Lightning-fast, HMR-enabled client ecosystem.
- **Custom Vanilla CSS:** No Tailwind—just highly optimized, hardware-accelerated CSS animations and grid layouts.

## Setup & Execution

### 1. Initialize the Python Backend

The backend manages the heavy AI compute, memory indexing, and web agent routing.

```bash
# Set your API key and (optionally) a Groq model available to your account
export GROQ_API_KEY="your-groq-key"
export GROQ_MODEL="openai/gpt-oss-20b"

# Install dependencies
pip install fastapi uvicorn langchain langchain_core langchain_huggingface langchain_text_splitters faiss-cpu sentence-transformers groq langchain-groq youtube-transcript-api duckduckgo-search beautifulsoup4 python-multipart

# Boot the API server
python -m app.main
```

### 2. Rebuild the bundled research-paper index

The repo ships a FAISS index and a chunk docstore in `faiss_index/`. Rebuild them from the PDFs in `research-papers/` whenever the corpus or chunking changes:

```bash
python scripts/ingest_corpus.py
# optional: --corpus path --db-path faiss_index --chunk-size 1000 --chunk-overlap 200
```

This writes `faiss_index/index.faiss`, `index.pkl`, and `chunks.jsonl`. Each chunk gets a deterministic `chunk_id`, `source_file`, `page`, `ordinal`, and `content_hash`, so citation IDs stay stable across rebuilds.

### 3. Query modes

`POST /api/chat` accepts `mode`:

- `naive` (default): dense FAISS top-3 retrieval.
- `advanced`: BM25 + dense candidates fused with reciprocal rank fusion, then reranked by `cross-encoder/ms-marco-MiniLM-L-6-v2` (top 20 → top 4).
- `agentic`: a LangGraph state machine that routes greetings, rewrites queries, grades retrieval relevance, generates with citations, checks groundedness, and retries within hard caps. Set `allow_web_fallback: false` to return an honest "not found" instead of searching the web.

```bash
curl -X POST http://localhost:8080/api/chat \
  -H "Content-Type: application/json" \
  -d '{"query": "What is retrieval-augmented generation?", "mode": "agentic"}'
```

Advanced mode adds `rank_bm25` (see `requirements.txt`). The reranker is downloaded on first use; `python pre_download.py` pre-fetches it for Docker builds. `POST /api/chat` responses include `citations`, `trace`, `latency_ms`, and `usage` alongside `answer`, `sources`, and `suggestions`.

Agentic guardrails: up to 3 retrieval passes (1 initial + 2 retries), up to 2 generation passes (1 initial + 1 retry), `AGENT_TOTAL_TIMEOUT_S=90`, and structured JSON parsing with one retry. The `trace` field shows each node's decision.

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

### 4. Launch the React GUI

The frontend handles the Typewriter streaming, Voice Synthesizer, and RBAC authentication.

```bash
cd frontend
npm install
npm run dev
```

Navigate to `http://localhost:5173`. Use **Log in** or **Sign up** in the sidebar to access an account, or continue as a guest. Accounts currently identify the user but do not provide separate chat storage or restrict the existing API endpoints.

### Account Storage and Deployment

Sign-up stores usernames and scrypt password hashes in the SQLite database at `auth.sqlite3`. Signed-in chat sessions are stored in the same database and every chat read/update/delete is scoped to its owner; guest chat history stays in the browser. The database file is excluded from Git. On a hosted deployment, set `AUTH_DB_PATH` to a file on a persistent disk so accounts and chats survive redeploys.

The default frontend origins are `http://localhost:5173` and `http://127.0.0.1:5173`. Set `FRONTEND_ORIGINS` to a comma-separated allowlist for production. HTTPS deployments should set `AUTH_COOKIE_SECURE=true`. If the frontend and API are on different sites, also set `AUTH_COOKIE_SAMESITE=none`; this requires HTTPS and secure cookies.

## Docker and Hugging Face Spaces

Build and run the API with the bundled Dockerfile:

```bash
docker build -t agentic-rag .
docker run -p 8080:8080 --env-file .env agentic-rag
```

The image pre-downloads the embedding model and reranker at build time, then serves `app.main:app` on port 8080. For Hugging Face Spaces, create a **Docker** Space and push this repository; set the secrets/environment variables below in the Space settings. The Space must expose port 8080 (set `app_port: 8080` in the Space README metadata if the default 7860 is used).

| Variable | Default | Purpose |
|---|---|---|
| `GROQ_API_KEY` | required | Chat generation, grading, and groundedness checks |
| `GROQ_MODEL` | `openai/gpt-oss-20b` | Groq model name |
| `AUTH_DB_PATH` | `auth.sqlite3` | Use a path on a persistent disk for accounts/chats |
| `FRONTEND_ORIGINS` | localhost:5173 | Comma-separated allowed browser origins |
| `AUTH_COOKIE_SECURE` | `false` | Set `true` on HTTPS deployments |
| `AUTH_COOKIE_SAMESITE` | `lax` | Use `none` (with secure cookies) for cross-site frontend/API |
| `RATE_LIMIT_PER_MINUTE` | `30` | Per-IP limit for LLM/ingestion endpoints |
| `RATE_LIMIT_MAX_KEYS` | `10000` | Maximum tracked client IPs before eviction |
| `RATE_LIMIT_IDLE_TTL_S` | `600` | Idle seconds before a client bucket is evicted |
| `MAX_UPLOAD_MB` | `25` | Maximum PDF upload size |
| `MAX_QUERY_CHARS` | `4000` | Maximum chat query length |
| `MAX_CHAT_HISTORY_CHARS` | `50000` | Maximum chat history length (the UI keeps the most recent messages within this budget) |
| `AGENT_MAX_RETRIEVAL` | `2` | Retries after the initial retrieval (3 total) |
| `AGENT_MAX_GENERATION` | `2` | Retries after the initial generation (2 total) |
| `AGENT_TOTAL_TIMEOUT_S` | `90` | Cooperative agent timeout |

Rate limiting is per client IP and shared across chat, upload, scrape, YouTube, vision, and title requests (one bucket per IP). Behind a reverse proxy, `request.client.host` is the proxy's address unless Uvicorn is configured to trust proxy headers. Set `--proxy-headers --forwarded-allow-ips <proxy-ip>` on the Uvicorn command line (or the equivalent `FORWARDED_ALLOW_IPS` env var) only for the exact proxy addresses that can reach the app; never trust `X-Forwarded-For` from arbitrary clients.

## The Science: RAG Implementation

This architecture is originally inspired by:

> **"Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks"** (Lewis et al., NeurIPS 2020)

By combining **parametric memory** (the pre-trained weights of Llama 3) with **non-parametric memory** (our FAISS dynamic vector database), the system actively forces the LLM to read its own retrieved source texts before speaking. If the answer does not exist mathematically within the vector constraints, the system is instructed to explicitly refuse to answer, guaranteeing zero hallucinations during PDF queries.
