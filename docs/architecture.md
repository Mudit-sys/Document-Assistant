# Architecture: Personal RAG Research Assistant

This document describes the current application architecture. It is a personal local research assistant with no accounts, no sign-in, and no server-side chat storage. Browser chats are kept in `localStorage` under `rag_guest_sessions`. The system is not a production multi-user service, and generated answers can still be wrong or ungrounded even when retrieval and citations behave as intended.

## High-Level Flow

```mermaid
flowchart TD
    subgraph Client["Browser (React + Vite)"]
        UI["Dashboard / chat UI"]
        LS[("localStorage: rag_guest_sessions")]
        UI <--> LS
    end

    subgraph API["FastAPI app (app.main)"]
        Chat["POST /api/chat"]
        Ingest["POST /api/upload, /api/scrape, /api/youtube"]
        Wipe["POST /api/wipe"]
        Misc["GET /api/metrics, POST /api/title, POST /api/vision"]
        Guards["Optional rate limit + DEMO_MODE + upload body limit"]
    end

    subgraph Shared["Process-wide BrainState (lazy-loaded)"]
        FAISS[("FAISS index")]
        JSONL[("chunks.jsonl docstore")]
        BM25[("In-memory BM25")]
        Models["FastEmbed embeddings + Groq LLM + cross-encoder"]
    end

    subgraph Pipelines["Request-scoped RAG pipelines"]
        Naive["naive: dense top-3"]
        Advanced["advanced: dense + BM25 + RRF + rerank"]
        Agentic["agentic: LangGraph state machine"]
    end

    Web["Explicit web search / web fallback (DuckDuckGo)"]
    Telemetry["Structured JSON telemetry"]

    UI -->|"chat_id, mode, query, history"| Chat
    UI -->|"chat_id + file/url/YouTube"| Ingest
    UI -->|"Wipe All"| Wipe
    Guards --> Chat
    Guards --> Ingest

    Ingest -->|"chunk metadata incl. chat_id"| FAISS
    Ingest --> JSONL
    Ingest -.->|"BM25 invalidated"| BM25

    Chat --> Naive
    Chat --> Advanced
    Chat --> Agentic
    Naive --> FAISS
    Advanced --> FAISS
    Advanced --> BM25
    Advanced --> Models
    Agentic --> Advanced
    Agentic --> Models
    Agentic -.->|"bounded fallback"| Web
    Chat -.->|"string-triggered fallback for naive/advanced"| Web

    Chat -->|"answer, sources, citations, suggestions, trace, usage"| UI
    Chat --> Telemetry
    Wipe -->|"deletes faiss_index/ and dataset/; resets brain"| Shared
```

The browser owns chat persistence. For each request it sends the active `chat_id`, query text, a character-budgeted slice of that chat's history, the selected mode, and language settings. The server keeps only reading-model state and document storage; it writes no chat database.

## Ingestion and Storage

### Sources

- **PDF upload** (`POST /api/upload`): requires multipart `file` plus non-empty `chat_id`. The file is temporarily written to `dataset/`, extracted with `PyMuPDFLoader`, chunked (500 chars / 50 overlap), tagged with `chat_id` and deterministic metadata, appended to the index, then the temporary PDF is deleted. On non-Render setups a short LLM executive summary is generated from the first new chunks and returned.
- **Website scrape** (`POST /api/scrape`): requires `link` and a chat scope. Only absolute `http://` or `https://` URLs with a hostname are accepted. HTML is fetched with `requests` (10 s timeout), cleaned with BeautifulSoup, chunked (800 / 150), and tagged with `chat_id`.
- **YouTube transcript** (`POST /api/youtube`): requires `link` and `chat_id`. Transcript text is fetched via `youtube-transcript-api`, chunked (800 / 150), and tagged with `chat_id`. Only transcript text is indexed, not audio or video.
- **Bundled corpus rebuild** (`scripts/ingest_corpus.py`): extracts PDFs from `research-papers/` (`CORPUS_DIR`), chunks them (default 1000 / 200), and rebuilds FAISS + `chunks.jsonl`. Bundled chunks are global (no private `chat_id`).

For all private ingestion routes, the API trims surrounding whitespace from `chat_id`, rejects blank/whitespace-only values, and uses the same normalized value for chunk metadata and later retrieval. `__legacy__` is a reserved chat ID and is rejected as a request scope.

### Chunk metadata and docstore

Every chunk receives deterministic metadata in `app/ingestion/metadata.py`:

- `chunk_id`: `sha1:<16 hex>` derived from `source_file`, `page`, and normalized text. Private chat scoping includes the chat scope in chunk identity so identical files uploaded in different chats remain distinct, while bundled global chunk IDs stay stable.
- `source_file`, `page`, `ordinal`, and `content_hash`.
- `chat_id`: empty/`null` for global chunks; the normalized browser chat ID for private uploads, scrapes, and YouTube transcripts; `__legacy__` for quarantined unknown legacy chunks. `__legacy__` is reserved and never a valid request scope.

`faiss_index/chunks.jsonl` is the persistent source of truth for chunk text and metadata. `faiss_index/index.faiss` and `index.pkl` hold the FAISS vectors. On load, `load_store` reconciles FAISS documents against JSONL records and can rebuild missing/stale docstore records from the FAISS index. BM25 is never persisted; it is built lazily in memory from `brain.docstore` and invalidated on ingestion or reset.

### Per-chat scoping and legacy migration

Retrieval visibility is defined by `app/retrieval/scope.py`:

- Global chunks (`chat_id` empty/`None`) are visible to every chat.
- Private chunks are visible only when their normalized `chat_id` exactly matches the request's normalized `chat_id`.
- Chunks missing a `chat_id` key are treated as unknown legacy and hidden from normal chats.
- `__legacy__` is a reserved chat ID: the API rejects it as a request scope, and chunks carrying it are always hidden from retrieval.

Chat IDs are trimmed consistently, and PDF chat plus private ingestion require a non-blank value. On loading an existing docstore, a legacy record is marked global only when its original `source`/`file_path` resolves inside the bundled `research-papers` corpus directory and its filename matches a bundled PDF. Same-named private uploads, records without usable source/path information, and otherwise ambiguous records are quarantined with `chat_id="__legacy__"`. Before rewriting, the pre-migration docstore is backed up as `faiss_index/chunks.jsonl.pre-scope.bak`. Dense retrieval fetches enough candidates before filtering (so other chats' chunks cannot crowd out visible results), and BM25 filters eligible chunk positions before slicing to top-k. Deleting a chat removes only its browser history; its private chunks remain orphaned and hidden from other chats until **Wipe All** deletes the index directory.

## Request-Scoped Pipelines

All three modes share one `PipelineRequest` / `PipelineResult` contract (`app/pipelines/base.py`) and return `answer`, `suggestions`, `citations`, `trace`, `latency_ms`, and `usage`. The API layer converts citations into backward-compatible `sources`.

| Mode | Retrieval | Generation | Groundedness / retries | Typical LLM calls |
|---|---|---|---|---|
| `naive` | Dense FAISS top-3, chat-scoped | One prompt with raw context + history; no inline citation markers | No built-in check; API may trigger string-based web fallback | 1 |
| `advanced` | Dense top-20 + BM25 top-20 → RRF to 20 → cross-encoder rerank to 4, all chat-scoped | One prompt with `[C1]`…`[C4]` rendered context; citations parsed from markers used (fallback to retrieved set) | No built-in check; API may trigger string-based web fallback | 1 |
| `agentic` | Uses the same advanced hybrid retrieval, chat-scoped | LangGraph: analyze → rewrite → retrieve → grade → generate → check; bounded retries and optional web fallback | LLM grader + LLM groundedness checker; retries capped; may return unverified answer | Multiple (router, rewriter, grader, generator, checker, optional fallback) |

### Agentic workflow

The agentic pipeline (`app/pipelines/agentic/`) is a fixed LangGraph workflow, not an open-ended autonomous agent:

1. **analyze** routes small talk to **direct** (one LLM call, no citations, no groundedness check) or document questions to **rewrite**.
2. **rewrite** turns the question plus chat history into a standalone retrieval query; on retry it also sees grader reasons.
3. **retrieve** calls the shared hybrid retrieval pipeline and records compact candidate counts in the trace.
4. **grade** asks an LLM to mark each candidate relevant/irrelevant. Default `MIN_RELEVANT_CHUNKS=1`. If insufficient chunks are relevant, it retries up to `AGENT_MAX_RETRIEVAL=2` times after the initial pass (3 retrieval passes max), then routes to **fallback**.
5. **generate** renders `[C#]` context and generates an answer. After a failed groundedness check it uses a stricter prompt with the unsupported claims.
6. **check** runs an LLM groundedness judge against the question, answer, and the same rendered context. If ungrounded, it retries generation while `generation_attempts < AGENT_MAX_GENERATION` (2 total generate/check passes by default). When exhausted, the answer is returned with `usage.unverified=true` and `grounded=false` rather than hidden.
7. **fallback** runs when retrieval retries are exhausted. If `allow_web_fallback` is true it searches DuckDuckGo and generates from the first ~3000 characters of results, returning a web source/citation. Otherwise, or if web search/generation fails, it returns `"I don't know based on the provided documents."` with no citations.

Guardrails: the outer wrapper enforces `AGENT_TOTAL_TIMEOUT_S=90` via a worker thread and cancellation event; timeout/error returns an honest fallback answer with a trace entry. Structured JSON nodes retry parsing once (`invoke_json`). The groundedness check is an LLM-as-judge heuristic and a mitigation, not proof of factual correctness or a guarantee against hallucinations. Grounding can fail silently, and a `grounded=true` verdict can still be wrong.

### Citations, trace, and usage

- **Citations:** Advanced and agentic generation render retrieved documents as `[C1]`, `[C2]`, etc. `parse_citations` keeps only markers actually referenced in the answer; if none are found it falls back to exposing the retrieved citations. Naive mode returns all top-3 retrieved chunks as citations without inline markers. Public citations include `chunk_id`, `source_file`, `page`, `excerpt`, and `score` (no internal marker field). `sources` in the API response is derived from citations for UI compatibility.
- **Trace:** Each pipeline returns step entries (`step`, `decision`, optional `latency_ms`, `detail`). Naive reports a single `retrieve` step. Advanced reports `dense`, `sparse`, `rrf`, `rerank`, and `generate` (with fallback decisions if sparse/rerank degrade). Agentic reports `analyze`, `rewrite`, `retrieve`, `grade`, `generate`, `check`, `fallback`, `direct`, and error/timeout entries as applicable. API-level web fallback appends a `web_fallback` trace step.
- **Usage:** `usage` reports `llm_calls` and `retries`; agentic can add `grounded`, `unverified`, and `fallback_used`. `latency_ms` is measured at the API boundary.

### Web search and fallback

Two web paths exist, both separate from RAG over the ingested corpus:

- **Explicit web mode** (`search_mode: "web"`): bypasses the document pipeline, queries DuckDuckGo, and generates an answer from live results. It returns `mode: "web"`, empty document citations, and a web source; it still requires the app to be configured with a Groq key.
- **Naive/advanced string-triggered fallback**: if `allow_web_fallback` is true and the answer contains "don't know" or "not present in the context", the API calls DuckDuckGo, generates a web answer, drops document citations/sources, and appends a trace entry. Agentic mode uses its graph `fallback` node instead of this post-step.

Web search output is subject to provider rate limits, outages, and unreliable snippets, and its generated answer can be wrong.

## API Surface and Shared State

- **`app/main.py`** assembles FastAPI, CORS, upload body-limit middleware, a single in-memory `RateLimiter`, and routers for chat, ingestion, misc, and vision.
- **`app/state.py`** owns the single process-wide `BrainState` (vector store, docstore, BM25 cache, naive chain, compiled agentic graph). It lazy-loads FAISS/docstore on the first request that needs them. The loaded index and models are shared by all browser sessions.
- **`POST /api/chat`** validates Pydantic `ChatRequest` fields, trims and requires a non-blank `chat_id` when `search_mode="pdf"` (rejecting reserved `__legacy__`), dispatches to the selected pipeline, applies naive/advanced web fallback, records telemetry, and returns the unified response.
- **`POST /api/wipe`** is destructive: it resets `BrainState` and deletes `faiss_index/` (including the bundled corpus) and `dataset/`. The UI clears local chats only after the backend returns success.
- **`GET /api/metrics`** reports uptime, vector count, temporary PDF count, and model label; **`POST /api/title`** creates a short chat title; **`POST /api/vision`** sends a base64 image to Groq's vision completion endpoint.
- Removed account endpoints (`/api/auth/*`, `/api/chats*`) return 404. An old `auth.sqlite3` is deliberately left untouched and ignored for backup safety.

## Local Guest Persistence

The React frontend stores chat sessions (`id`, `name`, `messages`) in browser `localStorage` under `rag_guest_sessions`. It also merges a legacy temporary key once and retires it only after the merged store is safely written. Request history is built from the session's latest messages within `MAX_CHAT_HISTORY_CHARS` (50000) rather than relying on stale React state. Since storage is browser-local, clearing site data or switching browsers loses chats; there is no server-side backup or multi-device sync. Ingestion and follow-up requests capture their originating chat ID before awaiting network calls so switching chats mid-upload cannot reassign chunks or messages.

## Telemetry, Rate Limiting, and Demo Mode

- **Telemetry** (`app/telemetry.py`): best-effort structured JSON lines (`event: rag_request`) logged per completed chat request with mode, latency, LLM calls, retries, unverified flag, and fallback flag. Logging failures never fail the request.
- **Rate limiting** (`app/rate_limit.py`): disabled by default. When `RATE_LIMIT_ENABLED=true`, a process-local in-memory token bucket applies per client IP and is shared across chat, upload, scrape, YouTube, vision, and title endpoints. Capacity/refill is `RATE_LIMIT_PER_MINUTE` (default 30), with `RATE_LIMIT_MAX_KEYS` and `RATE_LIMIT_IDLE_TTL_S` controlling bucket eviction. A 429 is returned when exhausted. Because it is process-local, multiple workers do not share buckets. If deployed behind a reverse proxy, correctly trust only the exact proxy address via Uvicorn proxy-header settings; otherwise all clients may share the proxy bucket.
- **Demo mode** (`app/demo.py`): disabled by default. `DEMO_MODE=true` makes upload, scrape, YouTube, and wipe return 403 before doing work, leaving a read-only query demo. Scrape URL validation rejects non-http(s) targets with 422.
- **Upload limits** (`app/upload_limit.py`): middleware rejects request bodies above `MAX_UPLOAD_MB` plus 1 MiB multipart allowance; a post-write check enforces the exact file size. `MAX_QUERY_CHARS` and `MAX_CHAT_HISTORY_CHARS` bound chat inputs.

## Configuration

Settings live in `app/config.py` (`python-dotenv` loads `.env`). Key environment variables: `GROQ_API_KEY`, `GROQ_MODEL` (default `qwen/qwen3.8-27b`), `LLM_PROVIDER` (default `groq`), `NVIDIA_API_KEY`, `NVIDIA_BASE_URL`, `NVIDIA_MODEL` (default `nvidia/nemotron-3.5-super-vl-120b-a12b`), `FRONTEND_ORIGINS`, `RATE_LIMIT_ENABLED` (default false), `RATE_LIMIT_PER_MINUTE`, `RATE_LIMIT_MAX_KEYS`, `RATE_LIMIT_IDLE_TTL_S`, `DEMO_MODE` (default false), `MAX_UPLOAD_MB`, `MAX_QUERY_CHARS`, `MAX_CHAT_HISTORY_CHARS`, `RETRIEVAL_TOP_N`, `RERANK_FINAL_K`, `AGENT_MAX_RETRIEVAL`, `AGENT_MAX_GENERATION`, `AGENT_TOTAL_TIMEOUT_S`, `MIN_RELEVANT_CHUNKS`, `RENDER`, and `LOG_LEVEL`. Fixed model choices are FastEmbed `BAAI/bge-small-en-v1.5` for embeddings and `cross-encoder/ms-marco-MiniLM-L-6-v2` for reranking; `CORPUS_DIR` is the fixed `research-papers/` path.

## Deployment Shape

The Dockerfile builds a Python 3.11 API-only image: installs `requirements.txt`, pre-downloads the embedding and reranker models with `pre_download.py`, and runs Uvicorn on port 8080. The React frontend is served separately (Vite dev server or static build). The `auth.sqlite3*` entries in `.gitignore` and `.dockerignore` remain only as legacy safety so old account databases are not committed or copied into images.
