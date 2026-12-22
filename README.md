# Document Assistant

A local-first, multi-source **Document Assistant** for chatting with PDFs, websites, and YouTube transcripts. It combines a FastAPI retrieval backend with a React/Vite browser UI, source citations, per-chat document scoping, and three RAG strategies.

The PDFs in `research-papers/` are **sample content**, not the product's boundary. They provide a ready-to-query starting corpus; you can add your own documents and web sources, or replace the bundled corpus entirely.

> **Local/personal by design:** there are no accounts or server-side chat database. Chat history lives in the browser, while the document index is shared by the backend process. This is not a production multi-tenant service.

## Features

- **Multiple ingestion paths:** attach PDFs, paste a website URL into chat, or use the YouTube button to request transcript indexing (subject to transcript/API availability; see the YouTube caveat below).
- **Three document RAG modes:** `naive` dense retrieval, `advanced` hybrid retrieval with reranking, and bounded `agentic` LangGraph retrieval with grading and groundedness checks.
- **Explicit web search:** ask DuckDuckGo-backed questions without using the document index, or allow a fallback when document answering is insufficient.
- **Citations and diagnostics:** responses include citations/sources, retrieval or agent traces, latency, and LLM-call/retry usage. Advanced and agentic prompts use `[C1]`-style markers; the UI exposes expandable citation and trace panels.
- **Per-chat document scope:** private PDFs, pages, and transcripts are tagged with the active browser chat ID. The bundled corpus is shared globally.
- **Browser-local history:** chats, provider/model selection, and theme preference are stored in `localStorage`; no sign-in is required.
- **Document workflow UI:** PDF attachment and in-browser preview, follow-up suggestions, Markdown answers, chat export, language selection, speech dictation/synthesis where supported, and a diagnostics panel.
- **Optional chart/vision analysis:** upload an image through **Analyze Chart** to call Groq's vision API. This is separate from document indexing.
- **Responsive generation UX:** stop an in-flight chat request, stop the typewriter animation to reveal the full answer, and use **Jump to bottom** after scrolling away from the latest message.
- **Operational guardrails:** configurable PDF/query/history limits, optional per-IP rate limiting, and a read-only demo mode for document mutation endpoints.

## Architecture

```text
React + Vite browser
  |  chats/settings in localStorage
  |  PDF / URL / YouTube / image / question
  v
FastAPI (app.main)
  |-- ingestion: PyMuPDF, BeautifulSoup, youtube-transcript-api
  |       -> chunks + metadata -> FastEmbed -> FAISS + chunks.jsonl
  |
  |-- /api/chat
  |     |-- naive:    dense FAISS top-3 -> LLM
  |     |-- advanced: dense + BM25 -> RRF -> cross-encoder rerank -> LLM
  |     |-- agentic:  LangGraph analyze/rewrite/retrieve/grade/generate/check
  |     `-- web:      DuckDuckGo results -> LLM
  |
  `-- optional web fallback and Groq vision
```

| Layer | Technology and role |
|---|---|
| Backend | **FastAPI**, Uvicorn, Pydantic; routers assembled in `app/main.py` |
| Orchestration | **LangChain** for model/prompt chains and **LangGraph** for the bounded agentic workflow |
| Embeddings | **FastEmbed** with fixed model `BAAI/bge-small-en-v1.5` |
| Vector/sparse retrieval | **FAISS** plus **BM25** (`rank_bm25`) over the JSONL docstore |
| Fusion/reranking | Reciprocal-rank fusion (RRF), then `cross-encoder/ms-marco-MiniLM-L-6-v2` via `sentence-transformers` |
| Generation | **Groq** via `langchain-groq`; optional **NVIDIA NIM** via `langchain-nvidia-ai-endpoints` |
| Ingestion | PyMuPDF for PDFs, BeautifulSoup for HTML, `youtube-transcript-api` for transcripts, `ddgs` for DuckDuckGo |
| Frontend | **React 19**, **Vite 8**, React Router, React Markdown, custom CSS |
| Persistence | FAISS files plus `faiss_index/chunks.jsonl` on the backend; browser `localStorage` for chats/settings |

The backend lazy-loads its index and models. FAISS and the JSONL docstore are persistent; the BM25 index is built in memory, invalidated after ingestion, and rebuilt lazily when needed. `chunks.jsonl` is the source of truth for chunk text and metadata.

### RAG and search modes

| Mode | Behavior | LLM calls / fallback |
|---|---|---|
| `naive` | Chat-scoped dense FAISS retrieval of the top 3 chunks, then one grounded prompt. Citations are the retrieved chunks; no inline markers are required. | Normally 1. The API can invoke web fallback when enabled and the answer contains a configured “don't know” phrase. |
| `advanced` | Chat-scoped dense top-20 + BM25 top-20, fused with RRF to 20 candidates, then cross-encoder reranked to up to 8 by default. | Normally 1, with the same API-level web fallback behavior. |
| `agentic` | A fixed LangGraph workflow: analyze, rewrite, retrieve with the advanced pipeline, grade relevance, generate, and check groundedness. Small talk can take a direct route. | Multiple. Retrieval/generation retries are bounded and an unverified answer can be returned with a warning. |
| Explicit web (`search_mode: "web"`) | Bypasses document retrieval, searches DuckDuckGo, and answers from live result text. Returns `mode: "web"` and no document citations. | 1 generation call; web snippets can be truncated or unavailable. |

Agentic mode defaults to at most **3 retrieval passes** (initial + 2 retries) and **2 generation/check passes**, with a 90-second cooperative timeout. Its groundedness judge is an LLM heuristic, not proof of correctness. For RAG requests, `allow_web_fallback: false` disables web fallback; the UI displays the fallback toggle for agentic mode.

## Quick start

### Prerequisites

- **Python 3.11+** recommended; the Docker image uses Python 3.11.
- **Node.js** `^20.19.0` or `>=22.12.0` for the installed Vite 8 toolchain.
- A **Groq API key**, or an **NVIDIA NIM API key** if you select the NVIDIA provider.
- Network access on first run if the FastEmbed embedding model and cross-encoder are not already cached.

### 1. Configure and start the backend

From the repository root:

```bash
python -m venv .venv
```

Activate it:

```bash
# macOS / Linux
source .venv/bin/activate

# Windows PowerShell
.venv\Scripts\Activate.ps1
```

Install dependencies and create a repo-root `.env` file:

```bash
python -m pip install -r requirements.txt
```

Minimal Groq configuration:

```dotenv
GROQ_API_KEY=your-groq-api-key

# Optional override. The code default is qwen/qwen3.8-27b;
# this example selects another model listed in app/config.py.
GROQ_MODEL=llama-3.3-70b-versatile

# Optional; groq is already the default.
LLM_PROVIDER=groq
```

To use NVIDIA NIM instead:

```dotenv
LLM_PROVIDER=nvidia
NVIDIA_API_KEY=your-nvidia-api-key

# Optional overrides:
# NVIDIA_MODEL=nvidia/nemotron-3.5-super-vl-120b-a12b
# NVIDIA_BASE_URL=https://integrate.api.nvidia.com/v1
```

Never commit `.env` or real keys. Restart the backend after changing provider credentials or startup configuration.

Start the API:

```bash
python -m app.main
```

The API listens on `http://localhost:8080`. Interactive FastAPI documentation is available at `http://localhost:8080/docs`. The compatibility entrypoint `python server.py` also works, but `app.main` is the primary application.

### 2. Start the React frontend

In a second terminal:

```bash
cd frontend
npm install
npm run dev
```

Open `http://localhost:5173`. The frontend calls `http://localhost:8080` by default. To target another backend, set `VITE_API_URL` before starting/building Vite:

```bash
# macOS / Linux
export VITE_API_URL=http://localhost:8080
npm run dev
```

```powershell
# Windows PowerShell
$env:VITE_API_URL = "http://localhost:8080"
npm run dev
```

The backend's default CORS allowlist contains `http://localhost:5173` and `http://127.0.0.1:5173`; configure `FRONTEND_ORIGINS` if you use a different origin.

### 3. Add documents and chat

1. Use the paperclip to attach a PDF and send it. The backend extracts text, indexes chunks, and normally returns a short executive summary.
2. Paste an `http://` or `https://` URL into the composer to scrape and index a web page. For a transcript, use the dedicated **YouTube** button; typing a YouTube URL into the normal composer takes the website-scrape path.
3. Select **Naive RAG**, **Advanced RAG**, **Agentic RAG**, or **Explicit Internet Search**.
4. Ask a question and inspect citations, agent/retrieval steps, and any unverified-answer warning.

Use **Settings → LLM provider/model** to switch among configured providers and models. A provider is disabled in the UI until its key is configured. This runtime selection is process-wide, not isolated per browser.

## Bundled corpus and rebuilding the index

The repository includes sample PDFs in `research-papers/` and a prebuilt index in `faiss_index/`:

```text
faiss_index/
├── index.faiss       # FAISS vectors
├── index.pkl         # FAISS metadata/docstore mapping
└── chunks.jsonl      # chunk text and citation/scope metadata
```

Rebuild from the sample corpus with:

```bash
python scripts/ingest_corpus.py
```

Available options:

```bash
python scripts/ingest_corpus.py \
  --corpus research-papers \
  --db-path faiss_index \
  --chunk-size 1000 \
  --chunk-overlap 200
```

The script loads top-level `*.pdf` files, chunks them, embeds them, and writes `index.faiss`, `index.pkl`, and `chunks.jsonl`. Corpus chunk IDs are deterministic from source/page/text metadata, so identical rebuilds retain stable citation IDs.

**Warning:** rebuilding into `faiss_index` replaces the index/docstore contents with the selected corpus. Back up the directory first if it also contains chat-scoped PDFs, websites, or transcripts. To restore only the bundled sample corpus, rerun the command above.

## Configuration reference

Defaults below come from `app/config.py`; a local `.env` can override them. Most settings are read at startup, so restart after changes.

### Providers and browser connection

| Variable | Code default | Purpose |
|---|---|---|
| `GROQ_API_KEY` | unset | Groq generation, grading, summaries, titles, and vision. Required when using Groq (the code-default provider), and always for `/api/vision`. |
| `GROQ_MODEL` | `qwen/qwen3.8-27b` | Startup Groq model when `LLM_PROVIDER=groq`. |
| `LLM_PROVIDER` | `groq` | Startup provider: `groq` or `nvidia`. |
| `NVIDIA_API_KEY` | unset | NVIDIA NIM credential; required only when using that provider. |
| `NVIDIA_BASE_URL` | `https://integrate.api.nvidia.com/v1` | NVIDIA NIM endpoint. |
| `NVIDIA_MODEL` | `nvidia/nemotron-3.5-super-vl-120b-a12b` | Startup NVIDIA model. |
| `FRONTEND_ORIGINS` | `http://localhost:5173,http://127.0.0.1:5173` | Comma-separated CORS allowlist. |
| `VITE_API_URL` | `http://localhost:8080` | Frontend API base; read by Vite, not the backend. |
| `LOG_LEVEL` | `INFO` | Backend logging level. |
| `RENDER` | unset | When non-empty, skips automatic PDF summaries to reduce memory use. |

The embedding model, reranker model, and `research-papers/` corpus path are fixed constants, not environment variables. API keys are used only by the backend; `/api/config` returns provider/model choices and configured status, not secret values.

### Retrieval and agent limits

| Variable | Default | Meaning |
|---|---:|---|
| `RETRIEVAL_TOP_N` | `20` | Dense candidates, BM25 candidates, and RRF fused-candidate cap. |
| `RERANK_FINAL_K` | `8` | Final documents after cross-encoder reranking. |
| `AGENT_MAX_RETRIEVAL` | `2` | Retrieval retries after the initial pass. |
| `AGENT_MAX_GENERATION` | `2` | Total generation/check passes. |
| `AGENT_TOTAL_TIMEOUT_S` | `90` | Agent wait/cancellation budget and Groq request timeout. |
| `MIN_RELEVANT_CHUNKS` | `1` | Relevant chunks required before generation proceeds. |
| `MAX_UPLOAD_MB` | `25` | Exact PDF file-size limit; the request-body middleware allows 1 MiB of multipart overhead. |
| `MAX_QUERY_CHARS` | `4000` | Maximum chat query length. |
| `MAX_CHAT_HISTORY_CHARS` | `50000` | Maximum history accepted by the API and used by the frontend history builder. |

### Rate limiting and demo mode

| Variable | Default | Meaning |
|---|---:|---|
| `RATE_LIMIT_ENABLED` | `false` | Enables per-IP token-bucket limiting. |
| `RATE_LIMIT_PER_MINUTE` | `30` | Bucket capacity and per-minute refill rate. |
| `RATE_LIMIT_MAX_KEYS` | `10000` | Maximum tracked client buckets before eviction. |
| `RATE_LIMIT_IDLE_TTL_S` | `600` | Idle bucket expiry in seconds. |
| `DEMO_MODE` | `false` | Returns 403 for upload, scrape, YouTube, and wipe operations. |

When enabled, the limiter covers chat, ingestion, wipe, vision, title, and LLM-config endpoints. It is **process-local**, so multiple workers do not share buckets. Behind a reverse proxy, use Uvicorn's `--proxy-headers --forwarded-allow-ips <proxy-ip>` (or `FORWARDED_ALLOW_IPS`) only for trusted proxy addresses; otherwise the proxy address can become the rate-limit key.

## API overview

| Endpoint | Purpose |
|---|---|
| `POST /api/chat` | JSON chat/RAG/web request. Returns answer, sources, citations, suggestions, trace, latency, usage, and resolved mode. |
| `POST /api/upload` | Multipart `file` + `chat_id`; ingests a PDF and returns a summary. |
| `POST /api/scrape` | Form `link` + `chat_id`; extracts and indexes web-page text. |
| `POST /api/youtube` | Form `link` + `chat_id`; indexes an available YouTube transcript. |
| `POST /api/vision` | Multipart `image` plus optional `query`; Groq chart/diagram analysis. |
| `GET /api/config` | Current provider/model and secret-free provider catalog. |
| `POST /api/config/llm` | JSON `provider` + `model`; changes the process-wide LLM selection. |
| `GET /api/metrics` | Uptime, vector count, temporary PDF count, and selected model. |
| `POST /api/title` | Generates a short chat title from a query. |
| `POST /api/wipe` | **Destructive:** resets state and deletes `faiss_index/` and `dataset/`. |

Example document-only chat request:

```bash
curl -X POST http://localhost:8080/api/chat \
  -H "Content-Type: application/json" \
  -d '{
    "query": "What is retrieval-augmented generation?",
    "mode": "advanced",
    "search_mode": "pdf",
    "allow_web_fallback": false,
    "chat_id": "demo-chat-1"
  }'
```

PDF chat/ingestion requests require a non-blank `chat_id` of at most 100 characters. The reserved ID `__legacy__` is rejected. Chat requests also accept `chat_history` and `language`; web mode uses `search_mode: "web"` and `mode` remains one of `naive`, `advanced`, or `agentic`.

## Scoping, persistence, and deletion

- **Global vs. private:** chunks from the bundled corpus are visible to every chat. Chunks from PDFs, websites, and YouTube are visible only to the exact chat ID used during ingestion. Uploading the same file in two chats creates separate scoped chunk sets.
- **Not an authorization boundary:** a chat ID is a scoping label, not a credential. Anyone who can reach the API and knows an ID can use that scope.
- **Browser history:** sessions are stored under `rag_guest_sessions`; the older `rag_chat_sessions` key is merged once when present. Clearing site data or switching browsers loses chat history. The backend does not back it up or synchronize it.
- **Legacy index records:** records without scope metadata are classified on load. Only records confidently tied to a bundled corpus PDF become global; ambiguous records are quarantined under `__legacy__` and hidden. A one-time `chunks.jsonl.pre-scope.bak` may be created.
- **Deleting a chat:** removes only that browser chat. Its private chunks remain in the server index as orphans until **Wipe All** or an index rebuild.
- **Wipe All:** deletes the entire persisted index, including the bundled corpus index and all private/orphaned chunks, plus temporary upload storage. It does **not** delete source PDFs in `research-papers/`. The UI clears local chats only after the backend wipe succeeds. Rebuild or ingest again before document chat.
- **Raw uploads:** uploaded PDFs are removed from temporary storage after indexing; extracted text/vectors remain in the index.
- **Legacy account data:** account/auth endpoints have been removed. An existing `auth.sqlite3` file is not read, migrated, or deleted by the app.

Stopping a request aborts the browser's wait and response rendering; it does not guarantee that an already-running backend LLM call stops consuming provider resources. Chat responses are request/response calls with a local typewriter animation, not token streaming.

## Testing and verification

### Backend tests

```bash
python -m pip install -r requirements-dev.txt
python -m pytest -q
```

The suite covers API behavior, pipelines, scoping, ingestion, retrieval, caching, rate/upload limits, telemetry, and agentic graph behavior with mocks/fakes.

### Frontend checks

From `frontend/`:

```bash
node --test src/utils/chatHistory.test.js
npm run lint
npm run build
```

Preview a production build with:

```bash
npm run preview
```

### Playwright UI tests

From the repository root:

```bash
npm install
npx playwright install chromium
npm run test:e2e:ui
```

`npm run test:e2e` is an alias for the UI project. These tests start Vite on port 5173 and mock backend API calls, so they do not need the Python server. Coverage includes chat isolation, all mode selections, stop behavior, responsive layout, settings, PDF viewer controls, and scroll/jump-to-bottom behavior.

List all UI and integration tests without running them:

```bash
npx playwright test --list
```

### Playwright integration test

```bash
# macOS / Linux
export E2E_PDF_PATH=/path/to/DermFuse-Report.pdf
npm run test:e2e:integration
```

```powershell
# Windows PowerShell
$env:E2E_PDF_PATH = "C:\path\to\DermFuse-Report.pdf"
npm run test:e2e:integration
```

This starts the real API on port 8080 and Vite on port 5174. It requires a Python environment, `GROQ_API_KEY`, and a readable DermFuse report at `E2E_PDF_PATH`. The default path is `C:\Users\mudit\Downloads\DermFuse-Report (1).pdf`, and the test is skipped if that file is absent. Set `E2E_PYTHON` if Playwright should use a Python executable other than `.venv\Scripts\python.exe` (Windows) or `.venv/bin/python`. The backend wrapper uses disposable storage outside the repository, not your real `faiss_index/`.

## Project structure

```text
.
├── app/
│   ├── main.py              # FastAPI assembly, CORS, middleware, routers
│   ├── config.py            # Environment-derived configuration and defaults
│   ├── llm.py               # Provider selection, embeddings, LLMs, reranker
│   ├── api/                 # chat, ingestion, vision, config/metrics/title
│   ├── pipelines/           # naive, advanced, and LangGraph agentic pipelines
│   ├── retrieval/           # dense, BM25, RRF, reranking, chat scope
│   └── ingestion/           # FAISS/JSONL persistence and chunk metadata
├── frontend/
│   ├── src/pages/           # Dashboard orchestration
│   ├── src/components/      # Chat, composer, sidebar, citations, viewer, etc.
│   ├── src/utils/           # Browser history/session helpers
│   └── package.json         # Vite dev/build/lint scripts
├── research-papers/         # Sample/global PDF corpus
├── faiss_index/             # Persisted vector index and JSONL docstore
├── scripts/ingest_corpus.py # Offline corpus rebuild CLI
├── tests/                   # pytest backend/retrieval/agent/ingestion tests
├── e2e/                     # Playwright UI and real integration tests
├── docs/                    # Additional design/architecture notes
├── Dockerfile               # API-only Python 3.11 image
├── Procfile                 # Single-worker Uvicorn deployment
└── package.json             # Root Playwright test scripts
```

Root `app.py` is a legacy Streamlit UI, not the main FastAPI/React application. Root `server.py`, `qa_chain.py`, `shared_resources.py`, and `vector_store.py` provide compatibility or standalone ingestion helpers.

## Docker

Build and run the API-only image:

```bash
docker build -t document-assistant .
docker run --rm -p 8080:8080 --env-file .env document-assistant
```

The Dockerfile installs backend dependencies and pre-downloads the embedding/reranker models, then serves `app.main:app` on port 8080. Run the React frontend separately with Vite or your own static hosting. Container storage is ephemeral unless you mount persistent storage for `/app/faiss_index` (and `/app/dataset` if needed). The `Procfile` runs one Uvicorn worker and uses the host-provided `PORT`.

## Limitations and caveats

- **Answers can be wrong.** Retrieval, citations, and agentic groundedness checks reduce risk but do not guarantee factual correctness or complete source support. Always verify important claims against the cited material.
- **Scanned PDFs:** ingestion relies on text extraction through PyMuPDF; there is no OCR pipeline for image-only pages.
- **Websites:** the scraper targets simple HTML pages, not JavaScript-rendered apps, authenticated content, or paywalls. It does not block private-network/loopback targets beyond URL syntax validation, so do not expose it as an untrusted public proxy.
- **YouTube:** transcripts must exist and be retrievable. With the currently installed `youtube-transcript-api` 1.2.4, the endpoint's `YouTubeTranscriptApi.get_transcript` call is unavailable (the installed API exposes `fetch` instead); this path therefore needs a compatible dependency version or a code update before it will run there.
- **Vision:** `/api/vision` requires `GROQ_API_KEY` and calls the hard-coded `llama-3.2-11b-vision-preview` model regardless of the selected chat provider/model. Availability depends on Groq's current model support. Images are analyzed, not added to the document index.
- **Web search:** DuckDuckGo access can be rate-limited, blocked, or return poor/truncated snippets. Web answers are generated text, not guaranteed facts.
- **Optional browser features:** microphone dictation and speech synthesis depend on browser support; speech recognition often requires a Chromium-based browser.
- **Shared runtime:** index/model state and provider selection are process-wide. Browser chat IDs provide organization/scoping, not user isolation, authentication, or tenant security.
- **Persistence:** losing browser storage loses chats; losing backend storage without a backup loses the index. Deleting a chat does not reclaim its indexed chunks. Rebuild/Wipe All can replace or remove the sample index, so keep backups of anything important.