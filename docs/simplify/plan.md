# Phase 5.5 Personal-App Simplification Plan

Start: `pre-simplify` (same commit as `v3-product`, 137 tests). Target tag:
`v3.5-personal`. Branch: `feature/simplify-personal`. Local commits only.

## Goals

Remove the multi-user account system, keep local/session behavior and safety
limits, add optional rate limiting and demo mode, isolate each chat's ingested
documents, and document the future context-window feature. Do not change
retrieval/agent logic beyond what chat scoping requires.

## Task ownership and file boundaries

| Task | Writer | Allowed files | Deliverable |
|---|---|---|---|
| T1 Backend auth/chats removal | DeepSeek V4.1 Flash (OpenCode free) | `app/main.py`, `app/config.py`, `app/api/auth.py` (delete), `app/api/chats.py` (delete), `tests/test_api.py`, `tests/conftest.py`, `.dockerignore` | App boots; `/api/auth/*` and `/api/chats*` are 404; remaining API tests green |
| T2 Frontend auth removal | DeepSeek V4.1 Flash (OpenCode free) | `frontend/src/App.jsx`, `frontend/src/pages/LoginPage.jsx` (delete), `frontend/src/pages/Dashboard.jsx`, `frontend/src/components/Sidebar.jsx`, `frontend/src/components/ChatHeader.jsx` | Guest localStorage chats work; no auth props/controls; lint/build green |
| T3 Flags and endpoint guards | Bedrock DeepSeek V3.2 | `app/config.py`, `app/rate_limit.py`, new `app/demo.py`, `app/api/ingest.py`, `app/api/misc.py`, `app/api/vision.py`, `tests/test_rate_limit.py`, `tests/ingestion/test_ingest_api.py`, new `tests/test_demo_mode.py` | `RATE_LIMIT_ENABLED`, `DEMO_MODE`, http(s) scrape validation, tests |
| T4 Chat-scoped retrieval + stale-history fix | Bedrock DeepSeek V3.2 (backend), DeepSeek V4.1 Flash (frontend) | `app/pipelines/base.py`, `app/api/ask.py`, `app/pipelines/naive.py`, `app/pipelines/advanced.py`, `app/pipelines/agentic/{pipeline,nodes,state}.py`, `app/retrieval/{dense,sparse,pipeline}.py`, `app/ingestion/{index,metadata}.py`, new `app/retrieval/scope.py`, `app/api/ingest.py`, `frontend/src/pages/Dashboard.jsx`, `frontend/src/components/ChatInput.jsx`, `frontend/src/components/ChatHeader.jsx`, `frontend/src/utils/chatHistory.js`, relevant tests | No cross-chat document leakage; send-time history uses originating chat's latest state; regression tests |
| T5 README/docs cleanup | DeepSeek V4.1 Flash (OpenCode free) | `README.md`, `docs/architecture.md` | Accurate personal-project claims and env table, all three modes documented |
| T6 Context-window plan | Bedrock DeepSeek V3.2 | `docs/context-window-plan.md` | Plan only, no implementation |
| T7 Verification | Orchestrator + Kimi reviewer | Tests/build only | Acceptance evidence and final review |

## Acceptance checks

- `pytest tests/ -q` green; explain removed auth tests and every other change
  in test count.
- `compileall`, `git diff --check`, `npm run lint`, `npm run build` clean.
- No auth/account/cookie/scrypt references except an explicitly listed
  legacy-safety ignore (if retained).
- `uvicorn app.main:app` boots; `/api/auth/*` and `/api/chats*` return 404;
  guest chat works in naive, advanced and agentic modes.
- New chat does not receive other chats' history or private uploads. Global
  `research-papers/` remains visible to all chats.
- `DEMO_MODE=true` returns 403 for upload/scrape/YouTube/wipe and blocks
  non-http(s) scrape targets; false preserves normal behavior.
- Rate limiting is off by default and enabled by `RATE_LIMIT_ENABLED=true`.
- README contains no auth/RBAC/account instructions or overclaims.

## T4 scoping and data-safety details (from plan review)

- Every private ingestion route requires a non-empty `chat_id`; PDF
  `/api/chat` requires it too. Explicit web mode does not need a chat ID.
  Ingestion and the follow-up question capture the originating chat ID
  before any `await`, so switching chats mid-upload cannot reassign them.
- Existing docstores are migrated on load: chunks positively identified as
  the bundled `research-papers/` corpus get `chat_id = null`; unknown legacy
  chunks get `chat_id = "__legacy__"` and are not visible to normal chats.
  This quarantines historical private uploads instead of declaring them
  global. A backup of the pre-migration JSONL is written next to it.
- Chunk identity and deduplication include the chat scope for private
  chunks. Global (bundled) chunk IDs keep their existing format so citations
  remain stable. Identical PDFs uploaded in two chats get distinct IDs.
- Dense retrieval fetches enough candidates (`fetch_k` at least the visible
  eligible count) before filtering, so foreign chat chunks cannot crowd out
  permitted results. BM25 filters eligible positions before slicing to k.
- Auth removal leaves `auth.sqlite3` and its `.gitignore`/`.dockerignore`
  entries untouched as a legacy-safety exception. Account histories remain
  in that local file and are not silently migrated or deleted; README notes
  the breaking change and backup requirement. Guest history keeps the
  original `rag_guest_sessions` key.
- Wipe remains explicitly destructive (including the bundled index) but the
  UI clears local chats only after backend success. Documents orphaned by
  deleting a chat remain inaccessible to other chats and are removed by
  Wipe All; this is documented rather than adding a new deletion API.

## Review gate

After each task the orchestrator runs the full relevant checks, inspects the
diff, then sends one sequential `amazon-bedrock/kimi-k3.1` review session the
plan excerpt, diff and raw test output. Fix critical/important findings via a
writer; at most two fix rounds per task before escalating.
