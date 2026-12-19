# Phase 5.5 Recon

Baseline: `v3-product` / `597f6ab`, branch `feature/simplify-personal`, tag
`pre-simplify`. `python -m pytest tests/ -q`: 137 passed. Frontend ESLint and
production build pass.

## Auth touchpoints

- Backend: `app/api/auth.py` owns scrypt password hashing, cookie sessions and
  the `users`, `auth_sessions`, `chat_sessions` SQLite tables.
  `app/api/chats.py` is authenticated CRUD; only `app/main.py` mounts both.
  `app/config.py` holds `AUTH_*` and scrypt settings. `tests/test_api.py`
  contains the auth/account-isolation tests.
- Frontend: `App.jsx` opens the dashboard without login and hardcodes
  `isAdmin=false`. `LoginPage.jsx` is the only auth UI. `Dashboard.jsx` still
  calls `/api/auth/me`, optionally reads/writes `/api/chats`, and otherwise
  uses the `rag_guest_sessions` localStorage key. `Sidebar.jsx` has login,
  sign-up and logout controls; `ChatHeader.jsx` clears role-specific
  localStorage keys.
- Conclusion: guest operation already works. Account support is dead weight
  for this personal local app; removing it leaves localStorage chat storage.
  Preserve the existing `rag_guest_sessions` key and leave `auth.sqlite3`
  untouched (with its ignore entries) so historical account data is neither
  deleted nor packaged. Removing `/api/chats` is a documented breaking
  change; the old database is not auto-migrated.

## Context-leak investigation

### Backend conversation memory

`app/api/ask.py` builds a new `PipelineRequest` per HTTP request from the
posted `query` and `chat_history`. `naive`, `advanced` and `agentic` consume
only that request. There is no module-level or singleton conversation history.
The only process-wide mutable object is `app.state.brain`, which holds the
FAISS store, BM25 index, docstore, and cached pipeline objects - not chat
messages. `/api/title` receives only the current query. Therefore two chats
cannot exchange messages through backend state.

### Frontend history construction

`Dashboard.jsx` keeps messages per session in `sessions` and mirrors the active
session in `messages`. `handleSend` calls
`buildChatHistory(messages, historyAppend)`, which only serializes the
currently active messages. A new session is created with one greeting and
`setActiveSessionId`/`setMessages` are batched. There is no other chat's
history passed to `/api/chat`.

A stale closure was found in the send path: `handleSend` closes over the
`messages` from the render in which it was invoked. The async upload path and
rapid session switching can therefore build a request from an older state
snapshot. The fix is to resolve the active session and its latest messages
from refs at send time, instead of trusting the render closure.

### Document leakage (confirmed root cause)

`/api/upload`, `/api/scrape` and `/api/youtube` append chunks into one global
FAISS index and one `chunks.jsonl`. `naive` retrieves from that store without a
scope, and `app/retrieval/pipeline.py` retrieves all dense and BM25 candidates
without a scope. Chunk metadata has no `chat_id`, so retrieval cannot
distinguish the bundled research corpus from documents uploaded in chat A.

Consequence: after chat A ingests a PDF, chat B's prompt can contain that PDF's
chunks even though chat B has an empty conversation history. This is the
reproducible "context from my other chats is still there" behavior. The
conversation itself is not leaking; the globally shared private documents are.

## Decision

Add optional `chat_id` chunk metadata at ingestion. `null` means global
(the bundled `research-papers/` corpus). Missing legacy metadata is not
trusted as global: on load, bundled sources are positively identified by
filename and any unknown legacy chunk is quarantined under `__legacy__`.
Dense and BM25 retrieval must filter to `chat_id == current_chat OR global`,
and naive/advanced/agentic must all pass the request's `chat_id`. Private
chunk identity includes the chat scope so identical uploads in two chats do
not deduplicate each other.

## Other findings

- `/api/scrape` currently passes any string to `requests.get`; restrict it to
  absolute http(s) URLs.
- `/api/wipe` has no existing rate-limit dependency but does have a frontend
  `window.confirm`; add a demo-mode guard on the server.
- `RATE_LIMIT_PER_MINUTE` is always on today. Add `RATE_LIMIT_ENABLED`
  (default false) and make the 429 test opt in.
