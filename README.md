# Research Assistant Agent

A multi-step AI research agent built with **LangGraph**, **MCP**, **FastAPI** and **Streamlit**.
Give it a question; it plans sub-questions, searches the web, reads sources,
writes a cited report, and critiques its own draft before returning it.
Conversations and results are persisted so any chat can be resumed, a run can
pause for a human to approve the report, and findings are **remembered across chats**.

> Status: Day 13 of 14. The research loop (recall, planner, searcher, reader, writer, critic with a 2-round revise loop) gets its tools from our own MCP server, is served over HTTP by a FastAPI app (`POST /chat`), streams live progress with Server-Sent Events (`POST /chat/stream`), saves every question and report in a database grouped into threads (`/threads` endpoints), saves its own progress with a LangGraph checkpointer (**pause for human approval**, **resume after a failure or restart**), has **long-term memory** (the sources a finished report cited are stored as vectors and recalled in later chats), has a **Streamlit frontend** (thread list, chat history, live streaming, approval buttons, memory panel), and now **starts with one command in Docker** (`docker compose up --build`: PostgreSQL + pgvector, API and frontend), with **rate limits**, a **readiness check** and clear errors when the database is down.

## Problem

Researching a topic means searching, skimming, cross-checking and summarizing,
which takes hours. This agent does that loop in minutes and keeps every claim
traceable to a source.

## Users

Students and developers who want a cited, trustworthy summary of a topic fast.

## Inputs and outputs

- **In:** a research question (text), optionally with `require_approval: true`.
- **Out:** a Markdown report with numbered citations `[1]`, `[2]`, plus the list of sources. Either all at once (`/chat`) or streamed step by step (`/chat/stream`). With approval, first a draft to approve or send back.

## Architecture

```
START → recall → planner → searcher → reader → writer → critic ──(needs revision and rounds < 2)──→ writer
                                                  ▲           ├──(good enough, no approval)──→ END
                                                  │           └──(good enough, require_approval)──→ approval ──(approved)──→ END
                                                  └────────────────────(rejected by a person, with feedback)──────────┘
```

| Node | Responsibility | Writes to state |
|---|---|---|
| recall | Find findings from the user's earlier chats that match the question (long-term memory) | `memories` |
| planner | Break the question into 3-5 sub-questions | `sub_questions` |
| searcher | Run a web search per sub-question (MCP tool `web_search`) | `search_results` |
| reader | Fetch top pages, PDFs and arXiv papers (MCP tools), extract relevant passages, add the recalled findings | `sources` |
| writer | Draft a report citing only `sources` (rewrites using the critic's or the person's feedback) | `draft` |
| critic | Fact-check claims against sources, give verdict + feedback | `critique`, `needs_revision`, `revision_count` |
| approval | Pause the run and wait for a person (only when `require_approval` is set) | `approval`, `human_feedback`, `human_rounds` |

Reliability notes:

- LLM calls go through `invoke_with_retry`, which retries transient errors (503 high demand, 429 rate limits) with backoff.
- The critic only requests a revision when it names at least one concrete problem. If the critic itself fails, the draft is accepted rather than lost.
- Citations pointing to non-existent sources are stripped, and the Sources list is built from state, never by the LLM.
- Memory is best effort: if the embedding API or the database fails, the run goes on without it.

Tools over MCP (Day 5):

```
nodes.py → app/tools/mcp_tools.py → mcp_client.py ⇄ (stdio) ⇄ mcp_server/server.py
                                                                ├─ web_search     (Tavily)
                                                                ├─ fetch_webpage  (httpx + trafilatura)
                                                                ├─ read_pdf       (pypdf)
                                                                └─ fetch_arxiv    (arXiv API)
```

- The reader routes each URL to the right tool: `arxiv.org/abs/...` → `fetch_arxiv`, `*.pdf` → `read_pdf`, everything else → `fetch_webpage`.
- If the MCP server cannot start, the agent logs a warning and calls the same tools in-process. `USE_MCP=false` in `.env` does that on purpose.
- Details: [`mcp_server/README.md`](mcp_server/README.md).

HTTP API (Day 6):

```
Client → FastAPI (app/api/main.py) → compiled LangGraph (built once) ⇄ MCP server
              │
              └─ Pydantic schemas validate every request and response (app/api/schemas.py)
```

| Endpoint | Description |
|---|---|
| `GET /health` | Liveness check: `{"status": "ok", "version": "..."}` |
| `GET /ready` | Readiness check (Day 13): `200` when the database answers, `503` when not. Also says whether the API keys are set (true/false, never their values) |
| `POST /chat` | Body `{"question": "...", "thread_id": "...", "require_approval": false}` (question 3-500 chars; `thread_id` and `require_approval` optional). Runs the whole agent. Returns `status` (`completed` or `awaiting_approval`), `thread_id`, `message_id`, `question`, `report`, `sub_questions`, `sources`, `revision_count`, `elapsed_seconds` |
| `POST /chat/stream` | Same body. Streams progress as Server-Sent Events (see below), ending with the same data as `/chat` (or a pause) |
| `GET /threads` | Your threads, most recently active first (`?limit=50&offset=0`), each with its `message_count` |
| `POST /threads` | Create an empty thread (optional body `{"title": "..."}`). Not required: `/chat` creates one when no `thread_id` is sent |
| `GET /threads/{id}` | One thread with all its messages, oldest first (questions and reports, with sources and sub-questions) |
| `PATCH /threads/{id}` | Rename: body `{"title": "..."}` |
| `DELETE /threads/{id}` | Delete a thread, its messages, its saved agent state and the findings remembered from it (204) |
| `GET /threads/{id}/run` | Is the thread's last run `idle`, `awaiting_approval` or `interrupted`? Includes the current draft |
| `POST /threads/{id}/resume` | Continue an unfinished run. Paused: body `{"approved": true}` or `{"approved": false, "feedback": "..."}`. Interrupted: no body |
| `POST /threads/{id}/resume/stream` | Same as `/resume`, streamed as Server-Sent Events |
| `DELETE /threads/{id}/run` | Discard an unfinished run (204) |
| `GET /memories` | What the agent remembers for you, newest first (`?limit=50&offset=0`) |
| `GET /memories/search?q=...` | Search your memory by meaning (`&limit=5`); each hit has a similarity `score` |
| `DELETE /memories/{id}` | Forget one finding (204) |
| `DELETE /memories` | Forget everything stored for you: `{"deleted": n}` |
| `GET /docs` | Interactive Swagger UI (try `/chat` from the browser; it cannot show a live stream) |

Status codes for `/chat`: `200` success (or paused for approval), `404` unknown `thread_id`, `409` the thread still has an unfinished run, `422` invalid request, `429` rate limit reached (see `Retry-After`), `502` the agent failed in a known way (all searches failed, missing API key...), `503` the database is unavailable, `500` unexpected bug. A call takes roughly 30-120 seconds because it runs the full loop.

Streaming (Day 7):

```
graph.stream(stream_mode=["updates", "messages"])      app/agent/streaming.py
        │  "updates":  one chunk per finished node  → step_start / step_done  (+ "__interrupt__" → approval_required)
        │  "messages": one chunk per LLM token      → token (writer only)
        ▼
stream_research() / stream_resume() yield {"event", "data"} dicts  →  _sse() formats them  →  StreamingResponse
```

| Event | Data | When |
|---|---|---|
| `start` | `{question, thread_id}` | the run begins (or continues) |
| `step_start` | `{node, label, round?}` | a node begins (`round` for writer and critic) |
| `token` | `{text}` | a piece of the writer's draft, live |
| `step_done` | `{node, label, seconds, ...}` | a node finished, plus a small summary (recalled findings, sub-questions, source list, critic verdict, approval...) |
| `approval_required` | `{question, draft, sources, revision_count, human_rounds, thread_id}` | the run paused and waits for a person: always the last event of that stream |
| `report` | same fields as the `/chat` response (incl. `thread_id`, `message_id`) | success: always the last event |
| `error` | `{detail}` | failure: always the last event (the HTTP status is already 200 by then) |

Notes for client authors:

- The `token` text is a live **preview**. The `report` event holds the final text (invalid citations removed, Sources list appended): replace the preview with it.
- When the draft is sent back (by the critic or by a person), a new `step_start` for `writer` arrives: clear the preview and start again.
- Only the writer's tokens are streamed. The planner and critic return structured output, which is not meant to be read token by token.
- A new run starts with the `recall` step. Its `step_done` has `recalled` (how many earlier findings matched); the `reader`'s `step_done` has `recalled` too (how many of the sources came from memory).
- Browsers' `EventSource` only supports GET, so a web client uses `fetch()` with a streamed response body. The Streamlit frontend (Day 11) uses `httpx`, see `frontend/api_client.py`.

Chat history (Day 8):

```
User 1 ──< Thread 1 ──< Message          app/db/models.py (SQLAlchemy 2.0)
users        threads      messages
```

- `POST /chat` and `POST /chat/stream` save the **question** before the agent runs and the **report** when it finishes. A failed run keeps its question (so the history shows what was asked); a report that cannot be saved is logged but still returned. A *draft* waiting for approval is not chat history: the report is saved when it is approved.
- An assistant message stores the report text in `content` and the extras (sources, sub-questions, critic rounds, timing) in a JSON `meta` column, so reopening a chat shows everything again.
- Thread ids are random UUIDs. A thread is always looked up through its owner: another user's thread answers `404`, exactly like a missing one.
- **Who is the user?** There is no login (non-goal). Send an `X-User: <name>` header to keep separate histories (and separate memories); without it everything belongs to the `default` user. This separates data, it is not security.
- The database is `DATABASE_URL` (SQLite file `research.db` by default). Tables are created at API startup (`init_db()`); migrations with Alembic are not set up. After changing a model, delete `research.db` in development. (The new `memories` table of Day 10 is simply added to an existing database.)

Checkpointer, human approval and resuming (Day 9):

```
every finished step ──save──▶ checkpoint (SQLite file checkpoints.db), keyed by thread_id = the chat thread's id
                                  │
   server crash / restart ────────┤  GET /threads/{id}/run → "interrupted"    POST /threads/{id}/resume (no body)
   interrupt() in approval node ──┘  GET /threads/{id}/run → "awaiting_approval"  POST /threads/{id}/resume {"approved": ...}
```

- **Checkpointer** (`app/agent/checkpoint.py`): LangGraph saves the whole agent state after every node. The default is a SQLite file (`CHECKPOINT_PATH`, `checkpoints.db`), separate from `research.db` because LangGraph owns its tables. `CHECKPOINT_BACKEND=memory` keeps checkpoints in RAM (the tests), `postgres` is what the Docker setup uses (`pip install -e ".[postgres]"`, set `CHECKPOINT_POSTGRES_URL`).
- **Human approval** (`app/agent/approval.py`): start a run with `"require_approval": true`. After the critic is done, the `approval` node calls `interrupt()`: the run is saved and stops, nothing keeps running or waiting in memory. The response has `status: "awaiting_approval"` and the draft. Answer with `POST /threads/{id}/resume`: `{"approved": true}` makes the draft final (and saves it), `{"approved": false, "feedback": "..."}` sends it back to the writer with your feedback; the new draft goes through the critic and comes back for approval. After `MAX_HUMAN_REVISIONS` (default 3) rejections the run ends with the last draft instead of looping forever.
- **Resuming after a failure or restart**: if a run dies halfway (a failed search, a restart, Ctrl+C), the saved state is kept. `GET /threads/{id}/run` says `interrupted` and the next step; `POST /threads/{id}/resume` with no body continues from the last finished step without repeating the earlier work (and its LLM and search costs).
- A thread with an unfinished run refuses new questions (`409`) until the run is resumed or discarded (`DELETE /threads/{id}/run`). The question of a discarded run stays in the history; no report is saved for it.
- `elapsed_seconds` of a resumed run only counts the resumed part.
- A thread's earlier messages are not fed to the agent: each question is researched on its own. What carries over between questions (in the same thread or a different one) is the long-term memory below.

Long-term memory (Day 10):

```
 finished report ──▶ _remember() ──▶ embed the cited sources ──▶ table `memories` (vector column)
                                                                        │
 new question ──▶ recall node ──▶ embed the question ──▶ cosine search ─┘ (this user only, recent, similar enough)
                       │
                       └─▶ memories in the state ──▶ reader adds them as extra numbered sources ──▶ writer / critic as usual
```

- **What is remembered:** the sources a finished report actually *cited*: URL, title and the passages the reader extracted, plus the question that led to them. Not the whole report, and never a draft that is still waiting for approval (memories are saved at the same moment as the report, in `app/api/main.py`).
- **How it is found again:** the `recall` node embeds the new question (Gemini `gemini-embedding-001`, 768 dimensions) and takes the `MEMORY_TOP_K` (3) most similar findings with cosine similarity of at least `MEMORY_MIN_SCORE` (0.6) that are younger than `MEMORY_MAX_AGE_DAYS` (90). Only the caller's own memories are searched.
- **How it is used:** the reader appends recalled findings after the fresh sources (a fresh page wins when the URL is the same). They are ordinary numbered sources, so the writer cites them, the critic checks them against their stored passages, and they appear in the Sources list with their original URL. Every claim still traces back to a URL. Recalled findings are not saved again, so they never look newer than they are.
- **One row per (user, URL):** finding the same page again refreshes its row instead of adding a duplicate.
- **Where it lives:** `app/memory/` (`embeddings.py`, `store.py`, `service.py`) and the `memories` table (`app/db/models.py`). With **PostgreSQL** the `embedding` column is a pgvector `vector(768)` and the database ranks rows with the `<=>` cosine-distance operator; with the default **SQLite** the vector is stored as JSON and the same cosine similarity is computed in Python (fine for the few hundred rows one person collects, and it needs no extra server). There is no vector index yet: an exact scan over one user's rows is fast and always correct. Add an HNSW index when a table reaches tens of thousands of rows.
- **Forgetting:** deleting a thread deletes the findings last made in it. `GET /memories`, `GET /memories/search`, `DELETE /memories/{id}` and `DELETE /memories` let a person inspect and clear their memory.
- **Switch it off:** `MEMORY_ENABLED=false`. Runs without a user (the plain `python -m app.agent.graph` CLI) never use memory.
- **Tuning:** `MEMORY_MIN_SCORE` is a first guess. The Day 12 evals are the place to measure whether recalled sources help or hurt citation accuracy. Changing `EMBEDDING_DIM` later needs a new `memories` table and re-embedding.
- **Known limits:** the question is embedded on its own, so a short follow-up like "and what about stacking?" matches poorly (rewriting follow-ups with the thread history is a possible later step), and memory holds findings only, not user preferences.

Frontend (Day 11):

```
Browser ⇄ Streamlit (frontend/app.py) ──▶ ApiClient (frontend/api_client.py, httpx) ──HTTP / SSE──▶ FastAPI
```

- **Run it:** start the API (`uvicorn app.api.main:app --reload`), then in a second terminal `streamlit run frontend/app.py`, and open http://localhost:8501. `API_URL` (environment variable, default `http://127.0.0.1:8000`) points it at another API. With Docker (below) both start together.
- **Sidebar:** a *User* box (sent as `X-User`, so each name has its own chats and memory; changing it starts a new chat), the *Ask me to approve reports* switch, *New chat*, the **thread list** (most recent first; click to open), rename / delete for the open chat, and *What I remember* (list, search by meaning, forget one finding or everything).
- **Main area:** the open thread's **history** (every question and report, with critic rounds, timing, the research plan and a Markdown download), and the chat box. A new chat is created by the first question.
- **Streaming:** a question runs through `POST /chat/stream`. A status box lists each step as it finishes (including how many earlier findings were recalled), and the writer's draft appears token by token as a preview. When the run ends, the page reloads the saved history, which shows the final report (invalid citations removed, Sources list added).
- **Approval:** with the switch on, the run ends with a *draft* panel: **Approve** saves it, **Send back** (with optional feedback) streams the rewrite and asks again.
- **Unfinished runs:** a run that stopped half-way (failure, restart, or you reloaded the page while it streamed) shows a **Continue** / **Discard** panel; the chat box is disabled until you pick one (the API answers `409` otherwise).
- **Design:** the frontend never imports the agent. It only speaks the HTTP API, so it could run on another machine. `api_client.py` has no Streamlit code and is tested with a mock transport (`tests/test_frontend_client.py`); the page itself is tested headless with Streamlit's `AppTest` against a fake client (`tests/test_frontend_app.py`, skipped when Streamlit is not installed).
- **Known limits:** Streamlit re-runs the script on every click, so clicking another thread *while* a run streams stops the live view (the run is saved: continue it from its thread). The stream is also not saved if the browser tab closes before the report arrives, for the same reason as in the API (see `/chat/stream`). There is no login: the user name is a label, not security.

Docker, rate limits and error handling (Day 13):

```
docker compose up --build
   ├─ db        PostgreSQL 16 + pgvector      chat history, long-term memory AND the checkpointer
   ├─ api       uvicorn app.api.main:app      port 8000   (gets the API keys from .env)
   └─ frontend  streamlit run frontend/app.py port 8501   (talks to http://api:8000, never sees the keys)
```

- **One image, two services:** the `Dockerfile` installs the dependencies listed in `pyproject.toml` (in their own cached layer), copies `app/`, `mcp_server/` and `frontend/`, and runs as a non-root user. The API runs it with `uvicorn`, the frontend service with `streamlit run`. The MCP server still starts as a subprocess inside the `api` container.
- **Secrets:** keys live only in your local `.env` (git-ignored, and excluded from the image by `.dockerignore`). Compose passes them to the `api` container at run time; they are never in the image, in `docker-compose.yml` or in the logs, and the `frontend` container does not get them. `.env.example` has empty values only (a test checks it). The database password is `POSTGRES_PASSWORD` (default `research`; change it for anything public, letters and digits only).
- **Which database?** Compose overrides `DATABASE_URL` and `CHECKPOINT_*` for the `api` container, so Docker always uses the `db` container whatever your local `.env` says (SQLite for plain local runs still works).
- **Rate limits** (`app/api/ratelimit.py`): `/chat`, `/chat/stream`, `/threads/{id}/resume(/stream)` and `/memories/search` start LLM, search or embedding work, so each client IP may call them `RATE_LIMIT_REQUESTS` times per `RATE_LIMIT_WINDOW_SECONDS` (default 10 per 60 s). Beyond that the API answers `429` with a `Retry-After` header, before a thread is created or the agent starts. Cheap routes (`/health`, `/threads`, ...) are not limited. The counters are in memory, which fits a single API process. Behind a reverse proxy set `TRUST_PROXY_HEADERS=true` so the real client address is used; never set it when the API is directly reachable.
- **Errors:** an unreachable database answers `503` with `Retry-After` instead of a vague `500`; no connection details are returned (they are logged). `/ready` runs a real query (Docker's healthcheck uses the cheaper `/health`). At start-up the API warns about missing keys and opens the checkpointer immediately, so a wrong `CHECKPOINT_*` setting stops the container at start instead of failing the first question. `LOG_LEVEL` sets the log level.
- **Stop / reset:** `docker compose down` keeps the data (the `pgdata` volume); `docker compose down -v` wipes it.

Planned system (built over later days):

```
Streamlit → FastAPI (SSE streaming) → LangGraph agent ⇄ custom MCP server
                  │                     │
                  │                     └→ checkpointer (checkpoints.db, or PostgreSQL in Docker)
                  └→ SQL database (users, threads, messages) + pgvector (long-term memory)
```

## Persistence

- **Chat history:** every question and report is saved in the database (done, Day 8).
- **Short-term memory / resumable runs:** LangGraph checkpointer stores per-thread state, so paused or interrupted runs continue where they stopped (done, Day 9).
- **Long-term memory:** cited findings stored as vectors and recalled across threads (done, Day 10).

## Definition of "working"

- Every claim in a report maps to a source URL.
- At least 80% citation accuracy on the eval set (`evals/`).
- A report takes under ~2 minutes and costs a few cents.

## Non-goals (for now)

Multi-user auth, a polished UI, and anything beyond the core research loop.

## Project structure

```
research-agent/
├── app/
│   ├── agent/        # state, nodes, approval, graph, prompts, retry, streaming, checkpoint
│   ├── tools/        # search, fetch, pdf, arxiv, MCP client and gateway
│   ├── memory/       # long-term memory: embeddings, vector store, recall/remember service
│   ├── api/          # FastAPI app (main.py), /threads and /memories routes, rate limiter, dependencies, Pydantic schemas
│   ├── db/           # SQLAlchemy models, engine/sessions, crud helpers
│   └── config.py     # settings from environment variables
├── frontend/         # Streamlit app (app.py) and its HTTP/SSE client (api_client.py)
├── .streamlit/       # Streamlit settings (config.toml)
├── mcp_server/       # custom MCP server (web_search, fetch_webpage, read_pdf, fetch_arxiv)
├── scripts/          # stream_cli.py: terminal client with live progress, approval, resume and memory commands
├── evals/            # test questions, LLM judges and the evaluation runner
├── tests/
├── .env.example
├── .dockerignore       # keeps .env, databases and tests out of the image
├── docker-compose.yml  # db (PostgreSQL + pgvector) + api + frontend: `docker compose up --build`
├── pyproject.toml
├── Dockerfile          # one image for the API and the frontend
└── README.md
```

## Setup

```bash
git clone <your-repo-url> && cd research-agent
python -m venv .venv

# Windows (PowerShell)
.venv\Scripts\Activate.ps1
# macOS / Linux
source .venv/bin/activate

pip install -e ".[dev,frontend]"
cp .env.example .env        # Windows: copy .env.example .env  (then add your keys)
```

Optional, for real pgvector search (Day 10) without running the app in Docker: run PostgreSQL with the extension and point `DATABASE_URL` at it.

```bash
docker compose up -d db                 # PostgreSQL 16 + pgvector on localhost:5432
pip install -e ".[postgres]"
# in .env:
# DATABASE_URL=postgresql+psycopg://research:research@localhost:5432/research
```

The API enables the extension itself at startup (`CREATE EXTENSION IF NOT EXISTS vector`). Chat history lives in the database, so switching `DATABASE_URL` starts with an empty history (there is no migration from the SQLite file). Without this step everything still works on SQLite.

## Run

```bash
pytest                                      # offline, uses fakes
python -m app.agent.graph "your question"   # live CLI run: needs API keys in .env (no user, so no memory)
python -m app.tools.mcp_client              # start the MCP server and list its tools
uvicorn app.api.main:app --reload           # start the API on http://127.0.0.1:8000
streamlit run frontend/app.py               # the web UI on http://localhost:8501 (API must be running)
python scripts/stream_cli.py "your question"  # watch the agent work live in the terminal (API must be running)
python scripts/stream_cli.py --approve "your question"   # ... and approve or reject the draft in the terminal
python scripts/stream_cli.py --resume <thread_id>        # continue a paused or interrupted run
python scripts/stream_cli.py --thread <id> "a follow-up question"   # continue a saved thread
python scripts/stream_cli.py --memories                  # list what the agent remembers
python scripts/stream_cli.py --search-memory "boosting"  # search your memory by meaning
python -m evals.run_eval --limit 3 --delay 10            # a small evaluation smoke run (needs API keys)
```

### Run everything with Docker (Day 13)

```bash
cp .env.example .env            # Windows: copy .env.example .env, then add GEMINI_API_KEY and TAVILY_API_KEY
docker compose up --build       # db (PostgreSQL + pgvector), api, frontend
```

- API and docs: http://localhost:8000/docs, frontend: http://localhost:8501, readiness: http://localhost:8000/ready
- `docker compose down` stops everything and keeps the data (the `pgdata` volume); `docker compose down -v` also wipes it.
- To see the rate limit work without spending quota, set `RATE_LIMIT_REQUESTS=2` in `.env`, restart the `api` container and send three `POST /chat/stream` calls: the third answers `429`.

Call the API (Windows PowerShell):

```powershell
Invoke-RestMethod -Uri http://127.0.0.1:8000/chat -Method Post -ContentType "application/json" `
  -Body '{"question": "What is the difference between bagging and boosting?"}' | ConvertTo-Json -Depth 5
```

or with curl (macOS / Linux; `-N` turns off curl's buffering so the stream shows live):

```bash
curl -X POST http://127.0.0.1:8000/chat -H "Content-Type: application/json" \
  -d '{"question": "What is the difference between bagging and boosting?"}'

curl -N -X POST http://127.0.0.1:8000/chat/stream -H "Content-Type: application/json" \
  -d '{"question": "What is the difference between bagging and boosting?"}'
```

Easiest for `/chat`: open http://127.0.0.1:8000/docs, expand `POST /chat`, click "Try it out".
For `/chat/stream`, use the Streamlit app, `scripts/stream_cli.py` or curl.

Read the saved history (the `thread_id` comes from any `/chat` response):

```bash
curl http://127.0.0.1:8000/threads
curl http://127.0.0.1:8000/threads/<thread_id>
curl -X PATCH http://127.0.0.1:8000/threads/<thread_id> -H "Content-Type: application/json" -d '{"title": "Ensembles"}'
curl -X DELETE http://127.0.0.1:8000/threads/<thread_id>
```

Approve a report, or continue an interrupted run (Day 9):

```bash
# 1. ask with approval: the response has "status": "awaiting_approval" and the draft
curl -X POST http://127.0.0.1:8000/chat -H "Content-Type: application/json" \
  -d '{"question": "What is the difference between bagging and boosting?", "require_approval": true}'

# 2. look at the unfinished run (also works after restarting the server)
curl http://127.0.0.1:8000/threads/<thread_id>/run

# 3a. approve it: the report is saved in the thread
curl -X POST http://127.0.0.1:8000/threads/<thread_id>/resume -H "Content-Type: application/json" -d '{"approved": true}'
# 3b. or send it back with feedback: a new draft comes back for approval
curl -X POST http://127.0.0.1:8000/threads/<thread_id>/resume -H "Content-Type: application/json" \
  -d '{"approved": false, "feedback": "Add a section on stacking and shorten the summary"}'

# A run that failed or was stopped: continue it (no body), or throw it away
curl -X POST http://127.0.0.1:8000/threads/<thread_id>/resume
curl -X DELETE http://127.0.0.1:8000/threads/<thread_id>/run
```

Use and inspect the memory (Day 10):

```bash
# 1. ask something, then ask a related question in a NEW chat (no thread_id):
#    the second run's "Recalling earlier findings" step finds sources from the first one
curl -X POST http://127.0.0.1:8000/chat -H "Content-Type: application/json" \
  -d '{"question": "What is the difference between bagging and boosting?"}'
curl -X POST http://127.0.0.1:8000/chat -H "Content-Type: application/json" \
  -d '{"question": "How does gradient boosting reduce bias?"}'

# 2. see what is remembered, search it, forget it
curl http://127.0.0.1:8000/memories
curl "http://127.0.0.1:8000/memories/search?q=boosting&limit=3"
curl -X DELETE http://127.0.0.1:8000/memories/<id>
curl -X DELETE http://127.0.0.1:8000/memories
```

A failed `/chat` returns an error without a thread id: find the thread with `GET /threads` (most recent first).

## Roadmap

- [x] Day 1: spec, repo, state, stub nodes, compiled graph
- [x] Day 2: real planner (LLM) and searcher (Tavily)
- [x] Day 3: reader node and citations
- [x] Day 4: critic and revise loop
- [x] Day 5: custom MCP server (web search, web page, PDF and arXiv tools)
- [x] Day 6: FastAPI app with `/chat` and Pydantic schemas
- [x] Day 7: streaming (SSE) of agent steps and tokens
- [x] Day 8: database (users, threads, messages) and `/threads` endpoints
- [x] Day 9: LangGraph checkpointer, human approval before the final report, resumable runs
- [x] Day 10: long-term memory (pgvector): cited findings stored as vectors and recalled across threads
- [x] Day 11: Streamlit frontend: thread list, history, live streaming, approval and memory panel
- [x] Day 12: evaluation harness (20-30 questions, citation accuracy, cost and latency, LangSmith)
- [x] Day 13: Docker + compose (one-command startup), rate limits, readiness check, database-outage handling, ops tests
- [ ] Day 14: deploy, demo GIF, final README with eval results
