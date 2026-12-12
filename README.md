# Research Assistant Agent

A multi-step AI research agent built with **LangGraph**, **MCP** and **FastAPI**.
Give it a question; it plans sub-questions, searches the web, reads sources,
writes a cited report, and critiques its own draft before returning it.
Conversations and results are persisted so any chat can be resumed.

> Status: Day 8 of 14. The research loop (planner, searcher, reader, writer, critic with a 2-round revise loop) gets its tools from our own MCP server, is served over HTTP by a FastAPI app (`POST /chat`), streams live progress with Server-Sent Events (`POST /chat/stream`), and now saves every question and report in a database, grouped into threads (`/threads` endpoints).

## Problem

Researching a topic means searching, skimming, cross-checking and summarizing,
which takes hours. This agent does that loop in minutes and keeps every claim
traceable to a source.

## Users

Students and developers who want a cited, trustworthy summary of a topic fast.

## Inputs and outputs

- **In:** a research question (text).
- **Out:** a Markdown report with numbered citations `[1]`, `[2]`, plus the list of sources. Either all at once (`/chat`) or streamed step by step (`/chat/stream`).

## Architecture

```
START → planner → searcher → reader → writer → critic ──(needs revision and rounds < 2)──→ writer
                                                   └──(good enough)──→ END
```

| Node | Responsibility | Writes to state |
|---|---|---|
| planner | Break the question into 3-5 sub-questions | `sub_questions` |
| searcher | Run a web search per sub-question (MCP tool `web_search`) | `search_results` |
| reader | Fetch top pages, PDFs and arXiv papers (MCP tools), extract relevant passages | `sources` |
| writer | Draft a report citing only `sources` (rewrites using the critic's feedback) | `draft` |
| critic | Fact-check claims against sources, give verdict + feedback | `critique`, `needs_revision`, `revision_count` |

Reliability notes:

- LLM calls go through `invoke_with_retry`, which retries transient errors (503 high demand, 429 rate limits) with backoff.
- The critic only requests a revision when it names at least one concrete problem. If the critic itself fails, the draft is accepted rather than lost.
- Citations pointing to non-existent sources are stripped, and the Sources list is built from state, never by the LLM.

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
| `POST /chat` | Body `{"question": "...", "thread_id": "..."}` (question 3-500 chars, `thread_id` optional). Runs the whole agent, saves the question and report, and returns `thread_id`, `message_id`, `question`, `report`, `sub_questions`, `sources`, `revision_count`, `elapsed_seconds` |
| `POST /chat/stream` | Same body. Streams progress as Server-Sent Events (see below), ending with the same data as `/chat` |
| `GET /threads` | Your threads, most recently active first (`?limit=50&offset=0`), each with its `message_count` |
| `POST /threads` | Create an empty thread (optional body `{"title": "..."}`). Not required: `/chat` creates one when no `thread_id` is sent |
| `GET /threads/{id}` | One thread with all its messages, oldest first (questions and reports, with sources and sub-questions) |
| `PATCH /threads/{id}` | Rename: body `{"title": "..."}` |
| `DELETE /threads/{id}` | Delete a thread and its messages (204) |
| `GET /docs` | Interactive Swagger UI (try `/chat` from the browser; it cannot show a live stream) |

Status codes for `/chat`: `200` success, `404` unknown `thread_id`, `422` invalid request, `502` the agent failed in a known way (all searches failed, missing API key...), `500` unexpected bug. A call takes roughly 30-120 seconds because it runs the full loop.

Streaming (Day 7):

```
graph.stream(stream_mode=["updates", "messages"])      app/agent/streaming.py
        │  "updates":  one chunk per finished node  → step_start / step_done
        │  "messages": one chunk per LLM token      → token (writer only)
        ▼
stream_research() yields {"event", "data"} dicts  →  _sse() formats them  →  StreamingResponse
```

| Event | Data | When |
|---|---|---|
| `start` | `{question, thread_id}` | the run begins |
| `step_start` | `{node, label, round?}` | a node begins (`round` for writer and critic) |
| `token` | `{text}` | a piece of the writer's draft, live |
| `step_done` | `{node, label, seconds, ...}` | a node finished, plus a small summary (sub-questions, source list, critic verdict...) |
| `report` | same fields as the `/chat` response (incl. `thread_id`, `message_id`) | success: always the last event |
| `error` | `{detail}` | failure: always the last event (the HTTP status is already 200 by then) |

Notes for client authors:

- The `token` text is a live **preview**. The `report` event holds the final text (invalid citations removed, Sources list appended): replace the preview with it.
- When the critic sends the draft back, a new `step_start` for `writer` arrives: clear the preview and start again.
- Only the writer's tokens are streamed. The planner and critic return structured output, which is not meant to be read token by token.
- Browsers' `EventSource` only supports GET, so a web client uses `fetch()` with a streamed response body (the Streamlit client on Day 11 will use `httpx`).

Chat history (Day 8):

```
User 1 ──< Thread 1 ──< Message          app/db/models.py (SQLAlchemy 2.0)
users        threads      messages
```

- `POST /chat` and `POST /chat/stream` save the **question** before the agent runs and the **report** when it finishes. A failed run keeps its question (so the history shows what was asked); a report that cannot be saved is logged but still returned.
- An assistant message stores the report text in `content` and the extras (sources, sub-questions, critic rounds, timing) in a JSON `meta` column, so reopening a chat shows everything again.
- Thread ids are random UUIDs. A thread is always looked up through its owner: another user's thread answers `404`, exactly like a missing one.
- **Who is the user?** There is no login (non-goal). Send an `X-User: <name>` header to keep separate histories; without it everything belongs to the `default` user. This separates histories, it is not security.
- The database is `DATABASE_URL` (SQLite file `research.db` by default). Tables are created at API startup (`init_db()`); migrations with Alembic are not set up. After changing a model, delete `research.db` in development.
- A thread does not yet change the agent's behaviour: each question is researched on its own. Resuming agent state and using earlier messages comes with the checkpointer (Day 9) and long-term memory (Day 10).

Planned system (built over later days):

```
Client → FastAPI (SSE streaming) → LangGraph agent ⇄ custom MCP server
                  │
                  └→ SQL database (users, threads, messages) + pgvector (long-term memory)
```

## Persistence

- **Chat history:** every question and report is saved in the database (done, Day 8).
- **Short-term memory (planned):** LangGraph checkpointer stores per-thread state, so chats can be resumed.
- **Long-term memory (planned):** vector store of past findings and preferences, retrievable across threads.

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
│   ├── agent/        # state, nodes, graph, prompts, retry, streaming
│   ├── tools/        # search, fetch, pdf, arxiv, MCP client and gateway
│   ├── api/          # FastAPI app (main.py), /threads routes, dependencies, Pydantic schemas
│   ├── db/           # SQLAlchemy models, engine/sessions, crud helpers
│   └── config.py     # settings from environment variables
├── mcp_server/       # custom MCP server (web_search, fetch_webpage, read_pdf, fetch_arxiv)
├── scripts/          # stream_cli.py: terminal client that shows live progress
├── evals/            # test questions and scoring
├── tests/
├── .env.example
├── pyproject.toml
├── Dockerfile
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

pip install -e ".[dev]"
cp .env.example .env        # Windows: copy .env.example .env  (then add your keys)
```

## Run

```bash
pytest                                      # offline, uses fakes
python -m app.agent.graph "your question"   # live CLI run: needs API keys in .env
python -m app.tools.mcp_client              # start the MCP server and list its tools
uvicorn app.api.main:app --reload           # start the API on http://127.0.0.1:8000
python scripts/stream_cli.py "your question"  # watch the agent work live (API must be running)
python scripts/stream_cli.py --thread <id> "a follow-up question"   # continue a saved thread
```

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
For `/chat/stream`, use `scripts/stream_cli.py` or curl.

Read the saved history (the `thread_id` comes from any `/chat` response):

```bash
curl http://127.0.0.1:8000/threads
curl http://127.0.0.1:8000/threads/<thread_id>
curl -X PATCH http://127.0.0.1:8000/threads/<thread_id> -H "Content-Type: application/json" -d '{"title": "Ensembles"}'
curl -X DELETE http://127.0.0.1:8000/threads/<thread_id>
```

## Roadmap

- [x] Day 1: spec, repo, state, stub nodes, compiled graph
- [x] Day 2: real planner (LLM) and searcher (Tavily)
- [x] Day 3: reader node and citations
- [x] Day 4: critic and revise loop
- [x] Day 5: custom MCP server (web search, web page, PDF and arXiv tools)
- [x] Day 6: FastAPI app with `/chat` and Pydantic schemas
- [x] Day 7: streaming (SSE) of agent steps and tokens
- [x] Day 8: database (users, threads, messages) and `/threads` endpoints
- [ ] Day 9-10: checkpointer (resume runs), long-term memory
- [ ] Day 11-12: frontend and evaluation
- [ ] Day 13-14: Docker, deploy, demo
