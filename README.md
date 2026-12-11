# Research Assistant Agent

A multi-step AI research agent built with **LangGraph**, **MCP** and **FastAPI**.
Give it a question; it plans sub-questions, searches the web, reads sources,
writes a cited report, and critiques its own draft before returning it.
Conversations and results are persisted so any chat can be resumed.

> Status: Day 5 of 14. The full research loop works (planner, searcher, reader, writer, critic with a 2-round revise loop), and the agent now gets its tools from our own MCP server, which can also read PDFs and arXiv papers.

## Problem

Researching a topic means searching, skimming, cross-checking and summarizing,
which takes hours. This agent does that loop in minutes and keeps every claim
traceable to a source.

## Users

Students and developers who want a cited, trustworthy summary of a topic fast.

## Inputs and outputs

- **In:** a research question (text).
- **Out:** a Markdown report with numbered citations `[1]`, `[2]`, streamed step by step.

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

Planned system (built over later days):

```
Client → FastAPI (SSE streaming) → LangGraph agent ⇄ custom MCP server
                  │
                  └→ PostgreSQL (users, threads, messages) + pgvector (long-term memory)
```

## Persistence (planned)

- **Short-term memory:** LangGraph checkpointer stores per-thread state, so chats can be resumed.
- **Long-term memory:** vector store of past findings and preferences, retrievable across threads.
- **Chat history:** every message saved in PostgreSQL.

## Definition of "working"

- Every claim in a report maps to a source URL.
- At least 80% citation accuracy on the 30-question eval set (`evals/`).
- A report takes under ~2 minutes and costs a few cents.

## Non-goals (for now)

Multi-user auth, a polished UI, and anything beyond the core research loop.

## Project structure

```
research-agent/
├── app/
│   ├── agent/        # state, nodes, graph, prompts, retry
│   ├── tools/        # search, fetch, pdf, arxiv, MCP client and gateway
│   ├── api/          # FastAPI routes
│   ├── db/           # database models and sessions
│   └── config.py     # settings from environment variables
├── mcp_server/       # custom MCP server (web_search, fetch_webpage, read_pdf, fetch_arxiv)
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
pytest                                   # offline, uses fakes
python -m app.agent.graph "your question"   # live: needs API keys in .env
python -m app.tools.mcp_client              # start the MCP server and list its tools
```

After the run, the last line shows how many calls went through MCP, e.g.
`MCP tool calls this run: {'web_search': 4, 'fetch_webpage': 7, 'read_pdf': 1}`.

## Roadmap

- [x] Day 1: spec, repo, state, stub nodes, compiled graph
- [x] Day 2: real planner (LLM) and searcher (Tavily)
- [x] Day 3: reader node and citations
- [x] Day 4: critic and revise loop
- [x] Day 5: custom MCP server (web search, web page, PDF and arXiv tools)
- [ ] Day 6-7: FastAPI endpoint and streaming
- [ ] Day 8-10: database, checkpointer, long-term memory
- [ ] Day 11-12: frontend and evaluation
- [ ] Day 13-14: Docker, deploy, demo
