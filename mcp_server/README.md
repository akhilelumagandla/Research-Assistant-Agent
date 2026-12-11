# Custom MCP server

Built on Day 5. It exposes the agent's research tools over the **Model Context
Protocol (MCP)**, so the agent (and any other MCP client, such as Claude Desktop
or an IDE) can use them.

| Tool | Arguments | Returns |
|---|---|---|
| `web_search` | `query`, `max_results=5` | JSON list of `{title, url, content}` (Tavily) |
| `fetch_webpage` | `url` | main readable text of an HTML page |
| `read_pdf` | `url` | extracted text of a PDF (first 30 pages, capped) |
| `fetch_arxiv` | `identifier` (id or URL), `full_text=False` | title, authors, date, abstract (+ PDF text) |

## How it runs

- Transport: **stdio**. The agent starts it as a subprocess (`python -m mcp_server.server`)
  once per run and keeps one session open (`app/tools/mcp_client.py`).
- The tools themselves live in `app/tools/` (`search.py`, `fetch.py`, `pdf.py`, `arxiv.py`);
  `server.py` is a thin wrapper that registers them.
- Expected failures (404, blocked page, missing key) come back as MCP tool errors with
  their message; the agent turns them into `SearchError` / `FetchError`.
- A stdio server must never `print()` (stdout carries the protocol). Logs go to stderr;
  set `MCP_SERVER_LOG_LEVEL=INFO` in `.env` to see every call.

## Try it

```bash
python -m app.tools.mcp_client      # starts the server and lists its tools
python -m mcp_server.server         # runs it by hand (waits for a client on stdin)
```

## Use it from another client (example: Claude Desktop)

```json
{
  "mcpServers": {
    "research-tools": {
      "command": "C:\\path\\to\\research-agent\\.venv\\Scripts\\python.exe",
      "args": ["-m", "mcp_server.server"],
      "cwd": "C:\\path\\to\\research-agent"
    }
  }
}
```
