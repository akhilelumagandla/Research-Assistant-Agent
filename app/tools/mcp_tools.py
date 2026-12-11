"""What the agent calls: search_web() and fetch_page(), served by the MCP server.

nodes.py imports these two functions, so the graph never knows whether a tool runs
through MCP or in-process. They keep the same signatures and raise the same
SearchError / FetchError as the Day 2-3 tools.

fetch_page() also picks the right MCP tool for the URL:
    arxiv.org/abs/...        -> fetch_arxiv (abstract + paper text)
    *.pdf, arxiv.org/pdf/... -> read_pdf
    anything else            -> fetch_webpage

If the MCP server cannot start, we log a warning and call the same tools in-process, so a
broken subprocess never takes the agent down. Set USE_MCP=false in .env to skip MCP entirely.
"""
import json
import logging
from urllib.parse import urlparse

from app.config import settings

from . import arxiv, pdf
from .fetch import FetchError
from .fetch import fetch_page as _local_fetch_webpage
from .mcp_client import McpToolError, McpUnavailable, get_client
from .search import SearchError
from .search import search_web as _local_search_web

log = logging.getLogger(__name__)

_mcp_broken = False  # set once the server failed to start, so we don't retry on every call


def _use_mcp() -> bool:
    return settings.use_mcp and not _mcp_broken


def _mark_broken(exc: Exception) -> None:
    global _mcp_broken
    _mcp_broken = True
    log.warning("MCP server unavailable (%s). Falling back to in-process tools.", exc)


def pick_tool(url: str) -> str:
    """Name of the MCP tool that should read this URL."""
    parsed = urlparse(url)
    host, path = parsed.netloc.lower(), parsed.path.lower()
    is_arxiv = host == "arxiv.org" or host.endswith(".arxiv.org")
    if is_arxiv and path.startswith("/abs/"):
        return "fetch_arxiv"
    if path.endswith(".pdf") or (is_arxiv and path.startswith("/pdf/")):
        return "read_pdf"
    return "fetch_webpage"


# ------------------------------------------------------------------ search
def search_web(query: str, max_results: int | None = None) -> list[dict]:
    """Return a list of {title, url, content} dicts for a query."""
    if _use_mcp():
        try:
            args = {"query": query, "max_results": max_results or settings.search_max_results}
            return json.loads(get_client().call_tool_text("web_search", args))
        except McpUnavailable as exc:
            _mark_broken(exc)
        except McpToolError as exc:
            raise SearchError(str(exc)) from exc
        except json.JSONDecodeError as exc:
            raise SearchError(f"MCP web_search returned invalid JSON: {exc}") from exc
    return _local_search_web(query, max_results)


# ------------------------------------------------------------------- fetch
def _call_fetch_tool(tool: str, url: str) -> str:
    if tool == "fetch_arxiv":
        return get_client().call_tool_text("fetch_arxiv", {"identifier": url, "full_text": True})
    return get_client().call_tool_text(tool, {"url": url})


def _local_fetch(tool: str, url: str) -> str:
    if tool == "fetch_arxiv":
        return arxiv.fetch_arxiv(url, full_text=True)
    if tool == "read_pdf":
        return pdf.read_pdf(url)
    return _local_fetch_webpage(url)


def fetch_page(url: str) -> str:
    """Return the readable text behind a URL (HTML page, PDF or arXiv paper)."""
    tool = pick_tool(url)
    if _use_mcp():
        try:
            try:
                return _call_fetch_tool(tool, url)
            except McpToolError as exc:
                # A PDF served from a URL without ".pdf": retry with the PDF reader.
                if tool == "fetch_webpage" and "application/pdf" in str(exc):
                    return _call_fetch_tool("read_pdf", url)
                raise
        except McpUnavailable as exc:
            _mark_broken(exc)
        except McpToolError as exc:
            raise FetchError(str(exc)) from exc
    try:
        return _local_fetch(tool, url)
    except FetchError as exc:
        if tool == "fetch_webpage" and "application/pdf" in str(exc):
            return pdf.read_pdf(url)
        raise
