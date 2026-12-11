"""Custom MCP server: the agent's research tools behind the Model Context Protocol.

Tools:
  web_search(query, max_results)   -> JSON list of {title, url, content}   (Tavily)
  fetch_webpage(url)               -> main text of an HTML page            (httpx + trafilatura)
  read_pdf(url)                    -> text of a PDF                        (pypdf)
  fetch_arxiv(identifier, full_text) -> title, authors, abstract (+ PDF text) of an arXiv paper

Run it by hand (waits for an MCP client on stdin/stdout):  python -m mcp_server.server
The agent starts it automatically as a subprocess (see app/tools/mcp_client.py).

IMPORTANT: a stdio MCP server talks JSON over stdout, so never print() in here.
Logging goes to stderr.
"""
import functools
import json
import logging
import sys

try:  # mcp 2.x
    from mcp.server.mcpserver import MCPServer as _Server
    from mcp.server.mcpserver.exceptions import ToolError
except ImportError:  # mcp 1.x
    from mcp.server.fastmcp import FastMCP as _Server
    from mcp.server.fastmcp.exceptions import ToolError

from app.config import settings
from app.tools import arxiv, pdf
from app.tools.fetch import FetchError, fetch_page
from app.tools.search import SearchError, search_web

logging.basicConfig(
    stream=sys.stderr,
    level=getattr(logging, settings.mcp_server_log_level.upper(), logging.WARNING),
    format="[mcp-server] %(levelname)s %(message)s",
)

mcp = _Server("research-tools")


def _expected_errors(func):
    """Turn anticipated failures (404, blocked page, bad key...) into a clean MCP tool error.

    The client gets the real message, and the server logs one line instead of a traceback.
    Any other exception is a real bug and still crashes loudly.
    """

    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        try:
            return func(*args, **kwargs)
        except (SearchError, FetchError, RuntimeError) as exc:
            raise ToolError(str(exc)) from exc

    return wrapper


@mcp.tool()
@_expected_errors
def web_search(query: str, max_results: int = 5) -> str:
    """Search the web. Returns a JSON list of {title, url, content} results."""
    return json.dumps(search_web(query, max_results))


@mcp.tool()
@_expected_errors
def fetch_webpage(url: str) -> str:
    """Download an HTML page and return its main readable text."""
    return fetch_page(url)


@mcp.tool()
@_expected_errors
def read_pdf(url: str) -> str:
    """Download a PDF from a URL and return its extracted text."""
    return pdf.read_pdf(url)


@mcp.tool()
@_expected_errors
def fetch_arxiv(identifier: str, full_text: bool = False) -> str:
    """Look up an arXiv paper by id or URL. Returns title, authors, abstract (and the PDF text if full_text)."""
    return arxiv.fetch_arxiv(identifier, full_text)


if __name__ == "__main__":
    mcp.run()  # stdio transport
