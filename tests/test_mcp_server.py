"""End-to-end: start the REAL MCP server as a subprocess and talk to it over stdio.

Offline: the PDF is served from a local HTTP server. These tests take a few seconds
because they spawn `python -m mcp_server.server`.
"""
import http.server
import threading

import pytest

from app.tools.mcp_client import McpToolClient, McpToolError

from .test_pdf_arxiv import LONG_TEXT, make_pdf


@pytest.fixture(scope="module")
def client():
    c = McpToolClient()
    yield c
    c.close()


@pytest.fixture(scope="module")
def pdf_url():
    body = make_pdf(LONG_TEXT)

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(200)
            self.send_header("Content-Type", "application/pdf")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_port}/paper.pdf"
    server.shutdown()


def test_server_exposes_the_four_tools(client):
    assert set(client.list_tools()) == {"web_search", "fetch_webpage", "read_pdf", "fetch_arxiv"}


def test_read_pdf_works_through_mcp(client, pdf_url):
    text = client.call_tool_text("read_pdf", {"url": pdf_url})
    assert "Gradient boosting builds trees" in text


def test_tool_errors_reach_the_client_with_their_message(client):
    with pytest.raises(McpToolError, match="Not a valid arXiv id"):
        client.call_tool_text("fetch_arxiv", {"identifier": "not an id"})


def test_the_session_handles_calls_from_several_threads(client, pdf_url):
    from concurrent.futures import ThreadPoolExecutor

    with ThreadPoolExecutor(4) as pool:
        results = list(pool.map(lambda _: client.call_tool_text("read_pdf", {"url": pdf_url}), range(6)))
    assert all("Gradient boosting" in r for r in results)
    assert client.calls["read_pdf"] >= 6
