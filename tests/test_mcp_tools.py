"""The gateway the agent uses (app/tools/mcp_tools.py), tested with a fake MCP client."""
import json

import pytest

from app.tools import mcp_tools
from app.tools.fetch import FetchError
from app.tools.mcp_client import McpToolError, McpUnavailable
from app.tools.search import SearchError


class FakeClient:
    def __init__(self, reply=None, error=None):
        self.reply, self.error, self.calls = reply, error, []

    def call_tool_text(self, name, arguments):
        self.calls.append((name, arguments))
        if self.error:
            raise self.error
        return self.reply(name, arguments) if callable(self.reply) else self.reply


@pytest.fixture(autouse=True)
def reset_gateway(monkeypatch):
    monkeypatch.setattr(mcp_tools, "_mcp_broken", False)
    monkeypatch.setattr(mcp_tools.settings, "use_mcp", True)


def use(monkeypatch, client):
    monkeypatch.setattr(mcp_tools, "get_client", lambda: client)
    return client


@pytest.mark.parametrize(
    "url, tool",
    [
        ("https://arxiv.org/abs/1706.03762", "fetch_arxiv"),
        ("https://arxiv.org/pdf/1706.03762", "read_pdf"),
        ("https://export.arxiv.org/pdf/1706.03762v5", "read_pdf"),
        ("https://example.com/papers/report.PDF", "read_pdf"),
        ("https://example.com/blog/post", "fetch_webpage"),
        ("https://en.wikipedia.org/wiki/Bagging", "fetch_webpage"),
    ],
)
def test_pick_tool(url, tool):
    assert mcp_tools.pick_tool(url) == tool


def test_search_web_calls_the_mcp_tool_and_parses_json(monkeypatch):
    hits = [{"title": "t", "url": "https://example.com", "content": "c"}]
    client = use(monkeypatch, FakeClient(reply=json.dumps(hits)))
    assert mcp_tools.search_web("what is x", 3) == hits
    assert client.calls == [("web_search", {"query": "what is x", "max_results": 3})]


def test_search_web_maps_tool_errors_to_search_error(monkeypatch):
    use(monkeypatch, FakeClient(error=McpToolError("rate limited")))
    with pytest.raises(SearchError, match="rate limited"):
        mcp_tools.search_web("q")


def test_search_web_rejects_invalid_json(monkeypatch):
    use(monkeypatch, FakeClient(reply="not json"))
    with pytest.raises(SearchError):
        mcp_tools.search_web("q")


def test_fetch_page_uses_the_right_tool_for_each_url(monkeypatch):
    client = use(monkeypatch, FakeClient(reply="page text"))
    mcp_tools.fetch_page("https://example.com/post")
    mcp_tools.fetch_page("https://example.com/a.pdf")
    mcp_tools.fetch_page("https://arxiv.org/abs/1706.03762")
    assert client.calls == [
        ("fetch_webpage", {"url": "https://example.com/post"}),
        ("read_pdf", {"url": "https://example.com/a.pdf"}),
        ("fetch_arxiv", {"identifier": "https://arxiv.org/abs/1706.03762", "full_text": True}),
    ]


def test_fetch_page_maps_tool_errors_to_fetch_error(monkeypatch):
    use(monkeypatch, FakeClient(error=McpToolError("403 Forbidden")))
    with pytest.raises(FetchError, match="403"):
        mcp_tools.fetch_page("https://example.com/post")


def test_fetch_page_retries_with_the_pdf_reader_for_pdfs_without_an_extension(monkeypatch):
    def reply(name, args):
        if name == "fetch_webpage":
            raise McpToolError("Unsupported content type 'application/pdf'")
        return "pdf text"

    client = use(monkeypatch, FakeClient(reply=reply))
    assert mcp_tools.fetch_page("https://example.com/download?id=7") == "pdf text"
    assert [c[0] for c in client.calls] == ["fetch_webpage", "read_pdf"]


def test_falls_back_to_local_tools_when_the_server_cannot_start(monkeypatch):
    use(monkeypatch, FakeClient(error=McpUnavailable("no server")))
    monkeypatch.setattr(mcp_tools, "_local_search_web", lambda q, n=None: [{"title": "local", "url": "u", "content": "c"}])
    monkeypatch.setattr(mcp_tools, "_local_fetch_webpage", lambda url: "local text")
    assert mcp_tools.search_web("q")[0]["title"] == "local"
    assert mcp_tools.fetch_page("https://example.com/post") == "local text"
    assert mcp_tools._mcp_broken is True


def test_broken_server_is_not_retried_on_every_call(monkeypatch):
    client = use(monkeypatch, FakeClient(error=McpUnavailable("no server")))
    monkeypatch.setattr(mcp_tools, "_local_fetch_webpage", lambda url: "local text")
    mcp_tools.fetch_page("https://example.com/1")
    mcp_tools.fetch_page("https://example.com/2")
    assert len(client.calls) == 1  # the second call went straight to the local tool


def test_use_mcp_false_skips_the_server_entirely(monkeypatch):
    monkeypatch.setattr(mcp_tools.settings, "use_mcp", False)
    client = use(monkeypatch, FakeClient(reply="should not be used"))
    monkeypatch.setattr(mcp_tools, "_local_fetch_webpage", lambda url: "local text")
    assert mcp_tools.fetch_page("https://example.com/post") == "local text"
    assert client.calls == []
