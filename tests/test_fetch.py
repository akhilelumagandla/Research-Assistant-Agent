import httpx
import pytest

from app.tools.fetch import FetchError, fetch_page


def _response(url, status=200, content_type="text/html", text="<html></html>"):
    return httpx.Response(
        status, headers={"content-type": content_type}, text=text, request=httpx.Request("GET", url)
    )


def _patch_get(monkeypatch, response=None, error=None):
    def fake_get(self, url, **kwargs):
        if error:
            raise error
        return response

    monkeypatch.setattr(httpx.Client, "get", fake_get)


def test_fetch_page_wraps_http_errors(monkeypatch):
    _patch_get(monkeypatch, error=httpx.ConnectTimeout("too slow"))
    with pytest.raises(FetchError):
        fetch_page("https://example.com/slow")


def test_fetch_page_rejects_404(monkeypatch):
    _patch_get(monkeypatch, response=_response("https://example.com/x", status=404))
    with pytest.raises(FetchError):
        fetch_page("https://example.com/x")


def test_fetch_page_rejects_non_text_content(monkeypatch):
    _patch_get(monkeypatch, response=_response("https://example.com/a.pdf", content_type="application/pdf"))
    with pytest.raises(FetchError):
        fetch_page("https://example.com/a.pdf")


def test_fetch_page_rejects_pages_with_no_readable_text(monkeypatch):
    _patch_get(monkeypatch, response=_response("https://example.com/empty", text="<html><body></body></html>"))
    with pytest.raises(FetchError):
        fetch_page("https://example.com/empty")
