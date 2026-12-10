"""Page fetching and main-text extraction.

Like search.py, this wraps third-party libraries (httpx + trafilatura) behind
one small function, so nodes only know about `fetch_page()` and tests can
replace it. PDFs are skipped for now; the MCP server on Day 5 adds a PDF reader.

Sites such as Wikipedia reject generic or browser-faking User-Agents with a 403 and
expect an honest bot name plus a contact URL or email: see settings.fetch_user_agent.
"""
import httpx
import trafilatura

from app.config import settings



def _headers() -> dict:
    return {
        "User-Agent": settings.fetch_user_agent,
        "Accept": "text/html,application/xhtml+xml;q=0.9,text/plain;q=0.8,*/*;q=0.5",
        "Accept-Language": "en-US,en;q=0.9",
    }


class FetchError(Exception):
    """A page could not be downloaded or did not contain readable text."""


def fetch_page(url: str) -> str:
    """Download a web page and return its main text (navigation, ads and comments removed)."""
    try:
        with httpx.Client(timeout=settings.fetch_timeout, follow_redirects=True, headers=_headers()) as client:
            resp = client.get(url)
            resp.raise_for_status()
    except (httpx.HTTPError, httpx.InvalidURL) as exc:
        raise FetchError(f"Could not fetch {url}: {exc}") from exc

    content_type = resp.headers.get("content-type", "").lower()
    if "html" not in content_type and "text" not in content_type:
        raise FetchError(f"Unsupported content type {content_type!r} for {url}")

    text = trafilatura.extract(resp.text, include_comments=False, include_tables=False)
    if not text or len(text) < settings.min_page_chars:
        raise FetchError(f"No readable text extracted from {url}")
    return text[: settings.max_page_chars]
