"""Web search tool backed by Tavily.

Wrapping the SDK in our own function keeps the rest of the code independent
of Tavily: nodes only know about `search_web()`, so we can mock it in tests
or swap the provider (or call our own MCP server on Day 5) without touching
the graph.
"""
from tavily import TavilyClient

from app.config import settings


class SearchError(Exception):
    """A single search call failed (network, rate limit, bad response)."""


def search_web(query: str, max_results: int | None = None) -> list[dict]:
    """Return a list of {title, url, content} dicts for a query."""
    if not settings.tavily_api_key:
        # Configuration problem, not a transient failure: let it propagate.
        raise RuntimeError("TAVILY_API_KEY is not set. Add it to your .env file.")
    try:
        client = TavilyClient(api_key=settings.tavily_api_key)
        response = client.search(
            query=query,
            max_results=max_results or settings.search_max_results,
            search_depth="basic",
        )
    except Exception as exc:  # SDK raises various error types
        raise SearchError(f"Search failed for {query!r}: {exc}") from exc

    return [
        {"title": r.get("title", ""), "url": r["url"], "content": r.get("content", "")}
        for r in response.get("results", [])
        if r.get("url")
    ]
