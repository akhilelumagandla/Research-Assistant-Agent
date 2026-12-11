"""Shared test setup: fake the LLM, the search API and page fetching so tests
are fast, free and offline. Every test gets these fakes automatically."""
import hashlib
from types import SimpleNamespace

import pytest


class _FakeStructured:
    def __init__(self, schema):
        self.schema = schema

    def invoke(self, messages):
        if "verdict" in self.schema.model_fields:  # the critic's schema
            # Always finds a problem, so the revise loop runs until the cap stops it.
            return self.schema(
                verdict="REVISE",
                unsupported_claims=["claim X is not supported by source 1"],
                feedback="Fix claim X.",
            )
        return self.schema(
            sub_questions=["What is X?", "How does X work?", "What are recent developments in X?"]
        )


class _FakeLLM:
    def with_structured_output(self, schema):
        return _FakeStructured(schema)

    def invoke(self, messages):
        # Cites sources 1-3, plus [3, 99] where 99 does not exist.
        return SimpleNamespace(content="# Report\n\nX is a thing [1][2]. It works well [3, 99].")


def _fake_search(query, max_results=None):
    slug = hashlib.md5(query.encode()).hexdigest()[:8]
    return [{"title": f"Result for {query}", "url": f"https://example.com/{slug}", "content": f"Snippet about {query}"}]


def _fake_fetch(url):
    return f"Full page text from {url}.\n" + "More readable content on this page. " * 10


@pytest.fixture(autouse=True)
def fake_external_services(monkeypatch):
    monkeypatch.setattr("app.agent.nodes.get_llm", lambda *a, **k: _FakeLLM())
    monkeypatch.setattr("app.agent.nodes.search_web", _fake_search)
    monkeypatch.setattr("app.agent.nodes.fetch_page", _fake_fetch)
    # Retry backoff must not make tests slow.
    monkeypatch.setattr("app.agent.retry.time.sleep", lambda seconds: None)
