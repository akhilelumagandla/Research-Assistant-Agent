"""Shared test setup: fake the LLM and the search API so tests are fast, free
and offline. Every test gets these fakes automatically."""
import hashlib

import pytest


class _FakeStructured:
    def __init__(self, schema):
        self.schema = schema

    def invoke(self, messages):
        return self.schema(
            sub_questions=["What is X?", "How does X work?", "What are recent developments in X?"]
        )


class _FakeLLM:
    def with_structured_output(self, schema):
        return _FakeStructured(schema)


def _fake_search(query, max_results=None):
    slug = hashlib.md5(query.encode()).hexdigest()[:8]
    return [{"title": f"Result for {query}", "url": f"https://example.com/{slug}", "content": f"Snippet about {query}"}]


@pytest.fixture(autouse=True)
def fake_external_services(monkeypatch):
    monkeypatch.setattr("app.agent.nodes.get_llm", lambda *a, **k: _FakeLLM())
    monkeypatch.setattr("app.agent.nodes.search_web", _fake_search)
