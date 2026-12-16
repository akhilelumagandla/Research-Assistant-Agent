"""Shared test setup: fake the LLM, the search API and page fetching so tests
are fast, free and offline. Every test gets these fakes automatically.

Day 8: every test also gets its own empty in-memory database, so tests never touch
research.db and never see each other's data.

Day 9: every test also gets a fresh in-memory checkpointer (never checkpoints.db), and
`BrokenGraph` replaces the hand-written "broken graph" fakes of the earlier tests.

Day 10: embeddings are faked too (a word-hashing "embedding": texts that share words get a
high cosine similarity, so recall can be tested offline), and long-term memory is switched OFF
by default, so the older tests keep seeing exactly the sources they expect. Tests of the
memory itself use the `memory_on` fixture from tests/test_memory.py.

Day 13: rate limiting is switched OFF by default (many tests call /chat several times in a row);
tests/test_ops.py switches it on."""
import hashlib
import re
from types import SimpleNamespace

import pytest
from sqlalchemy.pool import StaticPool

from app.config import settings
from app.db import session as db_session
from app.db.models import Base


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


class _FakeEmbeddings:
    """Bag-of-words vectors: every word adds 1 to one of 256 buckets. Two texts that share
    words are similar (cosine > 0); texts with no word in common are (almost always) orthogonal."""

    DIM = 256

    def _vector(self, text: str) -> list[float]:
        vector = [0.0] * self.DIM
        for word in re.findall(r"[a-z0-9]+", text.lower()):
            vector[int(hashlib.md5(word.encode()).hexdigest(), 16) % self.DIM] += 1.0
        return vector

    def embed_documents(self, texts):
        return [self._vector(t) for t in texts]

    def embed_query(self, text):
        return self._vector(text)


class BrokenGraph:
    """A fake compiled graph whose run raises `error`. It reports 'no unfinished run' to get_state()."""

    def __init__(self, error: Exception):
        self.error = error

    def get_state(self, config):
        return SimpleNamespace(next=(), values={}, tasks=())

    def invoke(self, *args, **kwargs):
        raise self.error

    def stream(self, *args, **kwargs):
        raise self.error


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


@pytest.fixture(autouse=True)
def fake_embeddings_and_no_memory(monkeypatch):
    """Offline embeddings, and long-term memory off unless a test asks for it."""
    fake = _FakeEmbeddings()
    monkeypatch.setattr("app.memory.embeddings.get_embeddings", lambda: fake)
    monkeypatch.setattr(settings, "memory_enabled", False)


@pytest.fixture(autouse=True)
def isolated_database(monkeypatch):
    """A fresh in-memory SQLite database per test. StaticPool keeps one shared connection,
    which the API's worker threads need (a plain in-memory database exists per connection)."""
    engine = db_session.make_engine("sqlite://", poolclass=StaticPool)
    Base.metadata.create_all(engine)
    original_engine = db_session.engine
    monkeypatch.setattr(db_session, "engine", engine)  # init_db() uses this
    db_session.SessionLocal.configure(bind=engine)  # every session in the app uses this
    yield engine
    db_session.SessionLocal.configure(bind=original_engine)
    engine.dispose()


@pytest.fixture(autouse=True)
def memory_checkpointer(monkeypatch):
    """A fresh in-memory checkpointer per test, so tests never write checkpoints.db or see each other's runs.

    Clearing the caches *during* a test (main.get_graph.cache_clear()) simulates a server restart
    for the graph object, while the saved checkpoints survive: exactly what a real restart looks like.
    """
    from app.agent import checkpoint
    from app.api import main

    # Keep the real cached function: some tests replace main.get_graph with a fake, and this fixture's
    # teardown runs BEFORE monkeypatch puts the real one back.
    real_get_graph = main.get_graph

    monkeypatch.setattr(settings, "checkpoint_backend", "memory")
    checkpoint.get_checkpointer.cache_clear()
    real_get_graph.cache_clear()
    yield
    checkpoint.get_checkpointer.cache_clear()
    real_get_graph.cache_clear()


@pytest.fixture(autouse=True)
def no_rate_limit(monkeypatch):
    """Rate limiting is OFF in tests (many of them call /chat several times); tests/test_ops.py switches it on."""
    from app.api.ratelimit import limiter

    monkeypatch.setattr(settings, "rate_limit_enabled", False)
    limiter.reset()
    yield
    limiter.reset()
