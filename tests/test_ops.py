"""Day 13 tests: readiness, rate limiting, database-outage handling and the deployment files.

Offline and fast, on the fakes from conftest.py (rate limiting is switched off there; these tests switch it on).
"""
import logging
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from sqlalchemy.exc import OperationalError

from app.api import main
from app.api.main import app
from app.api.ratelimit import SlidingWindowLimiter
from app.config import settings

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def client():
    with TestClient(app) as c:
        yield c


# ---------------------------------------------------------------- readiness
def test_ready_reports_the_database_and_which_keys_are_set(client, monkeypatch):
    monkeypatch.setattr(settings, "gemini_api_key", "super-secret-value")
    monkeypatch.setattr(settings, "tavily_api_key", "")
    r = client.get("/ready")
    assert r.status_code == 200
    assert r.json() == {"status": "ready", "database": True, "llm_key_set": True, "search_key_set": False}
    assert "super-secret-value" not in r.text  # only booleans, never the keys


def test_ready_is_503_when_the_database_is_down(client, monkeypatch):
    monkeypatch.setattr(main, "_check_database", lambda: False)
    r = client.get("/ready")
    assert r.status_code == 503 and r.json()["status"] == "not_ready" and r.json()["database"] is False
    assert client.get("/health").status_code == 200  # liveness does not depend on the database


def test_startup_warns_about_missing_keys(monkeypatch, caplog):
    monkeypatch.setattr(settings, "gemini_api_key", "")
    monkeypatch.setattr(settings, "tavily_api_key", "")
    with caplog.at_level(logging.WARNING, logger="app.api.main"):
        with TestClient(app):
            pass
    assert "GEMINI_API_KEY" in caplog.text and "TAVILY_API_KEY" in caplog.text


# ------------------------------------------------------------- database outage
def test_a_database_outage_is_a_503_without_leaking_details(client, monkeypatch):
    def boom(*args, **kwargs):
        raise OperationalError("INSERT ...", {}, Exception("password=hunter2 host=db"))

    monkeypatch.setattr(main.crud, "create_thread", boom)
    r = client.post("/chat", json={"question": "What is X?"})
    assert r.status_code == 503 and r.headers["retry-after"] == "5"
    assert "unavailable" in r.json()["detail"] and "hunter2" not in r.text


# -------------------------------------------------------------- rate limiting
def test_limiter_blocks_after_the_limit_and_recovers():
    lim = SlidingWindowLimiter()
    assert [lim.check("a", 2, 10, now=t) for t in (0, 1)] == [0.0, 0.0]
    assert lim.check("a", 2, 10, now=2) == pytest.approx(8.0)  # the oldest hit expires at t=10
    assert lim.check("a", 2, 10, now=3) == pytest.approx(7.0)  # a refused call was not counted
    assert lim.check("b", 2, 10, now=2) == 0.0  # other clients have their own window
    assert lim.check("a", 2, 10, now=10.5) == 0.0  # the first hit has expired


def test_limiter_forgets_idle_clients():
    lim = SlidingWindowLimiter()
    lim.MAX_KEYS = 2
    for name in "abc":
        lim.check(name, 5, 10, now=0)
    lim.check("d", 5, 10, now=100)
    assert list(lim._hits) == ["d"]


def test_expensive_endpoints_return_429_with_retry_after(client, monkeypatch):
    monkeypatch.setattr(settings, "rate_limit_enabled", True)
    monkeypatch.setattr(settings, "rate_limit_requests", 2)
    monkeypatch.setattr(settings, "rate_limit_window_seconds", 60)

    assert [client.post("/chat", json={"question": "What is X?"}).status_code for _ in range(2)] == [200, 200]
    r = client.post("/chat", json={"question": "What is X?"})
    assert r.status_code == 429 and int(r.headers["retry-after"]) >= 1 and "Too many" in r.json()["detail"]
    assert client.post("/chat/stream", json={"question": "What is X?"}).status_code == 429  # same budget
    assert len(client.get("/threads").json()) == 2  # the refused calls created nothing


def test_cheap_endpoints_are_never_limited(client, monkeypatch):
    monkeypatch.setattr(settings, "rate_limit_enabled", True)
    monkeypatch.setattr(settings, "rate_limit_requests", 1)
    codes = [client.get(path).status_code for path in ["/health", "/ready", "/threads", "/memories"] * 3]
    assert set(codes) == {200}


def test_forwarded_header_is_only_trusted_when_enabled(client, monkeypatch):
    monkeypatch.setattr(settings, "rate_limit_enabled", True)
    monkeypatch.setattr(settings, "rate_limit_requests", 1)
    body = {"question": "What is X?"}

    # Not trusted: the header is ignored, so two "different" callers share one budget.
    assert client.post("/chat", json=body, headers={"X-Forwarded-For": "1.1.1.1"}).status_code == 200
    assert client.post("/chat", json=body, headers={"X-Forwarded-For": "2.2.2.2"}).status_code == 429

    # Trusted (behind a proxy): each forwarded address has its own budget.
    monkeypatch.setattr(settings, "trust_proxy_headers", True)
    assert client.post("/chat", json=body, headers={"X-Forwarded-For": "3.3.3.3, 10.0.0.1"}).status_code == 200
    assert client.post("/chat", json=body, headers={"X-Forwarded-For": "4.4.4.4"}).status_code == 200
    assert client.post("/chat", json=body, headers={"X-Forwarded-For": "3.3.3.3"}).status_code == 429


# ------------------------------------------------------------ deployment files
def test_dockerignore_keeps_secrets_and_local_data_out_of_the_image():
    lines = {line.strip() for line in (ROOT / ".dockerignore").read_text().splitlines()}
    assert {".env", "*.db", ".git", ".venv"} <= lines


def test_env_example_contains_no_real_secrets():
    pairs = [
        line.split("=", 1)
        for line in (ROOT / ".env.example").read_text().splitlines()
        if line.strip() and not line.startswith("#") and "=" in line
    ]
    values = {key.strip(): value.strip() for key, value in pairs}
    for key in ("GEMINI_API_KEY", "TAVILY_API_KEY", "LANGSMITH_API_KEY"):
        assert values[key] == ""


def test_compose_takes_secrets_from_the_env_file_not_inline():
    text = (ROOT / "docker-compose.yml").read_text()
    # Ignore comments: they may name the variables when explaining where secrets come from.
    active = "\n".join(line.split("#", 1)[0] for line in text.splitlines())
    assert "env_file" in active
    assert "GEMINI_API_KEY" not in active and "TAVILY_API_KEY" not in active