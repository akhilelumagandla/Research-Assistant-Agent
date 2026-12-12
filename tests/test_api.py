"""API tests: the agent runs on the fakes from conftest.py, so they are offline and fast."""
import pytest
from fastapi.testclient import TestClient

from app.api import main
from app.api.main import app

from .conftest import BrokenGraph


@pytest.fixture
def client():
    with TestClient(app) as c:  # "with" also runs startup/shutdown (the lifespan)
        yield c


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"


def test_chat_returns_a_cited_report(client):
    r = client.post("/chat", json={"question": "What is X?"})
    assert r.status_code == 200
    body = r.json()
    assert body["question"] == "What is X?"
    assert body["status"] == "completed"
    assert body["report"].startswith("# Report")
    assert "## Sources" in body["report"]
    assert len(body["sources"]) == 3
    assert body["sources"][0].keys() == {"id", "title", "url"}  # passages are not leaked
    assert body["sub_questions"]
    assert body["revision_count"] == 2  # the fake critic always asks for a rewrite, until the cap
    assert body["elapsed_seconds"] >= 0


def test_chat_strips_whitespace_from_the_question(client):
    r = client.post("/chat", json={"question": "   What is X?   "})
    assert r.status_code == 200
    assert r.json()["question"] == "What is X?"


@pytest.mark.parametrize("payload", [{}, {"question": ""}, {"question": "  a  "}, {"question": "x" * 501}, {"question": 123}])
def test_chat_rejects_invalid_requests(client, payload):
    assert client.post("/chat", json=payload).status_code == 422


def _broken_graph(error):
    return lambda: BrokenGraph(error)


def test_chat_returns_502_when_the_agent_fails_in_a_known_way(client, monkeypatch):
    monkeypatch.setattr(main, "get_graph", _broken_graph(RuntimeError("All searches failed or returned nothing")))
    r = client.post("/chat", json={"question": "What is X?"})
    assert r.status_code == 502
    assert "All searches failed" in r.json()["detail"]


def test_chat_returns_500_without_leaking_details_on_unexpected_errors(client, monkeypatch):
    monkeypatch.setattr(main, "get_graph", _broken_graph(KeyError("secret internal detail")))
    r = client.post("/chat", json={"question": "What is X?"})
    assert r.status_code == 500
    assert "secret" not in r.text


def test_openapi_docs_are_served(client):
    assert client.get("/openapi.json").status_code == 200
    assert client.get("/docs").status_code == 200
