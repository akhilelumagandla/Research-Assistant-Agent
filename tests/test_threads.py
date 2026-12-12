"""Day 8 tests: /threads endpoints and the saving of messages by /chat and /chat/stream.

The agent runs on the fakes from conftest.py and every test has its own in-memory database.
"""
import json
from datetime import datetime, timezone

import pytest
from fastapi.testclient import TestClient

from app.api import main
from app.api.main import app
from app.db.models import Thread
from app.db.session import SessionLocal


@pytest.fixture
def client():
    with TestClient(app) as c:
        yield c


def parse_sse(text: str) -> list[tuple[str, dict]]:
    out = []
    for block in text.strip().split("\n\n"):
        name_line, data_line = block.split("\n", 1)
        out.append((name_line[len("event: "):], json.loads(data_line[len("data: "):])))
    return out


def _set_updated(thread_id: str, year: int) -> None:
    """Give a thread a known 'last activity' time, so ordering tests do not depend on the clock."""
    with SessionLocal() as db:
        db.get(Thread, thread_id).updated_at = datetime(year, 1, 1, tzinfo=timezone.utc)
        db.commit()


def _history(client, thread_id, **headers):
    r = client.get(f"/threads/{thread_id}", headers=headers)
    assert r.status_code == 200
    return r.json()


# ------------------------------------------------------------------- /chat
def test_chat_creates_a_thread_and_saves_both_messages(client):
    r = client.post("/chat", json={"question": "What is X?"})
    assert r.status_code == 200
    body = r.json()
    assert body["thread_id"] and body["message_id"]

    thread = _history(client, body["thread_id"])
    assert thread["title"] == "What is X?"
    assert [(m["role"], m["content"][:8]) for m in thread["messages"]] == [("user", "What is "), ("assistant", "# Report")]
    answer = thread["messages"][1]
    assert answer["id"] == body["message_id"]
    assert len(answer["sources"]) == 3 and answer["revision_count"] == 2 and answer["sub_questions"]
    assert thread["messages"][0]["sources"] == []  # the question carries no report extras


def test_chat_with_a_thread_id_appends_to_that_thread(client):
    first = client.post("/chat", json={"question": "What is X?"}).json()
    second = client.post("/chat", json={"question": "And what about Y?", "thread_id": first["thread_id"]}).json()
    assert second["thread_id"] == first["thread_id"]
    thread = _history(client, first["thread_id"])
    assert [m["role"] for m in thread["messages"]] == ["user", "assistant", "user", "assistant"]
    assert thread["title"] == "What is X?"  # the title stays that of the first question
    assert len(client.get("/threads").json()) == 1


def test_chat_with_an_unknown_thread_is_404_and_creates_nothing(client):
    r = client.post("/chat", json={"question": "What is X?", "thread_id": "nope"})
    assert r.status_code == 404
    assert client.get("/threads").json() == []


def test_a_failed_run_still_keeps_the_question(client, monkeypatch):
    class Broken:
        def invoke(self, state):
            raise RuntimeError("All searches failed or returned nothing")

    monkeypatch.setattr(main, "get_graph", lambda: Broken())
    assert client.post("/chat", json={"question": "What is X?"}).status_code == 502
    (thread,) = client.get("/threads").json()
    assert [m["role"] for m in _history(client, thread["id"])["messages"]] == ["user"]


def test_the_report_is_still_returned_when_saving_it_fails(client, monkeypatch):
    def boom(*args, **kwargs):
        raise RuntimeError("disk full")

    monkeypatch.setattr(main.crud, "save_answer", boom)
    r = client.post("/chat", json={"question": "What is X?"})
    assert r.status_code == 200
    assert r.json()["report"].startswith("# Report") and r.json()["message_id"] is None


# ------------------------------------------------------------- /chat/stream
def test_stream_saves_the_report_and_reports_the_thread(client):
    events = parse_sse(client.post("/chat/stream", json={"question": "What is X?"}).text)
    start, report = events[0][1], events[-1][1]
    assert events[0][0] == "start" and events[-1][0] == "report"
    assert start["thread_id"] == report["thread_id"] and report["message_id"]

    messages = _history(client, report["thread_id"])["messages"]
    assert [m["role"] for m in messages] == ["user", "assistant"]
    assert messages[1]["content"] == report["report"]  # the saved text is the finalized report


def test_stream_continues_an_existing_thread(client):
    thread_id = client.post("/chat", json={"question": "What is X?"}).json()["thread_id"]
    events = parse_sse(client.post("/chat/stream", json={"question": "And Y?", "thread_id": thread_id}).text)
    assert events[-1][1]["thread_id"] == thread_id
    assert len(_history(client, thread_id)["messages"]) == 4


def test_stream_with_an_unknown_thread_is_404_before_streaming(client):
    r = client.post("/chat/stream", json={"question": "What is X?", "thread_id": "nope"})
    assert r.status_code == 404


def test_stream_failure_keeps_the_question_but_saves_no_report(client, monkeypatch):
    class Broken:
        def stream(self, state, stream_mode=None):
            raise RuntimeError("All searches failed or returned nothing")

    monkeypatch.setattr(main, "get_graph", lambda: Broken())
    events = parse_sse(client.post("/chat/stream", json={"question": "What is X?"}).text)
    assert events[-1][0] == "error"
    (thread,) = client.get("/threads").json()
    assert [m["role"] for m in _history(client, thread["id"])["messages"]] == ["user"]


# ----------------------------------------------------------------- /threads
def test_create_thread_with_and_without_a_body(client):
    named = client.post("/threads", json={"title": "  My topic  "})
    assert named.status_code == 201
    assert named.json()["title"] == "My topic" and named.json()["message_count"] == 0
    assert client.post("/threads").json()["title"] == "New chat"


def test_the_first_question_names_an_untitled_thread(client):
    thread_id = client.post("/threads").json()["id"]
    client.post("/chat", json={"question": "What is X?", "thread_id": thread_id})
    assert _history(client, thread_id)["title"] == "What is X?"


def test_threads_are_listed_most_recently_active_first(client):
    ids = {name: client.post("/threads", json={"title": name}).json()["id"] for name in "ABC"}
    _set_updated(ids["A"], 2026)
    _set_updated(ids["B"], 2025)
    _set_updated(ids["C"], 2024)
    assert [t["title"] for t in client.get("/threads").json()] == ["A", "B", "C"]
    assert [t["title"] for t in client.get("/threads?limit=1&offset=1").json()] == ["B"]


@pytest.mark.parametrize("query", ["limit=0", "limit=101", "offset=-1"])
def test_list_threads_validates_paging(client, query):
    assert client.get(f"/threads?{query}").status_code == 422


def test_list_shows_message_counts(client):
    client.post("/chat", json={"question": "What is X?"})
    (thread,) = client.get("/threads").json()
    assert thread["message_count"] == 2


def test_rename_thread(client):
    thread_id = client.post("/threads").json()["id"]
    r = client.patch(f"/threads/{thread_id}", json={"title": " Renamed "})
    assert r.status_code == 200 and r.json()["title"] == "Renamed"
    assert _history(client, thread_id)["title"] == "Renamed"


@pytest.mark.parametrize("payload", [{}, {"title": ""}, {"title": "   "}, {"title": "x" * 121}])
def test_rename_rejects_bad_titles(client, payload):
    thread_id = client.post("/threads").json()["id"]
    assert client.patch(f"/threads/{thread_id}", json=payload).status_code == 422


def test_delete_thread_removes_it_and_its_messages(client):
    thread_id = client.post("/chat", json={"question": "What is X?"}).json()["thread_id"]
    assert client.delete(f"/threads/{thread_id}").status_code == 204
    assert client.get(f"/threads/{thread_id}").status_code == 404
    assert client.get("/threads").json() == []


def test_unknown_thread_is_404_for_read_rename_and_delete(client):
    assert client.get("/threads/nope").status_code == 404
    assert client.patch("/threads/nope", json={"title": "x"}).status_code == 404
    assert client.delete("/threads/nope").status_code == 404


# -------------------------------------------------------------------- users
def test_each_user_only_sees_their_own_threads(client):
    thread_id = client.post("/chat", json={"question": "What is X?"}, headers={"X-User": "alice"}).json()["thread_id"]

    assert len(client.get("/threads", headers={"X-User": "alice"}).json()) == 1
    assert client.get("/threads", headers={"X-User": "bob"}).json() == []
    # Someone else's thread looks exactly like a missing one.
    assert client.get(f"/threads/{thread_id}", headers={"X-User": "bob"}).status_code == 404
    assert client.delete(f"/threads/{thread_id}", headers={"X-User": "bob"}).status_code == 404
    assert client.post("/chat", json={"question": "Hi there", "thread_id": thread_id}, headers={"X-User": "bob"}).status_code == 404
    assert client.get(f"/threads/{thread_id}", headers={"X-User": "alice"}).status_code == 200


def test_requests_without_a_header_use_the_default_user(client):
    thread_id = client.post("/threads").json()["id"]
    assert client.get("/threads", headers={"X-User": "default"}).json()[0]["id"] == thread_id


@pytest.mark.parametrize("name", ["has space", "a/b", "x" * 51, "semi;colon"])
def test_invalid_usernames_are_rejected(client, name):
    assert client.get("/threads", headers={"X-User": name}).status_code == 400
