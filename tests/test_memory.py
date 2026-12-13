"""Day 10 tests: long-term memory (app/memory), the recall node, the reader merge and /memories.

Everything runs on the fakes from conftest.py (word-hashing embeddings, in-memory SQLite), so it is
offline and fast. Real pgvector (PostgreSQL) is not needed: the SQLite path of store.search() computes
the same cosine similarity in Python. Memory is OFF by default in the tests; `memory_on` switches it on.
"""
import hashlib
from datetime import timedelta

import pytest
from fastapi.testclient import TestClient

from app.agent import nodes
from app.agent.state import initial_state
from app.api.main import app
from app.config import settings
from app.db import crud
from app.db.models import _utcnow
from app.db.session import SessionLocal
from app.memory import embeddings, service, store


BOOSTING = "Boosting combines weak learners sequentially so each one fixes earlier errors."
CATS = "Cats are small furry animals that purr."


@pytest.fixture
def memory_on(monkeypatch):
    monkeypatch.setattr(settings, "memory_enabled", True)


@pytest.fixture
def db():
    with SessionLocal() as session:
        yield session


@pytest.fixture
def client():
    with TestClient(app) as c:
        yield c


def _user_and_thread(db, name="akhil"):
    user = crud.get_or_create_user(db, name)
    return user, crud.create_thread(db, user, "T")


def _source(i, text=BOOSTING, **extra):
    return {"id": i, "url": f"https://example.com/{i}", "title": f"Title {i}", "passages": [text], **extra}


def _item(url, text, question="q"):
    return {"url": url, "title": "t", "content": text, "question": question, "embedding": embeddings.embed_documents([text])[0]}


def _report(*cited):
    body = " ".join(f"Claim [{n}]." for n in cited)
    return f"# R\n\n{body}\n\n## Sources\n\n- [9] [Not cited](https://example.com/9)"


# ------------------------------------------------------------ embeddings
def test_embeddings_are_unit_length_and_empty_input_is_fine():
    vector = embeddings.embed_query("boosting weak learners")
    assert abs(sum(x * x for x in vector) - 1.0) < 1e-9
    assert embeddings.embed_documents([]) == []


# ----------------------------------------------------------------- store
def test_search_ranks_by_similarity_and_applies_the_threshold(db):
    user, thread = _user_and_thread(db)
    store.upsert(db, user.id, thread.id, [_item("https://a/boost", BOOSTING), _item("https://a/cats", CATS)])
    query = embeddings.embed_query("weak learners boosting")

    strict = store.search(db, user.id, query, k=5, min_score=0.3)
    assert [m.url for m, _ in strict] == ["https://a/boost"] and strict[0][1] > 0.5

    everything = store.search(db, user.id, query, k=5, min_score=0.0)
    assert [m.url for m, _ in everything] == ["https://a/boost", "https://a/cats"]
    assert len(store.search(db, user.id, query, k=1)) == 1


def test_search_only_sees_the_users_own_memories_and_respects_since(db):
    alice, thread = _user_and_thread(db, "alice")
    bob = crud.get_or_create_user(db, "bob")
    store.upsert(db, alice.id, thread.id, [_item("https://a/boost", BOOSTING)])
    query = embeddings.embed_query("boosting")

    assert store.search(db, bob.id, query, k=5) == []
    assert len(store.search(db, alice.id, query, k=5, since=_utcnow() - timedelta(days=1))) == 1
    assert store.search(db, alice.id, query, k=5, since=_utcnow() + timedelta(days=1)) == []


def test_upsert_refreshes_the_row_for_a_known_url(db):
    user, thread = _user_and_thread(db)
    store.upsert(db, user.id, thread.id, [_item("https://a/1", BOOSTING, question="old question")])
    store.upsert(db, user.id, thread.id, [_item("https://a/1", CATS, question="new question")])
    (row,) = store.list_memories(db, user.id)
    assert row.question == "new question" and row.content == CATS
    assert store.count_memories(db, user.id) == 1


def test_delete_memory_and_delete_all(db):
    user, thread = _user_and_thread(db)
    store.upsert(db, user.id, thread.id, [_item("https://a/1", BOOSTING), _item("https://a/2", CATS)])
    first = store.list_memories(db, user.id)[0]
    other = crud.get_or_create_user(db, "other")
    assert store.get_memory(db, other.id, first.id) is None  # someone else's memory looks missing
    store.delete_memory(db, first)
    assert store.count_memories(db, user.id) == 1
    assert store.delete_all(db, user.id) == 1 and store.count_memories(db, user.id) == 0


def test_deleting_a_thread_deletes_its_memories(db):
    user, thread = _user_and_thread(db)
    store.upsert(db, user.id, thread.id, [_item("https://a/1", BOOSTING)])
    crud.delete_thread(db, thread)
    db.expire_all()
    assert store.count_memories(db, user.id) == 0


# --------------------------------------------------------------- service
def test_cited_source_ids_ignores_the_sources_list():
    report = "# R\n\nA [1][3]. B [2, 3].\n\n## Sources\n\n- [1] [T](u)\n- [9] [x](y)"
    assert service.cited_source_ids(report) == {1, 2, 3}


def test_remember_run_keeps_only_cited_sources_and_skips_recalled_ones(memory_on, db):
    user, thread = _user_and_thread(db)
    sources = [_source(1), _source(2, CATS), _source(3, from_memory=True)]
    assert service.remember_run(thread.id, "my question", _report(1, 3), sources) == 1
    (row,) = store.list_memories(db, user.id)
    assert row.url == "https://example.com/1" and row.question == "my question" and row.thread_id == thread.id
    assert row.content == BOOSTING and row.embedding


def test_remember_run_does_nothing_when_memory_is_off(db):
    user, thread = _user_and_thread(db)
    assert service.remember_run(thread.id, "q", _report(1), [_source(1)]) == 0
    assert store.count_memories(db, user.id) == 0


def test_remember_run_survives_an_embedding_failure(memory_on, db, monkeypatch):
    def boom(texts):
        raise RuntimeError("embedding API down")

    monkeypatch.setattr(embeddings, "embed_documents", boom)
    user, thread = _user_and_thread(db)
    assert service.remember_run(thread.id, "q", _report(1), [_source(1)]) == 0


def test_recall_returns_only_relevant_findings(memory_on, db, monkeypatch):
    monkeypatch.setattr(settings, "memory_min_score", 0.25)
    user, thread = _user_and_thread(db)
    service.remember_run(thread.id, "boosting?", _report(1, 2), [_source(1), _source(2, CATS)])

    hits = service.recall_for_question(user.id, "how does boosting combine weak learners")
    assert [h["url"] for h in hits] == ["https://example.com/1"]
    assert hits[0]["passages"] == [BOOSTING] and hits[0]["question"] == "boosting?" and hits[0]["score"] > 0.25
    assert service.recall_for_question(user.id + 1, "boosting weak learners") == []  # another user


def test_recall_respects_the_age_limit(memory_on, db, monkeypatch):
    monkeypatch.setattr(settings, "memory_min_score", 0.0)
    user, thread = _user_and_thread(db)
    service.remember_run(thread.id, "q", _report(1), [_source(1)])
    row = store.list_memories(db, user.id)[0]
    row.created_at = _utcnow() - timedelta(days=200)
    db.commit()
    assert service.recall_for_question(user.id, "boosting") == []  # default limit: 90 days
    monkeypatch.setattr(settings, "memory_max_age_days", 0)  # 0 = no limit
    assert len(service.recall_for_question(user.id, "boosting")) == 1


def test_recall_failure_returns_nothing(memory_on, monkeypatch):
    def boom(text):
        raise RuntimeError("embedding API down")

    monkeypatch.setattr(embeddings, "embed_query", boom)
    assert service.recall_for_question(1, "q") == []


# ------------------------------------------------------ nodes (recall, reader)
def test_recall_node_without_a_user_recalls_nothing(memory_on):
    assert nodes.recall(initial_state("q")) == {"memories": []}


def test_recall_node_returns_the_users_findings(memory_on, db, monkeypatch):
    monkeypatch.setattr(settings, "memory_min_score", 0.25)
    user, thread = _user_and_thread(db)
    service.remember_run(thread.id, "q0", _report(1), [_source(1)])
    out = nodes.recall(initial_state("boosting weak learners", user_id=user.id))
    assert [m["url"] for m in out["memories"]] == ["https://example.com/1"]


def _entry(sub_question, *urls):
    hits = [{"title": f"title {u}", "url": f"https://example.com/{u}", "content": f"snippet {u}"} for u in urls]
    return {"sub_question": sub_question, "results": hits, "error": None}


def test_reader_appends_recalled_findings_after_the_fresh_sources():
    old = {"memory_id": 1, "url": "https://old.example/a", "title": "Old", "passages": ["old text"], "question": "q0", "created_at": "", "score": 0.9}
    duplicate = {**old, "memory_id": 2, "url": "https://example.com/p1"}  # the fresh search found this page again
    state = initial_state("q") | {"search_results": [_entry("a", "p1")], "memories": [old, duplicate]}
    sources = nodes.reader(state)["sources"]
    assert [s["url"] for s in sources] == ["https://example.com/p1", "https://old.example/a"]
    assert [s["id"] for s in sources] == [1, 2]
    assert sources[1]["from_memory"] is True and sources[1]["passages"] == ["old text"]
    assert "from_memory" not in sources[0]


def test_reader_works_for_a_state_saved_before_day_10():
    state = initial_state("q") | {"search_results": [_entry("a", "p1")]}
    del state["memories"]
    assert len(nodes.reader(state)["sources"]) == 1


# --------------------------------------------------------------------- API
def _other_search(query, max_results=None):
    slug = hashlib.md5(query.encode()).hexdigest()[:8]
    return [{"title": f"New {query}", "url": f"https://other.example/{slug}", "content": "c"}]


def test_a_finished_report_is_remembered_and_recalled_in_a_new_thread(client, memory_on, monkeypatch):
    monkeypatch.setattr(settings, "memory_min_score", 0.0)  # the fake embeddings are crude: accept any match
    first = client.post("/chat", json={"question": "What is X?"}).json()
    old_urls = {s["url"] for s in first["sources"]}
    remembered = client.get("/memories").json()
    assert len(remembered) == 3 and {m["url"] for m in remembered} == old_urls
    assert all(m["question"] == "What is X?" and m["thread_id"] == first["thread_id"] for m in remembered)

    monkeypatch.setattr("app.agent.nodes.search_web", _other_search)  # a new search finds different pages
    second = client.post("/chat", json={"question": "Tell me about X"}).json()
    assert second["thread_id"] != first["thread_id"]
    urls = [s["url"] for s in second["sources"]]
    assert len(urls) == 6 and old_urls <= set(urls)  # 3 fresh + the 3 remembered findings
    assert [u for u in urls[:3] if u in old_urls] == []  # fresh sources come first
    assert len(client.get("/memories").json()) == 6  # the new fresh sources were remembered too


def test_streaming_reports_how_many_findings_were_recalled(client, memory_on, monkeypatch):
    import json

    monkeypatch.setattr(settings, "memory_min_score", 0.0)
    client.post("/chat", json={"question": "What is X?"})
    monkeypatch.setattr("app.agent.nodes.search_web", _other_search)
    text = client.post("/chat/stream", json={"question": "Tell me about X"}).text
    done = {}
    for block in text.strip().split("\n\n"):
        name_line, data_line = block.split("\n", 1)
        if name_line == "event: step_done":
            data = json.loads(data_line[len("data: "):])
            done[data["node"]] = data
    assert done["recall"]["recalled"] == 3 and done["reader"]["recalled"] == 3
    assert len(client.get("/memories").json()) == 6


def test_nothing_is_remembered_while_a_draft_waits_for_approval(client, memory_on):
    body = client.post("/chat", json={"question": "What is X?", "require_approval": True}).json()
    assert body["status"] == "awaiting_approval" and client.get("/memories").json() == []
    client.post(f"/threads/{body['thread_id']}/resume", json={"approved": True})
    assert len(client.get("/memories").json()) == 3  # remembered once the report is final


def test_memory_off_remembers_nothing(client):
    assert client.post("/chat", json={"question": "What is X?"}).status_code == 200
    assert client.get("/memories").json() == []
    assert client.get("/memories/search", params={"q": "thing"}).status_code == 409


def test_a_broken_embedding_service_does_not_break_the_run(client, memory_on, monkeypatch):
    def boom():
        raise RuntimeError("embedding API down")

    monkeypatch.setattr("app.memory.embeddings.get_embeddings", boom)
    r = client.post("/chat", json={"question": "What is X?"})
    assert r.status_code == 200 and r.json()["message_id"]
    assert client.get("/memories").json() == []


def test_memory_endpoints_list_search_and_delete(client, memory_on):
    client.post("/chat", json={"question": "What is X?"})
    items = client.get("/memories").json()
    assert len(items) == 3 and set(items[0]) == {"id", "url", "title", "snippet", "question", "thread_id", "created_at", "score"}
    assert items[0]["score"] is None and len(client.get("/memories?limit=1").json()) == 1

    hits = client.get("/memories/search", params={"q": "What is X", "limit": 2}).json()
    assert len(hits) == 2 and all(h["score"] is not None for h in hits)
    assert hits[0]["score"] >= hits[1]["score"]
    assert client.get("/memories/search", params={"q": "x"}).status_code == 422

    target = items[0]["id"]
    assert client.delete(f"/memories/{target}").status_code == 204
    assert client.delete(f"/memories/{target}").status_code == 404
    assert len(client.get("/memories").json()) == 2
    assert client.delete("/memories").json() == {"deleted": 2}
    assert client.get("/memories").json() == []


def test_memories_are_private_to_their_owner(client, memory_on):
    client.post("/chat", json={"question": "What is X?"}, headers={"X-User": "alice"})
    bob = {"X-User": "bob"}
    alice_item = client.get("/memories", headers={"X-User": "alice"}).json()[0]
    assert client.get("/memories", headers=bob).json() == []
    assert client.get("/memories/search", params={"q": "What is X"}, headers=bob).json() == []
    assert client.delete(f"/memories/{alice_item['id']}", headers=bob).status_code == 404
    assert client.delete("/memories", headers=bob).json() == {"deleted": 0}
    assert len(client.get("/memories", headers={"X-User": "alice"}).json()) == 3


def test_deleting_a_thread_through_the_api_forgets_its_findings(client, memory_on):
    thread_id = client.post("/chat", json={"question": "What is X?"}).json()["thread_id"]
    assert len(client.get("/memories").json()) == 3
    assert client.delete(f"/threads/{thread_id}").status_code == 204
    assert client.get("/memories").json() == []
