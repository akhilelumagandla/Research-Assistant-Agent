"""Day 9 tests: checkpointer, human approval and resuming runs.

Layers, from the inside out: the graph with a checkpointer, the streaming generators, the HTTP API.
Everything runs on the fakes from conftest.py, so it is offline and fast. A "restart" is simulated by
building a brand-new graph object on top of the SAME checkpointer: the saved state survives, the
Python objects do not.
"""
import json

import pytest
from fastapi.testclient import TestClient
from langgraph.checkpoint.memory import MemorySaver
from langgraph.types import Command

from app.agent import checkpoint
from app.agent.graph import build_graph, route_after_approval, route_after_critic
from app.agent.state import initial_state
from app.agent.streaming import stream_research, stream_resume
from app.api import main
from app.api.main import app
from app.config import settings

from .conftest import _FakeLLM, _fake_fetch, _fake_search

CFG = {"configurable": {"thread_id": "t1"}}


def _paused_graph(saver=None):
    """A graph on a checkpointer, run until it waits for approval."""
    saver = saver or MemorySaver()
    graph = build_graph(saver)
    graph.invoke(initial_state("q", require_approval=True), CFG)
    return graph, saver


# ------------------------------------------------------------------ routing
def test_routing_asks_a_person_only_when_requested():
    done = initial_state("q") | {"needs_revision": False}
    assert route_after_critic(done) == "__end__"
    assert route_after_critic(done | {"require_approval": True}) == "approval"
    # A draft the critic still wants rewritten goes to the writer first, approval or not.
    assert route_after_critic(done | {"needs_revision": True, "require_approval": True}) == "writer"


def test_a_rejected_draft_goes_back_to_the_writer_until_the_cap(monkeypatch):
    monkeypatch.setattr(settings, "max_human_revisions", 2)
    assert route_after_approval(initial_state("q") | {"approval": "approved"}) == "__end__"
    assert route_after_approval(initial_state("q") | {"approval": "rejected", "human_rounds": 2}) == "writer"
    assert route_after_approval(initial_state("q") | {"approval": "rejected", "human_rounds": 3}) == "__end__"


# --------------------------------------------------------------- the graph
def test_without_the_flag_a_checkpointed_run_never_pauses():
    graph = build_graph(MemorySaver())
    graph.invoke(initial_state("q"), CFG)
    assert graph.get_state(CFG).next == ()


def test_the_run_pauses_for_approval_and_survives_a_restart():
    graph, saver = _paused_graph()
    paused = graph.get_state(CFG)
    assert paused.next == ("approval",) and paused.values["draft"]
    assert any(task.interrupts for task in paused.tasks)

    restarted = build_graph(saver)  # new graph object, same saved state
    assert restarted.get_state(CFG).next == ("approval",)
    restarted.invoke(Command(resume={"approved": True}), CFG)
    final = restarted.get_state(CFG)
    assert final.next == () and final.values["approval"] == "approved"


def test_a_rejection_sends_the_feedback_to_the_writer_and_asks_again(monkeypatch):
    graph, _ = _paused_graph()
    seen = []

    class SpyLLM(_FakeLLM):
        def invoke(self, messages):
            seen.append(messages[1][1])
            return super().invoke(messages)

    monkeypatch.setattr("app.agent.nodes.get_llm", lambda *a, **k: SpyLLM())
    graph.invoke(Command(resume={"approved": False, "feedback": "Add more detail"}), CFG)

    state = graph.get_state(CFG)
    assert len(seen) == 1 and "Add more detail" in seen[0]  # the rewrite saw the person's feedback
    assert state.next == ("approval",)  # the new draft waits for approval again
    assert state.values["human_rounds"] == 1 and state.values["revision_count"] == 3


def test_a_rejection_without_feedback_still_triggers_a_rewrite():
    graph, _ = _paused_graph()
    graph.invoke(Command(resume={"approved": False}), CFG)
    assert graph.get_state(CFG).values["human_rounds"] == 1


def test_the_run_ends_after_too_many_rejections(monkeypatch):
    monkeypatch.setattr(settings, "max_human_revisions", 1)
    graph, _ = _paused_graph()
    graph.invoke(Command(resume={"approved": False, "feedback": "again"}), CFG)
    assert graph.get_state(CFG).next == ("approval",)
    graph.invoke(Command(resume={"approved": False, "feedback": "again"}), CFG)
    final = graph.get_state(CFG)
    assert final.next == () and final.values["approval"] == "rejected"


def test_a_crashed_run_continues_from_the_failed_step(monkeypatch):
    searches = []

    def counting_search(query, max_results=None):
        searches.append(query)
        return _fake_search(query, max_results)

    def boom(url):
        raise RuntimeError("network down")

    monkeypatch.setattr("app.agent.nodes.search_web", counting_search)
    monkeypatch.setattr("app.agent.nodes.fetch_page", boom)
    saver = MemorySaver()
    with pytest.raises(RuntimeError, match="network down"):
        build_graph(saver).invoke(initial_state("q"), CFG)
    assert build_graph(saver).get_state(CFG).next == ("reader",)

    monkeypatch.setattr("app.agent.nodes.fetch_page", _fake_fetch)
    graph = build_graph(saver)
    graph.invoke(None, CFG)  # None = "continue where you stopped"
    final = graph.get_state(CFG)
    assert final.next == () and final.values["draft"]
    assert len(searches) == 3  # the planner and searcher were NOT run again


# ---------------------------------------------------------- the checkpointer
def test_sqlite_checkpoints_survive_closing_and_reopening(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "checkpoint_backend", "sqlite")
    monkeypatch.setattr(settings, "checkpoint_path", str(tmp_path / "checkpoints.db"))
    checkpoint.get_checkpointer.cache_clear()

    graph = build_graph(checkpoint.get_checkpointer())
    graph.invoke(initial_state("q", require_approval=True), CFG)
    checkpoint.close_checkpointer()  # like stopping the server

    graph = build_graph(checkpoint.get_checkpointer())  # like starting it again
    assert graph.get_state(CFG).next == ("approval",)
    graph.invoke(Command(resume={"approved": True}), CFG)
    assert graph.get_state(CFG).next == ()
    checkpoint.close_checkpointer()


def test_unknown_checkpoint_backend_fails_loudly(monkeypatch):
    monkeypatch.setattr(settings, "checkpoint_backend", "redis")
    checkpoint.get_checkpointer.cache_clear()
    with pytest.raises(RuntimeError, match="CHECKPOINT_BACKEND"):
        checkpoint.get_checkpointer()


def test_delete_checkpoints_forgets_a_thread():
    saver = checkpoint.get_checkpointer()
    build_graph(saver).invoke(initial_state("q"), CFG)
    assert saver.get_tuple(CFG) is not None
    checkpoint.delete_checkpoints("t1")
    assert saver.get_tuple(CFG) is None


# --------------------------------------------------------------- streaming
def test_streaming_ends_with_approval_required_and_no_report():
    graph = build_graph(MemorySaver())
    events = list(stream_research(graph, "q", CFG, require_approval=True))
    assert events[-1]["event"] == "approval_required"
    assert all(e["event"] != "report" for e in events)
    assert ("step_start", "approval") in [(e["event"], e["data"].get("node")) for e in events]
    request = events[-1]["data"]
    assert request["question"] == "q" and request["draft"].startswith("# Report")
    assert [s["id"] for s in request["sources"]] == [1, 2, 3] and set(request["sources"][0]) == {"id", "title", "url"}


def test_stream_resume_with_a_decision_finishes_the_report():
    graph = build_graph(MemorySaver())
    list(stream_research(graph, "q", CFG, require_approval=True))
    events = list(stream_resume(graph, CFG, {"approved": True}))
    assert [e["event"] for e in events] == ["start", "step_start", "step_done", "report"]
    assert events[2]["data"]["node"] == "approval" and events[2]["data"]["approval"] == "approved"
    report = events[-1]["data"]
    assert "## Sources" in report["report"] and len(report["sources"]) == 3 and report["question"] == "q"


def test_stream_resume_after_a_rejection_runs_writer_and_critic_then_pauses_again():
    graph = build_graph(MemorySaver())
    list(stream_research(graph, "q", CFG, require_approval=True))
    events = list(stream_resume(graph, CFG, {"approved": False, "feedback": "shorter"}))
    steps = [(e["event"], e["data"]["node"]) for e in events if e["event"] in ("step_start", "step_done")]
    assert steps == [(k, n) for n in ("approval", "writer", "critic", "approval")[:3] for k in ("step_start", "step_done")] + [
        ("step_start", "approval")
    ]
    assert events[-1]["event"] == "approval_required" and events[-1]["data"]["human_rounds"] == 1


def test_stream_resume_continues_an_interrupted_run(monkeypatch):
    saver = MemorySaver()

    def boom(url):
        raise RuntimeError("network down")

    monkeypatch.setattr("app.agent.nodes.fetch_page", boom)
    failed = list(stream_research(build_graph(saver), "q", CFG))
    assert failed[-1]["event"] == "error" and "network down" in failed[-1]["data"]["detail"]

    monkeypatch.setattr("app.agent.nodes.fetch_page", _fake_fetch)
    events = list(stream_resume(build_graph(saver), CFG))
    assert events[0]["event"] == "start" and events[1]["data"]["node"] == "reader"
    assert events[-1]["event"] == "report"


# --------------------------------------------------------------------- API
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


def _ask_with_approval(client, **extra):
    r = client.post("/chat", json={"question": "What is X?", "require_approval": True, **extra})
    assert r.status_code == 200
    return r.json()


def _roles(client, thread_id):
    return [m["role"] for m in client.get(f"/threads/{thread_id}").json()["messages"]]


def test_chat_without_the_flag_is_completed_as_before(client):
    body = client.post("/chat", json={"question": "What is X?"}).json()
    assert body["status"] == "completed" and body["message_id"]
    assert client.get(f"/threads/{body['thread_id']}/run").json() == {
        "thread_id": body["thread_id"], "status": "idle", "next": [], "question": None,
        "draft": None, "sources": [], "revision_count": None,
    }


def test_chat_with_approval_returns_the_draft_and_saves_nothing_yet(client):
    body = _ask_with_approval(client)
    assert body["status"] == "awaiting_approval" and body["message_id"] is None
    assert body["report"].startswith("# Report") and len(body["sources"]) == 3
    assert _roles(client, body["thread_id"]) == ["user"]  # a draft is not chat history

    run = client.get(f"/threads/{body['thread_id']}/run").json()
    assert run["status"] == "awaiting_approval" and run["next"] == ["approval"]
    assert run["draft"] == body["report"] and run["question"] == "What is X?" and len(run["sources"]) == 3


def test_approving_saves_the_report(client):
    first = _ask_with_approval(client)
    thread_id = first["thread_id"]
    r = client.post(f"/threads/{thread_id}/resume", json={"approved": True})
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "completed" and body["message_id"] and body["thread_id"] == thread_id
    assert body["report"] == first["report"] and "## Sources" in body["report"]
    assert _roles(client, thread_id) == ["user", "assistant"]
    assert client.get(f"/threads/{thread_id}/run").json()["status"] == "idle"


def test_rejecting_asks_again_and_a_later_approval_finishes(client):
    thread_id = _ask_with_approval(client)["thread_id"]
    again = client.post(f"/threads/{thread_id}/resume", json={"approved": False, "feedback": "Add more detail"}).json()
    assert again["status"] == "awaiting_approval" and again["revision_count"] == 3
    assert _roles(client, thread_id) == ["user"]
    assert client.post(f"/threads/{thread_id}/resume", json={"approved": True}).json()["status"] == "completed"
    assert _roles(client, thread_id) == ["user", "assistant"]


def test_a_paused_run_survives_a_server_restart(client):
    thread_id = _ask_with_approval(client)["thread_id"]
    main.get_graph.cache_clear()  # the graph object is gone; the saved checkpoints are not
    assert client.get(f"/threads/{thread_id}/run").json()["status"] == "awaiting_approval"
    assert client.post(f"/threads/{thread_id}/resume", json={"approved": True}).json()["status"] == "completed"


def test_a_thread_with_an_unfinished_run_refuses_new_questions(client):
    thread_id = _ask_with_approval(client)["thread_id"]
    r = client.post("/chat", json={"question": "And Y?", "thread_id": thread_id})
    assert r.status_code == 409 and "resume" in r.json()["detail"]
    assert client.post("/chat/stream", json={"question": "And Y?", "thread_id": thread_id}).status_code == 409
    assert _roles(client, thread_id) == ["user"]  # the refused question was not saved


def test_resume_needs_a_decision_when_waiting_for_approval(client):
    thread_id = _ask_with_approval(client)["thread_id"]
    assert client.post(f"/threads/{thread_id}/resume").status_code == 400
    assert client.post(f"/threads/{thread_id}/resume", json={"feedback": "x"}).status_code == 422


def test_resume_with_nothing_to_resume_is_409(client):
    thread_id = client.post("/chat", json={"question": "What is X?"}).json()["thread_id"]
    assert client.post(f"/threads/{thread_id}/resume").status_code == 409
    assert client.post(f"/threads/{thread_id}/resume/stream").status_code == 409
    assert client.delete(f"/threads/{thread_id}/run").status_code == 409


def test_a_failed_run_is_interrupted_and_can_be_resumed(client, monkeypatch):
    def boom(url):
        raise RuntimeError("network down")

    monkeypatch.setattr("app.agent.nodes.fetch_page", boom)
    assert client.post("/chat", json={"question": "What is X?"}).status_code == 502
    (thread,) = client.get("/threads").json()
    run = client.get(f"/threads/{thread['id']}/run").json()
    assert run["status"] == "interrupted" and run["next"] == ["reader"]
    assert client.post("/chat", json={"question": "Again?", "thread_id": thread["id"]}).status_code == 409

    monkeypatch.setattr("app.agent.nodes.fetch_page", _fake_fetch)
    r = client.post(f"/threads/{thread['id']}/resume")
    assert r.status_code == 200 and r.json()["status"] == "completed"
    assert _roles(client, thread["id"]) == ["user", "assistant"]


def test_discarding_an_unfinished_run_unblocks_the_thread(client):
    thread_id = _ask_with_approval(client)["thread_id"]
    assert client.delete(f"/threads/{thread_id}/run").status_code == 204
    assert client.get(f"/threads/{thread_id}/run").json()["status"] == "idle"
    assert client.post("/chat", json={"question": "And Y?", "thread_id": thread_id}).status_code == 200


def test_run_routes_are_private_to_the_owner(client):
    thread_id = client.post("/chat", json={"question": "What is X?", "require_approval": True}, headers={"X-User": "alice"}).json()["thread_id"]
    bob = {"X-User": "bob"}
    assert client.get(f"/threads/{thread_id}/run", headers=bob).status_code == 404
    assert client.post(f"/threads/{thread_id}/resume", json={"approved": True}, headers=bob).status_code == 404
    assert client.delete(f"/threads/{thread_id}/run", headers=bob).status_code == 404
    assert client.get(f"/threads/{thread_id}/run", headers={"X-User": "alice"}).json()["status"] == "awaiting_approval"


def test_unknown_thread_is_404_for_the_run_routes(client):
    assert client.get("/threads/nope/run").status_code == 404
    assert client.post("/threads/nope/resume").status_code == 404
    assert client.delete("/threads/nope/run").status_code == 404


def test_deleting_a_thread_also_deletes_its_saved_run(client):
    thread_id = _ask_with_approval(client)["thread_id"]
    saver = checkpoint.get_checkpointer()
    assert saver.get_tuple({"configurable": {"thread_id": thread_id}}) is not None
    assert client.delete(f"/threads/{thread_id}").status_code == 204
    assert saver.get_tuple({"configurable": {"thread_id": thread_id}}) is None


def test_stream_pauses_then_resume_stream_finishes_and_saves(client):
    events = parse_sse(client.post("/chat/stream", json={"question": "What is X?", "require_approval": True}).text)
    names = [name for name, _ in events]
    assert names[0] == "start" and names[-1] == "approval_required" and "report" not in names
    paused = events[-1][1]
    thread_id = paused["thread_id"]
    assert events[0][1]["thread_id"] == thread_id and paused["draft"].startswith("# Report")
    assert _roles(client, thread_id) == ["user"]

    resumed = parse_sse(client.post(f"/threads/{thread_id}/resume/stream", json={"approved": True}).text)
    assert resumed[0][0] == "start" and resumed[-1][0] == "report"
    report = resumed[-1][1]
    assert report["thread_id"] == thread_id and report["message_id"] and "## Sources" in report["report"]
    assert _roles(client, thread_id) == ["user", "assistant"]
    assert client.get(f"/threads/{thread_id}").json()["messages"][1]["content"] == report["report"]
