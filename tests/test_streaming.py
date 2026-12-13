"""Day 7 tests: the event generator (app/agent/streaming.py) and POST /chat/stream.
(Day 9 adds tests for pausing and resuming in tests/test_approval.py, Day 10 for memory in tests/test_memory.py.)

Everything runs on the fakes from conftest.py, so it is offline and fast.
The default fake LLM is not a real chat model, so it emits no tokens; the token tests
swap in LangChain's FakeListChatModel, which streams its answer character by character.
"""
import json

import pytest
from fastapi.testclient import TestClient
from langchain_core.language_models.fake_chat_models import FakeListChatModel

from app.agent.graph import build_graph
from app.agent.streaming import stream_research
from app.api import main
from app.api.main import app
from app.tools.search import SearchError

from .conftest import BrokenGraph, _FakeLLM


class TokenStreamingLLM(_FakeLLM):
    """Structured output (planner, critic) stays canned; the writer's free-text call is a real
    chat model, so LangGraph can capture its tokens."""

    def __init__(self):
        self.chat = FakeListChatModel(responses=["# Report\n\nX is a thing [1][2]."])

    def invoke(self, messages):
        return self.chat.invoke(messages)


def _run(question="What is X?"):
    return list(stream_research(build_graph(), question))


def _steps(events):
    return [(e["event"], e["data"]["node"]) for e in events if e["event"] in ("step_start", "step_done")]


# ------------------------------------------------------------- generator
def test_events_follow_the_graph_including_the_revise_loop():
    events = _run()
    assert events[0] == {"event": "start", "data": {"question": "What is X?"}}
    assert events[-1]["event"] == "report"
    # Day 10: the run starts with the memory lookup. The fake critic always asks for a rewrite,
    # so writer and critic run twice.
    order = ["recall", "planner", "searcher", "reader", "writer", "critic", "writer", "critic"]
    assert _steps(events) == [(kind, n) for n in order for kind in ("step_start", "step_done")]


def test_writer_and_critic_starts_carry_the_round_number():
    events = _run()
    rounds = [(e["data"]["node"], e["data"]["round"]) for e in events if e["event"] == "step_start" and "round" in e["data"]]
    assert rounds == [("writer", 1), ("critic", 1), ("writer", 2), ("critic", 2)]


def test_step_done_carries_a_small_summary():
    done = {}
    for e in _run():
        if e["event"] == "step_done":
            done.setdefault(e["data"]["node"], e["data"])
    assert done["recall"]["recalled"] == 0  # no user, so nothing is recalled
    assert len(done["planner"]["sub_questions"]) == 3
    assert done["searcher"]["searches"] == 3 and done["searcher"]["failed_searches"] == 0
    assert [s["id"] for s in done["reader"]["sources"]] == [1, 2, 3] and done["reader"]["recalled"] == 0
    assert set(done["reader"]["sources"][0]) == {"id", "title", "url"}  # passages are not leaked
    assert done["critic"]["needs_revision"] is True and done["critic"]["revision_count"] == 1
    assert all(d["seconds"] >= 0 for d in done.values())


def test_final_report_event_matches_the_chat_response_shape():
    report = _run()[-1]["data"]
    assert report.keys() == {"question", "report", "sub_questions", "sources", "revision_count", "elapsed_seconds"}
    assert "## Sources" in report["report"] and len(report["sources"]) == 3
    assert report["revision_count"] == 2


def test_writer_tokens_stream_between_the_writer_step_events(monkeypatch):
    monkeypatch.setattr("app.agent.nodes.get_llm", lambda *a, **k: TokenStreamingLLM())
    events = _run()

    current, tokens_by_round, in_writer_rounds = None, [], 0
    for e in events:
        if e["event"] == "step_start":
            current = e["data"]["node"]
            if current == "writer":
                in_writer_rounds += 1
                tokens_by_round.append("")
        elif e["event"] == "step_done":
            current = None
        elif e["event"] == "token":
            assert current == "writer", "a token arrived outside the writer step"
            tokens_by_round[-1] += e["data"]["text"]

    assert in_writer_rounds == 2
    assert all(text == "# Report\n\nX is a thing [1][2]." for text in tokens_by_round)
    assert sum(e["event"] == "token" for e in events) > 2  # really streamed in pieces, not one blob


def test_a_known_failure_becomes_an_error_event(monkeypatch):
    def always_fail(query, max_results=None):
        raise SearchError("down")

    monkeypatch.setattr("app.agent.nodes.search_web", always_fail)
    events = _run()
    assert events[-1]["event"] == "error"
    assert "All searches failed" in events[-1]["data"]["detail"]
    assert all(e["event"] != "report" for e in events)


def test_an_unexpected_failure_hides_its_details():
    events = list(stream_research(BrokenGraph(KeyError("secret internal detail")), "q"))
    assert events[-1] == {"event": "error", "data": {"detail": "Internal error while running the agent."}}
    assert "secret" not in json.dumps(events)


# ------------------------------------------------------------------- API
@pytest.fixture
def client():
    with TestClient(app) as c:
        yield c


def parse_sse(text: str) -> list[tuple[str, dict]]:
    out = []
    for block in text.strip().split("\n\n"):
        name_line, data_line = block.split("\n", 1)
        assert name_line.startswith("event: ") and data_line.startswith("data: ")
        out.append((name_line[len("event: "):], json.loads(data_line[len("data: "):])))
    return out


def test_stream_endpoint_sends_sse_and_ends_with_the_report(client):
    r = client.post("/chat/stream", json={"question": "What is X?"})
    assert r.status_code == 200
    assert r.headers["content-type"].startswith("text/event-stream")
    assert r.headers["cache-control"] == "no-cache"
    events = parse_sse(r.text)
    assert events[0][0] == "start" and events[-1][0] == "report"
    assert {name for name, _ in events} >= {"start", "step_start", "step_done", "report"}
    assert len(events[-1][1]["sources"]) == 3


def test_stream_endpoint_strips_the_question_like_chat_does(client):
    events = parse_sse(client.post("/chat/stream", json={"question": "   What is X?   "}).text)
    assert events[0][1]["question"] == "What is X?"


@pytest.mark.parametrize("payload", [{}, {"question": ""}, {"question": "  a  "}, {"question": "x" * 501}])
def test_stream_endpoint_rejects_invalid_requests_before_streaming(client, payload):
    assert client.post("/chat/stream", json=payload).status_code == 422


def test_stream_endpoint_reports_failures_as_an_error_event(client, monkeypatch):
    monkeypatch.setattr(main, "get_graph", lambda: BrokenGraph(RuntimeError("All searches failed or returned nothing")))
    r = client.post("/chat/stream", json={"question": "What is X?"})
    assert r.status_code == 200  # the stream had already started
    name, data = parse_sse(r.text)[-1]
    assert name == "error" and "All searches failed" in data["detail"]
