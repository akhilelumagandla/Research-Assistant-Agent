"""Day 11 tests: the HTTP client behind the Streamlit app (frontend/api_client.py).

No server and no network: httpx.MockTransport plays the API.
"""
import json

import httpx
import pytest

from frontend.api_client import ApiClient, ApiError, describe_step, parse_sse


def make_client(handler, user=None):
    return ApiClient("http://api.test", user, transport=httpx.MockTransport(handler))


def sse(*events):
    return "".join(f"event: {name}\ndata: {json.dumps(data)}\n\n" for name, data in events).encode()


# ------------------------------------------------------------------ parsing
def test_parse_sse_yields_events_and_joins_multiline_data():
    lines = ["event: start", 'data: {"a": 1}', "", "event: token", 'data: {"text":', 'data: "hi"}', "", "event: half", "data: {}"]
    assert list(parse_sse(lines)) == [("start", {"a": 1}), ("token", {"text": "hi"})]  # the unfinished event is dropped


def test_parse_sse_ignores_stray_blank_lines():
    assert list(parse_sse(["", "event: x", "data: {}", "", ""])) == [("x", {})]


# ------------------------------------------------------------- plain requests
def test_requests_carry_the_user_header_and_query_params():
    seen = {}

    def handler(request):
        seen["user"] = request.headers.get("x-user")
        seen["url"] = str(request.url)
        return httpx.Response(200, json=[])

    assert make_client(handler, user="akhil").list_threads(limit=5, offset=10) == []
    assert seen["user"] == "akhil" and "limit=5" in seen["url"] and "offset=10" in seen["url"]


def test_no_user_means_no_header():
    seen = {}

    def handler(request):
        seen["user"] = request.headers.get("x-user")
        return httpx.Response(200, json={"status": "ok"})

    make_client(handler).health()
    assert seen["user"] is None


def test_a_204_answer_returns_none():
    assert make_client(lambda r: httpx.Response(204)).delete_thread("t1") is None


def test_rename_sends_the_title():
    seen = {}

    def handler(request):
        seen["method"], seen["body"] = request.method, json.loads(request.content)
        return httpx.Response(200, json={"id": "t1", "title": "New"})

    make_client(handler).rename_thread("t1", "New")
    assert seen == {"method": "PATCH", "body": {"title": "New"}}


def test_clear_memories_returns_the_count():
    assert make_client(lambda r: httpx.Response(200, json={"deleted": 4})).clear_memories() == 4


# -------------------------------------------------------------------- errors
def test_error_responses_become_api_errors_with_the_detail():
    client = make_client(lambda r: httpx.Response(404, json={"detail": "Thread not found"}))
    with pytest.raises(ApiError) as info:
        client.get_thread("nope")
    assert info.value.status == 404 and info.value.detail == "Thread not found"


def test_validation_errors_are_flattened_into_one_message():
    body = {"detail": [{"loc": ["body", "question"], "msg": "String should have at least 3 characters"}]}
    client = make_client(lambda r: httpx.Response(422, json=body))
    with pytest.raises(ApiError, match="question: String should have at least 3"):
        client.list_threads()


def test_a_non_json_error_falls_back_to_the_status():
    client = make_client(lambda r: httpx.Response(500, text="boom"))
    with pytest.raises(ApiError, match="HTTP 500"):
        client.health()


def test_an_unreachable_api_is_status_0():
    def handler(request):
        raise httpx.ConnectError("refused", request=request)

    with pytest.raises(ApiError) as info:
        make_client(handler).health()
    assert info.value.status == 0 and "Could not reach the API" in info.value.detail


# ----------------------------------------------------------------- streaming
def test_chat_stream_posts_the_question_and_yields_events():
    seen = {}

    def handler(request):
        seen["path"], seen["body"] = request.url.path, json.loads(request.content)
        return httpx.Response(200, content=sse(("start", {"thread_id": "t1"}), ("report", {"report": "# R"})))

    events = list(make_client(handler).chat_stream("What is X?", require_approval=True))
    assert [name for name, _ in events] == ["start", "report"]
    assert seen == {"path": "/chat/stream", "body": {"question": "What is X?", "require_approval": True}}


def test_chat_stream_sends_the_thread_id_when_given():
    seen = {}

    def handler(request):
        seen["body"] = json.loads(request.content)
        return httpx.Response(200, content=sse(("report", {})))

    list(make_client(handler).chat_stream("And Y?", thread_id="t1"))
    assert seen["body"]["thread_id"] == "t1"


def test_a_refused_stream_raises_when_iterated():
    client = make_client(lambda r: httpx.Response(409, json={"detail": "unfinished run"}))
    with pytest.raises(ApiError) as info:
        list(client.chat_stream("Again?", thread_id="t1"))
    assert info.value.status == 409 and info.value.detail == "unfinished run"


def test_resume_stream_sends_the_decision_or_nothing():
    bodies = []

    def handler(request):
        bodies.append((request.url.path, request.content))
        return httpx.Response(200, content=sse(("report", {})))

    client = make_client(handler)
    list(client.resume_stream("t1", {"approved": False, "feedback": "shorter"}))
    list(client.resume_stream("t1"))
    assert bodies[0][0] == "/threads/t1/resume/stream" and json.loads(bodies[0][1]) == {"approved": False, "feedback": "shorter"}
    assert bodies[1][1] == b""  # an interrupted run is continued without a body


def test_a_connection_lost_mid_stream_is_an_api_error():
    class Broken(httpx.SyncByteStream):
        def __iter__(self):
            yield b"event: start\ndata: {}\n\n"
            raise httpx.ReadError("connection lost")

    client = make_client(lambda r: httpx.Response(200, stream=Broken()))
    seen = []
    with pytest.raises(ApiError) as info:
        for event, _ in client.chat_stream("q?? "):
            seen.append(event)
    assert seen == ["start"] and info.value.status == 0


# ---------------------------------------------------------------- describe_step
@pytest.mark.parametrize(
    "data, text",
    [
        ({"node": "recall", "recalled": 1}, "1 earlier finding recalled"),
        ({"node": "recall", "recalled": 0}, "0 earlier findings recalled"),
        ({"node": "planner", "sub_questions": ["a", "b", "c"]}, "3 sub-questions"),
        ({"node": "searcher", "hits": 12, "failed_searches": 0}, "12 hits"),
        ({"node": "searcher", "hits": 9, "failed_searches": 1}, "9 hits, 1 failed searches"),
        ({"node": "reader", "sources": [{}, {}], "recalled": 1}, "2 sources (1 from memory)"),
        ({"node": "writer", "draft_chars": 900}, "900 characters"),
        ({"node": "critic", "needs_revision": True}, "needs revision"),
        ({"node": "critic", "needs_revision": False}, "looks good"),
        ({"node": "approval", "approval": "approved"}, "approved"),
    ],
)
def test_describe_step(data, text):
    assert describe_step(data) == text
