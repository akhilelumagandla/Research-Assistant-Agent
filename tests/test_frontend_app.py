"""Day 11 tests: the Streamlit app itself, run headless with Streamlit's AppTest and a fake API client.

Skipped automatically when streamlit is not installed (pip install -e ".[frontend]").
"""
from pathlib import Path

import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402

from frontend.api_client import ApiError  # noqa: E402

# The first Streamlit run in a process is slow (it loads many modules), so be generous.
TIMEOUT = 120

APP = str(Path(__file__).resolve().parents[1] / "frontend" / "app.py")

THREAD = {"id": "t1", "title": "What is X?", "created_at": "2026-01-01T00:00:00Z", "updated_at": "2026-01-01T00:00:00Z", "message_count": 2}
HISTORY = {
    **THREAD,
    "messages": [
        {"id": 1, "role": "user", "content": "What is X?", "created_at": "", "sub_questions": [], "sources": [], "revision_count": None, "elapsed_seconds": None},
        {
            "id": 2, "role": "assistant", "content": "# Report on X\n\nX is a thing [1].", "created_at": "",
            "sub_questions": ["What is X?", "How does X work?"], "sources": [{"id": 1, "title": "T", "url": "https://e.com"}],
            "revision_count": 2, "elapsed_seconds": 42.0,
        },
    ],
}


class FakeApi:
    run = {"thread_id": "t1", "status": "idle", "next": []}
    down = False

    def __init__(self, *args, **kwargs):
        pass

    def health(self):
        if self.down:
            raise ApiError(0, "Could not reach the API at http://x")
        return {"status": "ok", "version": "test"}

    def list_threads(self, limit=50, offset=0):
        return [THREAD]

    def get_thread(self, thread_id):
        return HISTORY

    def run_status(self, thread_id):
        return type(self).run

    def list_memories(self, limit=50, offset=0):
        return []


@pytest.fixture(autouse=True)
def fake_api(monkeypatch):
    monkeypatch.setattr(FakeApi, "run", {"thread_id": "t1", "status": "idle", "next": []})
    monkeypatch.setattr(FakeApi, "down", False)
    monkeypatch.setattr("frontend.api_client.ApiClient", FakeApi)


def _texts(elements):
    return [e.value for e in elements]


def test_new_chat_page_offers_example_questions():
    at = AppTest.from_file(APP, default_timeout=TIMEOUT).run()
    assert not at.exception
    assert at.header[0].value == "New research chat"
    assert any("bagging and boosting" in b.label for b in at.button)


def test_selecting_a_thread_shows_its_history():
    at = AppTest.from_file(APP, default_timeout=TIMEOUT)
    at.session_state["thread_id"] = "t1"
    at.run()
    assert not at.exception
    assert at.header[0].value == "What is X?"
    assert any("Report on X" in t for t in _texts(at.markdown))
    assert any("2 critic rounds" in c.value for c in at.caption)


def test_a_paused_run_shows_the_draft_and_blocks_new_questions(monkeypatch):
    monkeypatch.setattr(FakeApi, "run", {"thread_id": "t1", "status": "awaiting_approval", "next": ["approval"], "draft": "# Draft of X"})
    at = AppTest.from_file(APP, default_timeout=TIMEOUT)
    at.session_state["thread_id"] = "t1"
    at.run()
    assert not at.exception
    assert any("Draft of X" in t for t in _texts(at.markdown))
    assert any("draft" in w.value.lower() for w in at.warning)


def test_an_interrupted_run_offers_to_continue(monkeypatch):
    monkeypatch.setattr(FakeApi, "run", {"thread_id": "t1", "status": "interrupted", "next": ["reader"]})
    at = AppTest.from_file(APP, default_timeout=TIMEOUT)
    at.session_state["thread_id"] = "t1"
    at.run()
    assert not at.exception
    assert any("reader" in i.value for i in at.info)
    assert any("Continue" in b.label for b in at.button)


def test_an_unreachable_api_shows_a_helpful_error(monkeypatch):
    monkeypatch.setattr(FakeApi, "down", True)
    at = AppTest.from_file(APP, default_timeout=TIMEOUT).run()
    assert not at.exception
    assert any("uvicorn" in e.value for e in at.error)
