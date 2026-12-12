"""Day 8 tests for the database layer (app/db): models and the functions in crud.py.

Each test runs on its own in-memory database (see isolated_database in conftest.py).
"""
import pytest
from sqlalchemy import func, select

from app.db import crud
from app.db.models import Message
from app.db.session import SessionLocal


@pytest.fixture
def db():
    with SessionLocal() as session:
        yield session


def test_get_or_create_user_is_idempotent(db):
    first = crud.get_or_create_user(db, "akhil")
    second = crud.get_or_create_user(db, "akhil")
    assert first.id == second.id
    assert crud.get_or_create_user(db, "other").id != first.id


def test_title_from_collapses_whitespace_and_truncates():
    assert crud.title_from("  What   is\nbagging? ") == "What is bagging?"
    long_title = crud.title_from("word " * 40)
    assert len(long_title) == 60 and long_title.endswith("...")
    assert crud.title_from("   ") == crud.DEFAULT_TITLE


def test_messages_come_back_in_order_and_touch_the_thread(db):
    user = crud.get_or_create_user(db, "akhil")
    thread = crud.create_thread(db, user, "T")
    created = thread.updated_at
    crud.add_message(db, thread, "user", "question")
    crud.save_answer(db, thread, {"report": "# R", "sources": [{"id": 1, "title": "t", "url": "u"}], "revision_count": 1})

    fresh = crud.get_thread(db, user, thread.id)
    assert [(m.role, m.content) for m in fresh.messages] == [("user", "question"), ("assistant", "# R")]
    assert fresh.messages[1].meta == {"sources": [{"id": 1, "title": "t", "url": "u"}], "revision_count": 1}
    assert fresh.updated_at >= created


def test_save_answer_keeps_only_the_known_meta_keys(db):
    user = crud.get_or_create_user(db, "akhil")
    thread = crud.create_thread(db, user)
    message = crud.save_answer(db, thread, {"report": "# R", "question": "q", "elapsed_seconds": 1.5, "junk": 1})
    assert message.meta == {"elapsed_seconds": 1.5}


def test_threads_belong_to_their_user(db):
    alice = crud.get_or_create_user(db, "alice")
    bob = crud.get_or_create_user(db, "bob")
    thread = crud.create_thread(db, alice, "private")
    assert crud.get_thread(db, alice, thread.id) is not None
    assert crud.get_thread(db, bob, thread.id) is None
    assert crud.list_threads(db, bob) == []


def test_list_threads_counts_messages_and_pages(db):
    user = crud.get_or_create_user(db, "akhil")
    busy = crud.create_thread(db, user, "busy")
    crud.create_thread(db, user, "empty")
    crud.add_message(db, busy, "user", "q")
    crud.add_message(db, busy, "assistant", "a")

    counts = {t.title: n for t, n in crud.list_threads(db, user)}
    assert counts == {"busy": 2, "empty": 0}
    assert len(crud.list_threads(db, user, limit=1)) == 1
    assert crud.list_threads(db, user, limit=1, offset=5) == []


def test_rename_and_delete_thread_removes_its_messages(db):
    user = crud.get_or_create_user(db, "akhil")
    thread = crud.create_thread(db, user, "old")
    crud.add_message(db, thread, "user", "q")
    crud.rename_thread(db, thread, "new")
    assert crud.get_thread(db, user, thread.id).title == "new"

    crud.delete_thread(db, thread)
    assert crud.get_thread(db, user, thread.id) is None
    assert db.scalar(select(func.count(Message.id))) == 0
