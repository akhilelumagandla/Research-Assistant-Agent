"""Small, plain database functions (Day 8). Routes call these and never write queries.

Every function takes the session as its first argument and commits its own changes,
so a half-finished write is never left open while the agent runs for a minute or two.
Threads are always looked up *through the user*, so one user can never read another's.
"""
import re

from sqlalchemy import func, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from .models import Message, Thread, User, _utcnow

DEFAULT_TITLE = "New chat"
_TITLE_CHARS = 60
# Keys of an answer that are stored in Message.meta (the report text itself is `content`).
ANSWER_META_KEYS = ("sub_questions", "sources", "revision_count", "elapsed_seconds")


def title_from(question: str) -> str:
    """A short thread title taken from the first question."""
    text = re.sub(r"\s+", " ", question).strip()
    if len(text) > _TITLE_CHARS:
        text = text[: _TITLE_CHARS - 3].rstrip() + "..."
    return text or DEFAULT_TITLE


# ------------------------------------------------------------------ users
def get_or_create_user(db: Session, username: str) -> User:
    user = db.scalar(select(User).where(User.username == username))
    if user:
        return user
    user = User(username=username)
    db.add(user)
    try:
        db.commit()
    except IntegrityError:  # two first requests raced: the other one created the user
        db.rollback()
        user = db.scalar(select(User).where(User.username == username))
        if user is None:
            raise
    return user


# ---------------------------------------------------------------- threads
def create_thread(db: Session, user: User, title: str | None = None) -> Thread:
    thread = Thread(user_id=user.id, title=title or DEFAULT_TITLE)
    db.add(thread)
    db.commit()
    return thread


def get_thread(db: Session, user: User, thread_id: str) -> Thread | None:
    """The user's own thread, or None (also None when the thread belongs to someone else)."""
    return db.scalar(select(Thread).where(Thread.id == thread_id, Thread.user_id == user.id))


def get_thread_by_id(db: Session, thread_id: str) -> Thread | None:
    """Look a thread up without the owner check (only for code that already verified ownership)."""
    return db.get(Thread, thread_id)


def list_threads(db: Session, user: User, limit: int = 50, offset: int = 0) -> list[tuple[Thread, int]]:
    """(thread, message_count) pairs, most recently active first."""
    stmt = (
        select(Thread, func.count(Message.id))
        .outerjoin(Message, Message.thread_id == Thread.id)
        .where(Thread.user_id == user.id)
        .group_by(Thread.id)
        .order_by(Thread.updated_at.desc(), Thread.created_at.desc())
        .limit(limit)
        .offset(offset)
    )
    return [(thread, count) for thread, count in db.execute(stmt).all()]


def rename_thread(db: Session, thread: Thread, title: str) -> Thread:
    thread.title = title
    db.commit()
    return thread


def delete_thread(db: Session, thread: Thread) -> None:
    db.delete(thread)  # its messages go with it (cascade)
    db.commit()


# --------------------------------------------------------------- messages
def add_message(db: Session, thread: Thread, role: str, content: str, meta: dict | None = None) -> Message:
    message = Message(thread=thread, role=role, content=content, meta=meta)
    db.add(message)
    thread.updated_at = _utcnow()
    db.commit()
    return message


def save_answer(db: Session, thread: Thread, answer: dict) -> Message:
    """Store a finished research report as the assistant's message."""
    meta = {key: answer[key] for key in ANSWER_META_KEYS if key in answer}
    return add_message(db, thread, "assistant", answer["report"], meta)


def count_messages(db: Session, thread: Thread) -> int:
    return db.scalar(select(func.count(Message.id)).where(Message.thread_id == thread.id)) or 0


__all__ = [
    "DEFAULT_TITLE",
    "add_message",
    "count_messages",
    "create_thread",
    "delete_thread",
    "get_or_create_user",
    "get_thread",
    "get_thread_by_id",
    "list_threads",
    "rename_thread",
    "save_answer",
    "title_from",
]
