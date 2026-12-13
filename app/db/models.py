"""Database tables: users, threads and messages (Day 8), memories (Day 10).

    User 1 ──< Thread 1 ──< Message
      │           │
      └────< Memory (a finding kept for the long term; thread = where it was found)

A *thread* is one conversation. Each research question the user asks becomes a "user"
message, and the finished report becomes an "assistant" message. The assistant message
keeps the structured extras (sources, sub-questions, revision count, timing) in `meta`,
so the UI can show them again when an old chat is reopened.

Thread ids are random UUID strings: they are safe to expose in URLs, and Day 9 reuses
them as the LangGraph checkpointer's `thread_id`.

A *memory* (Day 10) belongs to a user and outlives any single thread: it is how a new chat
can build on what earlier chats found. Its `embedding` column is a pgvector `vector` on
PostgreSQL and a plain JSON list on SQLite. Memories are removed with their user or thread
by the database itself (ON DELETE CASCADE).
"""
import uuid
from datetime import datetime, timezone

from sqlalchemy import JSON, DateTime, ForeignKey, String, Text, UniqueConstraint
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship

from app.config import settings

try:  # only needed (and only installed) for PostgreSQL: pip install -e ".[postgres]"
    from pgvector.sqlalchemy import Vector
except ImportError:  # pragma: no cover - depends on the environment
    Vector = None


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


def _new_id() -> str:
    return str(uuid.uuid4())


def _embedding_type():
    """vector(N) on PostgreSQL, JSON everywhere else (SQLite)."""
    if Vector is None:
        return JSON()
    return JSON().with_variant(Vector(settings.embedding_dim), "postgresql")


class Base(DeclarativeBase):
    pass


class User(Base):
    __tablename__ = "users"

    id: Mapped[int] = mapped_column(primary_key=True)
    username: Mapped[str] = mapped_column(String(50), unique=True, index=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)

    threads: Mapped[list["Thread"]] = relationship(back_populates="user", cascade="all, delete-orphan")


class Thread(Base):
    __tablename__ = "threads"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_new_id)
    user_id: Mapped[int] = mapped_column(ForeignKey("users.id"), index=True)
    title: Mapped[str] = mapped_column(String(120))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)

    user: Mapped[User] = relationship(back_populates="threads")
    messages: Mapped[list["Message"]] = relationship(
        back_populates="thread", cascade="all, delete-orphan", order_by="Message.id"
    )


class Message(Base):
    __tablename__ = "messages"

    id: Mapped[int] = mapped_column(primary_key=True)
    thread_id: Mapped[str] = mapped_column(ForeignKey("threads.id"), index=True)
    role: Mapped[str] = mapped_column(String(20))  # "user" or "assistant"
    content: Mapped[str] = mapped_column(Text)
    # Assistant messages only: {"sub_questions", "sources", "revision_count", "elapsed_seconds"}
    meta: Mapped[dict | None] = mapped_column(JSON(none_as_null=True), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)

    thread: Mapped[Thread] = relationship(back_populates="messages")


class Memory(Base):
    """One finding kept for the long term: a source that a finished report cited.

    `content` holds the passages the reader extracted from the page (joined by blank lines),
    `question` the research question that led to it, and `embedding` the vector used to find it
    again. One row per (user, url): finding the same page again refreshes the row.
    """

    __tablename__ = "memories"
    __table_args__ = (UniqueConstraint("user_id", "url", name="uq_memories_user_url"),)

    id: Mapped[int] = mapped_column(primary_key=True)
    user_id: Mapped[int] = mapped_column(ForeignKey("users.id", ondelete="CASCADE"), index=True)
    # The thread where the finding was (last) made. Deleting that thread deletes the memory too.
    thread_id: Mapped[str | None] = mapped_column(ForeignKey("threads.id", ondelete="CASCADE"), index=True, nullable=True)
    url: Mapped[str] = mapped_column(String(1000))
    title: Mapped[str] = mapped_column(String(300))
    content: Mapped[str] = mapped_column(Text)
    question: Mapped[str] = mapped_column(String(500))
    embedding = mapped_column(_embedding_type(), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)
