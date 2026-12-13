"""Saving and searching memories (Day 10). Plain functions: they take the session first,
like app/db/crud.py, and commit their own changes.

Two search paths, one table:
  * PostgreSQL + pgvector: the database ranks rows with the cosine-distance operator (<=>).
  * SQLite (the default dev database): the vector is stored as JSON and the cosine similarity
    is computed in Python. Fine for the few hundred rows one person collects, and it means the
    tests and a fresh clone need no extra server.

Every query is filtered by user_id: one user can never recall another user's findings.
"""
import math
from datetime import datetime

from sqlalchemy import delete, func, select, text
from sqlalchemy.orm import Session

from app.db.models import Memory, _utcnow


def _is_postgres(db: Session) -> bool:
    return db.get_bind().dialect.name == "postgresql"


def _vector_literal(vector: list[float]) -> str:
    return "[" + ",".join(f"{x:.8g}" for x in vector) + "]"


def _cosine(a: list[float], b: list[float]) -> float:
    if not a or not b or len(a) != len(b):
        return 0.0
    dot = sum(x * y for x, y in zip(a, b))
    norm = math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b))
    return dot / norm if norm else 0.0


# ----------------------------------------------------------------- write
def upsert(db: Session, user_id: int, thread_id: str | None, items: list[dict]) -> int:
    """Save findings. `items`: dicts with url, title, content, question, embedding.

    A user has at most one memory per URL: saving a URL again refreshes that row (newer text,
    newer question, new timestamp) instead of storing a near-duplicate. Returns how many were saved.
    """
    for item in items:
        row = db.scalar(select(Memory).where(Memory.user_id == user_id, Memory.url == item["url"]))
        if row is None:
            row = Memory(user_id=user_id, url=item["url"])
            db.add(row)
        row.thread_id = thread_id
        row.title = item["title"]
        row.content = item["content"]
        row.question = item["question"]
        row.embedding = item["embedding"]
        row.created_at = _utcnow()
    db.commit()
    return len(items)


# ------------------------------------------------------------------ read
def search(
    db: Session,
    user_id: int,
    query_embedding: list[float],
    k: int,
    min_score: float = 0.0,
    since: datetime | None = None,
) -> list[tuple[Memory, float]]:
    """The user's k most similar memories as (memory, cosine similarity), best first.

    min_score drops weak matches; since drops memories older than that moment.
    """
    if _is_postgres(db):
        where, params = "user_id = :uid", {"q": _vector_literal(query_embedding), "uid": user_id, "k": k}
        if since is not None:
            where += " AND created_at >= :since"
            params["since"] = since
        rows = db.execute(
            text(
                "SELECT id, 1 - (embedding <=> CAST(:q AS vector)) AS score FROM memories "
                f"WHERE {where} ORDER BY embedding <=> CAST(:q AS vector) LIMIT :k"
            ),
            params,
        ).all()
        ranked = [(row.id, float(row.score)) for row in rows if row.score >= min_score]
        by_id = {m.id: m for m in db.scalars(select(Memory).where(Memory.id.in_([i for i, _ in ranked])))}
        return [(by_id[i], score) for i, score in ranked if i in by_id]

    stmt = select(Memory).where(Memory.user_id == user_id)
    if since is not None:
        stmt = stmt.where(Memory.created_at >= since)
    scored = [(m, _cosine(query_embedding, m.embedding or [])) for m in db.scalars(stmt)]
    scored = [pair for pair in scored if pair[1] >= min_score]
    scored.sort(key=lambda pair: pair[1], reverse=True)
    return scored[:k]


def list_memories(db: Session, user_id: int, limit: int = 50, offset: int = 0) -> list[Memory]:
    """The user's memories, newest first."""
    stmt = (
        select(Memory)
        .where(Memory.user_id == user_id)
        .order_by(Memory.created_at.desc(), Memory.id.desc())
        .limit(limit)
        .offset(offset)
    )
    return list(db.scalars(stmt))


def get_memory(db: Session, user_id: int, memory_id: int) -> Memory | None:
    """The user's own memory, or None (also None when it belongs to someone else)."""
    return db.scalar(select(Memory).where(Memory.id == memory_id, Memory.user_id == user_id))


def count_memories(db: Session, user_id: int) -> int:
    return db.scalar(select(func.count(Memory.id)).where(Memory.user_id == user_id)) or 0


# ---------------------------------------------------------------- delete
def delete_memory(db: Session, memory: Memory) -> None:
    db.delete(memory)
    db.commit()


def delete_all(db: Session, user_id: int) -> int:
    """Forget everything one user has stored. Returns how many rows were removed."""
    result = db.execute(delete(Memory).where(Memory.user_id == user_id))
    db.commit()
    return result.rowcount or 0
