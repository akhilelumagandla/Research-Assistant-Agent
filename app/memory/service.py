"""What the agent uses (Day 10): recall findings before a run, remember them after it.

    recall_for_question(user_id, question) -> past findings that look relevant
    remember_run(thread_id, question, report, sources) -> how many findings were saved

What is a "finding"? A source the finished report actually cited: its URL, title and the
passages the reader extracted from it. Recalled findings re-enter the next run as ordinary
numbered sources, so the writer cites them, the critic checks them and the report's Sources
list links them like any other: every claim still traces back to a URL.

Both functions are best effort. Memory is a bonus: if the embedding API is down or the
database complains, they log a warning and return nothing, and the research run carries on.
They open their own short-lived sessions (they run inside graph nodes and after streams, where
no request session exists).
"""
import logging
import re
from datetime import timedelta

from app.config import settings
from app.db.models import Thread, _utcnow
from app.db.session import SessionLocal

from . import embeddings, store

log = logging.getLogger(__name__)

_CITATION = re.compile(r"\[(\d+(?:\s*,\s*\d+)*)\]")
_SOURCES_TAIL = re.compile(r"\n#{1,6}\s*(?:sources|references)\b", re.IGNORECASE)
MAX_URL_CHARS = 1000
MAX_TITLE_CHARS = 300
MAX_QUESTION_CHARS = 500


def cited_source_ids(report: str) -> set[int]:
    """Source numbers cited in the report body (the generated Sources list does not count)."""
    body = _SOURCES_TAIL.split(report, maxsplit=1)[0]
    ids: set[int] = set()
    for match in _CITATION.finditer(body):
        ids.update(int(n) for n in re.findall(r"\d+", match.group(1)))
    return ids


# ---------------------------------------------------------------- recall
def recall_for_question(user_id: int, question: str) -> list[dict]:
    """The user's past findings most similar to the question (at most settings.memory_top_k).

    Each is {memory_id, url, title, passages, question, created_at, score}: plain data, so it can
    live in the graph state and its checkpoints.
    """
    if not settings.memory_enabled:
        return []
    try:
        vector = embeddings.embed_query(question)
        since = None
        if settings.memory_max_age_days > 0:
            since = _utcnow() - timedelta(days=settings.memory_max_age_days)
        with SessionLocal() as db:
            hits = store.search(db, user_id, vector, settings.memory_top_k, settings.memory_min_score, since)
            return [
                {
                    "memory_id": m.id,
                    "url": m.url,
                    "title": m.title,
                    "passages": [p for p in m.content.split("\n\n") if p.strip()],
                    "question": m.question,
                    "created_at": m.created_at.isoformat() if m.created_at else "",
                    "score": round(score, 3),
                }
                for m, score in hits
            ]
    except Exception:  # noqa: BLE001 - memory must never break a research run
        log.warning("memory recall failed, continuing without it", exc_info=True)
        return []


# -------------------------------------------------------------- remember
def remember_run(thread_id: str, question: str, report: str, sources: list[dict]) -> int:
    """Save the sources a finished report cited. Returns how many were saved (0 on any problem).

    Sources that were themselves recalled from memory are skipped, so recalling a finding does not
    make it look new again. The owner is the thread's owner.
    """
    if not settings.memory_enabled:
        return 0
    try:
        cited = cited_source_ids(report)
        items = []
        for s in sources:
            if s["id"] not in cited or s.get("from_memory"):
                continue
            content = "\n\n".join(p for p in s["passages"] if p.strip())[: settings.memory_max_chars]
            if not content or len(s["url"]) > MAX_URL_CHARS:
                continue
            items.append(
                {
                    "url": s["url"],
                    "title": s["title"][:MAX_TITLE_CHARS],
                    "content": content,
                    "question": question[:MAX_QUESTION_CHARS],
                }
            )
        if not items:
            return 0

        vectors = embeddings.embed_documents([f"{i['title']}\n{i['content']}" for i in items])
        for item, vector in zip(items, vectors):
            item["embedding"] = vector

        with SessionLocal() as db:
            thread = db.get(Thread, thread_id)
            if thread is None:  # deleted while the agent was running
                return 0
            return store.upsert(db, thread.user_id, thread.id, items)
    except Exception:  # noqa: BLE001
        log.warning("could not save findings to memory", exc_info=True)
        return 0
