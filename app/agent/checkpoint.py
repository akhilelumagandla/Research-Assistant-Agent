"""Where the agent's progress is saved (Day 9).

A LangGraph *checkpointer* stores the graph state after every step, keyed by a `thread_id`
(we use the same id as the chat thread in the database). That gives us:

  * resume after a crash or restart: a run that died in the middle continues from the last
    finished step instead of starting over;
  * human-in-the-loop: a run can pause at `interrupt()` and continue days later.

Backends (CHECKPOINT_BACKEND in .env):
  sqlite    a local file (checkpoints.db), the default. A separate file from research.db on purpose:
            the checkpointer creates and owns its own tables.
  memory    lost on restart. Used by the tests.
  postgres  for deployment / Day 10 (pip install -e ".[postgres]").
"""
import logging
import sqlite3
from functools import lru_cache

from langgraph.checkpoint.memory import MemorySaver

from app.config import settings

log = logging.getLogger(__name__)

_resources: list = []  # connections / pools to close at shutdown


@lru_cache
def get_checkpointer():
    """One shared checkpointer for the whole process (created on first use)."""
    backend = settings.checkpoint_backend.lower()
    if backend == "memory":
        return MemorySaver()

    if backend == "sqlite":
        from langgraph.checkpoint.sqlite import SqliteSaver

        # The API runs the graph in worker threads, so the connection must be shareable.
        # SqliteSaver guards it with its own lock.
        conn = sqlite3.connect(settings.checkpoint_path, check_same_thread=False)
        conn.execute("PRAGMA journal_mode=WAL")
        _resources.append(conn)
        saver = SqliteSaver(conn)
        saver.setup()
        return saver

    if backend == "postgres":
        if not settings.checkpoint_postgres_url:
            raise RuntimeError("CHECKPOINT_POSTGRES_URL is not set. Add it to your .env file.")
        from langgraph.checkpoint.postgres import PostgresSaver
        from psycopg_pool import ConnectionPool

        pool = ConnectionPool(
            settings.checkpoint_postgres_url,
            max_size=10,
            kwargs={"autocommit": True, "prepare_threshold": 0},
        )
        _resources.append(pool)
        saver = PostgresSaver(pool)
        saver.setup()
        return saver

    raise RuntimeError(f"Unknown CHECKPOINT_BACKEND {settings.checkpoint_backend!r} (use sqlite, memory or postgres)")


def delete_checkpoints(thread_id: str) -> None:
    """Forget everything saved for a thread (best effort: a failure is logged, not raised)."""
    try:
        get_checkpointer().delete_thread(thread_id)
    except Exception:  # noqa: BLE001
        log.warning("could not delete the checkpoints of thread %s", thread_id, exc_info=True)


def close_checkpointer() -> None:
    """Close connections at API shutdown."""
    while _resources:
        resource = _resources.pop()
        try:
            resource.close()
        except Exception:  # noqa: BLE001
            log.warning("error while closing %r", resource, exc_info=True)
    get_checkpointer.cache_clear()
