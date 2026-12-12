"""Engine and sessions (Day 8).

DATABASE_URL decides the database: SQLite file by default, PostgreSQL later (Day 10 needs
it for pgvector) without code changes, just a different URL and driver.

`SessionLocal` is a session factory. Endpoints get a request-scoped session through the
`get_db` dependency (app/api/deps.py); the streaming endpoint opens its own short-lived
sessions, because its generator keeps running after the request handler has returned.
"""
from typing import Iterator

from sqlalchemy import create_engine, event
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session, sessionmaker

from app.config import settings

from .models import Base


def make_engine(url: str, **kwargs) -> Engine:
    """Build an engine. Extra keyword arguments go to create_engine (tests pass a StaticPool)."""
    if url.startswith("sqlite"):
        # FastAPI runs sync endpoints in a thread pool, so a connection can be used from
        # a different thread than the one that opened it.
        kwargs.setdefault("connect_args", {"check_same_thread": False})
    engine = create_engine(url, pool_pre_ping=True, **kwargs)

    if url.startswith("sqlite"):

        @event.listens_for(engine, "connect")
        def _enable_foreign_keys(dbapi_connection, _record):  # SQLite ignores foreign keys by default
            cursor = dbapi_connection.cursor()
            cursor.execute("PRAGMA foreign_keys=ON")
            cursor.close()

    return engine


engine = make_engine(settings.database_url)
# expire_on_commit=False: objects stay readable after commit, with no surprise reloads.
SessionLocal = sessionmaker(bind=engine, expire_on_commit=False)


def init_db() -> None:
    """Create the tables if they do not exist yet (called once at API startup)."""
    Base.metadata.create_all(engine)


def get_db() -> Iterator[Session]:
    """FastAPI dependency: one session per request, always closed."""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
