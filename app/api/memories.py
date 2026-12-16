"""The /memories endpoints (Day 10): look at, search and delete what the agent remembers.

The agent fills and uses its memory by itself (see app/memory/service.py): when a report is
saved, the sources it cited become memories; when a new question comes in, the most similar
memories are added to its sources. These routes let a person inspect that memory and forget
things. Every route only sees the caller's own memories (see get_current_user).

Day 13: /memories/search calls the embedding API, so it shares the rate limit of the expensive routes.
"""
import logging

from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy.orm import Session

from app.config import settings
from app.db.models import Memory, User
from app.db.session import get_db
from app.memory import embeddings, store

from .deps import get_current_user
from .ratelimit import rate_limit
from .schemas import ErrorResponse, MemoriesCleared, MemoryOut

log = logging.getLogger(__name__)

router = APIRouter(prefix="/memories", tags=["memory"])

_SNIPPET_CHARS = 300


def _memory_out(memory: Memory, score: float | None = None) -> MemoryOut:
    content = memory.content
    snippet = content if len(content) <= _SNIPPET_CHARS else content[: _SNIPPET_CHARS - 3].rstrip() + "..."
    return MemoryOut(
        id=memory.id,
        url=memory.url,
        title=memory.title,
        snippet=snippet,
        question=memory.question,
        thread_id=memory.thread_id,
        created_at=memory.created_at,
        score=None if score is None else round(score, 3),
    )


@router.get("", response_model=list[MemoryOut])
def list_memories(
    limit: int = Query(50, ge=1, le=100),
    offset: int = Query(0, ge=0),
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> list[MemoryOut]:
    """Your remembered findings, newest first."""
    return [_memory_out(m) for m in store.list_memories(db, user.id, limit, offset)]


@router.get(
    "/search",
    response_model=list[MemoryOut],
    dependencies=[Depends(rate_limit)],
    responses={409: {"model": ErrorResponse}, 429: {"model": ErrorResponse}, 502: {"model": ErrorResponse}},
)
def search_memories(
    q: str = Query(min_length=3, max_length=500, description="What to look for (meaning, not exact words)."),
    limit: int = Query(5, ge=1, le=20),
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> list[MemoryOut]:
    """Find the findings most similar to a text, best first, each with its similarity `score`."""
    if not settings.memory_enabled:
        raise HTTPException(status_code=409, detail="Long-term memory is switched off (MEMORY_ENABLED=false).")
    try:
        vector = embeddings.embed_query(q)
    except Exception as exc:  # noqa: BLE001
        log.warning("could not embed the search query", exc_info=True)
        raise HTTPException(status_code=502, detail="Could not compute the embedding for the query.") from exc
    return [_memory_out(m, score) for m, score in store.search(db, user.id, vector, limit)]


@router.delete("/{memory_id}", status_code=204, responses={404: {"model": ErrorResponse}})
def delete_memory(
    memory_id: int,
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> None:
    """Forget one finding. Someone else's memory answers 404, exactly like a missing one."""
    memory = store.get_memory(db, user.id, memory_id)
    if memory is None:
        raise HTTPException(status_code=404, detail="Memory not found")
    store.delete_memory(db, memory)


@router.delete("", response_model=MemoriesCleared)
def clear_memories(
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> MemoriesCleared:
    """Forget everything the agent has stored for you."""
    return MemoriesCleared(deleted=store.delete_all(db, user.id))
