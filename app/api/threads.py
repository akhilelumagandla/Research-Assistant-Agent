"""The /threads endpoints (Day 8): list, create, read, rename and delete chat threads.

Asking questions (and so adding messages) happens through /chat and /chat/stream with a
`thread_id`; these routes only manage and read the saved history.

Day 9: deleting a thread also deletes its saved agent state (checkpoints). The routes for a
thread's unfinished run (GET/DELETE /threads/{id}/run, POST /threads/{id}/resume) live in main.py.
"""
from fastapi import APIRouter, Depends, Query
from sqlalchemy.orm import Session

from app.agent.checkpoint import delete_checkpoints
from app.db import crud
from app.db.models import Message, Thread, User
from app.db.session import get_db

from .deps import get_current_user, get_thread_or_404
from .schemas import ErrorResponse, MessageOut, ThreadCreate, ThreadDetail, ThreadOut, ThreadUpdate

router = APIRouter(prefix="/threads", tags=["threads"])

_NOT_FOUND = {404: {"model": ErrorResponse}}


def _thread_out(thread: Thread, message_count: int) -> ThreadOut:
    return ThreadOut(
        id=thread.id,
        title=thread.title,
        created_at=thread.created_at,
        updated_at=thread.updated_at,
        message_count=message_count,
    )


def _message_out(message: Message) -> MessageOut:
    meta = message.meta or {}
    return MessageOut(
        id=message.id,
        role=message.role,
        content=message.content,
        created_at=message.created_at,
        sub_questions=meta.get("sub_questions", []),
        sources=meta.get("sources", []),
        revision_count=meta.get("revision_count"),
        elapsed_seconds=meta.get("elapsed_seconds"),
    )


@router.get("", response_model=list[ThreadOut])
def list_threads(
    limit: int = Query(50, ge=1, le=100),
    offset: int = Query(0, ge=0),
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> list[ThreadOut]:
    """Your threads, most recently active first."""
    return [_thread_out(thread, count) for thread, count in crud.list_threads(db, user, limit, offset)]


@router.post("", response_model=ThreadOut, status_code=201)
def create_thread(
    body: ThreadCreate | None = None,
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> ThreadOut:
    """Create an empty thread. Optional: /chat creates one automatically when no thread_id is sent."""
    thread = crud.create_thread(db, user, body.title if body else None)
    return _thread_out(thread, 0)


@router.get("/{thread_id}", response_model=ThreadDetail, responses=_NOT_FOUND)
def read_thread(
    thread_id: str,
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> ThreadDetail:
    """One thread with its whole message history, oldest first."""
    thread = get_thread_or_404(db, user, thread_id)
    messages = [_message_out(m) for m in thread.messages]
    return ThreadDetail(**_thread_out(thread, len(messages)).model_dump(), messages=messages)


@router.patch("/{thread_id}", response_model=ThreadOut, responses=_NOT_FOUND)
def rename_thread(
    thread_id: str,
    body: ThreadUpdate,
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> ThreadOut:
    thread = get_thread_or_404(db, user, thread_id)
    crud.rename_thread(db, thread, body.title)
    return _thread_out(thread, crud.count_messages(db, thread))


@router.delete("/{thread_id}", status_code=204, responses=_NOT_FOUND)
def delete_thread(
    thread_id: str,
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> None:
    """Delete a thread, all its messages and its saved agent state."""
    thread = get_thread_or_404(db, user, thread_id)
    crud.delete_thread(db, thread)
    delete_checkpoints(thread_id)
