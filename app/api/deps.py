"""Dependencies shared by the API routes (Day 8).

Who is calling? There is no login yet (real auth is a non-goal for this project). A client
may send an `X-User` header with a username; the user is created on first use. Without the
header everything belongs to the "default" user. This only separates people's chat
histories, it is not security: anyone can claim any username.
"""
import re

from fastapi import Depends, Header, HTTPException
from sqlalchemy.orm import Session

from app.db import crud
from app.db.models import Thread, User
from app.db.session import get_db

DEFAULT_USER = "default"
_USERNAME = re.compile(r"^[A-Za-z0-9_.-]{1,50}$")


def get_current_user(x_user: str | None = Header(default=None), db: Session = Depends(get_db)) -> User:
    username = (x_user or DEFAULT_USER).strip()
    if not _USERNAME.match(username):
        raise HTTPException(status_code=400, detail="X-User must be 1-50 characters: letters, digits, _ . -")
    return crud.get_or_create_user(db, username)


def get_thread_or_404(db: Session, user: User, thread_id: str) -> Thread:
    """The user's thread, or a 404. A thread owned by someone else also gives 404 (not 403),
    so thread ids cannot be probed."""
    thread = crud.get_thread(db, user, thread_id)
    if thread is None:
        raise HTTPException(status_code=404, detail="Thread not found")
    return thread
