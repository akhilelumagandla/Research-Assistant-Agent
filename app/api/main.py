"""The FastAPI application.

Run:  uvicorn app.api.main:app --reload
Docs: http://127.0.0.1:8000/docs   (interactive, try /chat right there)

/chat is a plain `def` on purpose: the agent is synchronous and takes a while, and
FastAPI runs sync endpoints in a thread pool, so one slow request never blocks the
others (or /health).

/chat/stream (Day 7) runs the same agent but sends Server-Sent Events while it works:
step start/finish, the writer's tokens, and finally the finished report. It is also a
plain sync generator, which Starlette iterates in a thread pool for the same reason.

Day 8: every question and every finished report is saved in the database, inside a
thread (see app/db/ and app/api/threads.py). The question is saved *before* the agent
runs, the report right after it finishes.
"""
import json
import logging
import time
from contextlib import asynccontextmanager
from functools import lru_cache

from fastapi import Depends, FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from sqlalchemy.orm import Session

from app.agent.graph import build_graph
from app.agent.state import initial_state
from app.agent.streaming import stream_research
from app.db import crud
from app.db.models import Thread, User
from app.db.session import SessionLocal, get_db, init_db
from app.tools.mcp_client import get_client

from .deps import get_current_user, get_thread_or_404
from .schemas import ChatRequest, ChatResponse, ErrorResponse, HealthResponse
from .threads import router as threads_router

log = logging.getLogger(__name__)

VERSION = "0.8.0"


@lru_cache
def get_graph():
    """Compile the LangGraph once and reuse it for every request."""
    return build_graph()


@asynccontextmanager
async def lifespan(app: FastAPI):
    init_db()  # create the tables on first start
    yield
    # Shutdown: stop the MCP server subprocess so it is not left running.
    get_client().close()


app = FastAPI(
    title="Research Assistant Agent",
    description="Ask a research question, get a cited Markdown report. Chats are saved in threads.",
    version=VERSION,
    lifespan=lifespan,
)
app.include_router(threads_router)


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    return HealthResponse(status="ok", version=VERSION)


# ------------------------------------------------------------ persistence
def _prepare_thread(db: Session, user: User, request: ChatRequest) -> Thread:
    """Find (or create) the thread for this question and save the question in it."""
    if request.thread_id:
        thread = get_thread_or_404(db, user, request.thread_id)
        if thread.title == crud.DEFAULT_TITLE:  # an empty thread made by POST /threads
            thread.title = crud.title_from(request.question)
    else:
        thread = crud.create_thread(db, user, crud.title_from(request.question))
    crud.add_message(db, thread, "user", request.question)
    return thread


def _save_answer(thread_id: str, answer: dict) -> int | None:
    """Save a finished report. Returns the message id, or None if it could not be saved.

    Uses its own short session: the agent may have run for minutes, and for /chat/stream
    this runs inside the response generator, after the request-scoped session is gone.
    A failure here is logged but never throws away a report the user already waited for.
    """
    try:
        with SessionLocal() as session:
            thread = crud.get_thread_by_id(session, thread_id)
            if thread is None:  # the thread was deleted while the agent was running
                return None
            return crud.save_answer(session, thread, answer).id
    except Exception:  # noqa: BLE001
        log.exception("could not save the answer to thread %s", thread_id)
        return None


# ------------------------------------------------------------------- chat
@app.post(
    "/chat",
    response_model=ChatResponse,
    responses={404: {"model": ErrorResponse}, 502: {"model": ErrorResponse}, 500: {"model": ErrorResponse}},
)
def chat(
    request: ChatRequest,
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> ChatResponse:
    """Run the full research loop (plan, search, read, write, critique) and return the report.

    The question and the report are saved in a thread: pass `thread_id` to continue one,
    or leave it out to start a new thread (its id is in the response).
    """
    thread_id = _prepare_thread(db, user, request).id  # 404 for an unknown thread, before any agent work
    started = time.perf_counter()
    try:
        state = get_graph().invoke(initial_state(request.question))
    except RuntimeError as exc:
        # Expected failures raised by the nodes: all searches failed, no readable
        # sources, missing API key... The message says what went wrong.
        log.warning("agent failed: %s", exc)
        raise HTTPException(status_code=502, detail=f"The research agent could not finish: {exc}") from exc
    except Exception as exc:  # noqa: BLE001 - a real bug: log it fully, hide the details from the client
        log.exception("unexpected error in /chat")
        raise HTTPException(status_code=500, detail="Internal error while running the agent.") from exc

    answer = {
        "question": request.question,
        "report": state["draft"],
        "sub_questions": state["sub_questions"],
        "sources": [{"id": s["id"], "title": s["title"], "url": s["url"]} for s in state["sources"]],
        "revision_count": state["revision_count"],
        "elapsed_seconds": round(time.perf_counter() - started, 2),
    }
    message_id = _save_answer(thread_id, answer)
    return ChatResponse(thread_id=thread_id, message_id=message_id, **answer)


def _sse(event: dict) -> str:
    """Format one event as Server-Sent Events text: 'event: name', 'data: json', blank line."""
    return f"event: {event['event']}\ndata: {json.dumps(event['data'], ensure_ascii=False)}\n\n"


_SSE_DOC = {
    200: {
        "description": (
            "A stream of Server-Sent Events: start, step_start, token, step_done, then "
            "report (success) or error (failure). `start` and `report` also carry the "
            "thread_id. Swagger UI cannot display a live stream: use scripts/stream_cli.py or curl -N."
        ),
        "content": {"text/event-stream": {"schema": {"type": "string"}}},
    },
    404: {"model": ErrorResponse},
}


@app.post("/chat/stream", responses=_SSE_DOC)
def chat_stream(
    request: ChatRequest,
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> StreamingResponse:
    """Same as /chat, but streams progress as Server-Sent Events while the agent works.

    Request validation (422) and an unknown thread (404) still return normal errors before
    any streaming starts. Once the stream has begun the status is already 200, so a failure
    arrives as an `error` event. The question is saved up front; the report is saved when
    it is finished (if the client disconnects earlier, the report is not saved).
    """
    graph = get_graph()
    thread_id = _prepare_thread(db, user, request).id

    def events():
        for event in stream_research(graph, request.question):
            if event["event"] == "start":
                event = {"event": "start", "data": {**event["data"], "thread_id": thread_id}}
            elif event["event"] == "report":
                message_id = _save_answer(thread_id, event["data"])
                event = {
                    "event": "report",
                    "data": {**event["data"], "thread_id": thread_id, "message_id": message_id},
                }
            yield _sse(event)

    return StreamingResponse(
        events(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",  # tell nginx-style proxies not to buffer the stream
        },
    )
