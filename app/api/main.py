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

Day 9: the agent runs with a LangGraph checkpointer, using the chat thread's id as the
checkpoint `thread_id`. That makes runs resumable:
  * `require_approval: true` pauses the run before the report is final. The draft comes back
    with status "awaiting_approval"; POST /threads/{id}/resume approves it or sends feedback.
  * a run that stopped half-way (a failure, a server restart) is "interrupted"; the same
    POST /threads/{id}/resume continues it from the last finished step.
  * GET /threads/{id}/run tells which of the two (or neither) applies, and
    DELETE /threads/{id}/run throws an unfinished run away.
A report is saved in the chat history only when the run completes, never as a draft.

Day 10: long-term memory. Every run gets the caller's user id, so its `recall` step can pull
in findings from the user's earlier threads. When a report is saved, the sources it cited are
saved as memories too (`_remember`, right after `_save_answer`). So a draft that is still
waiting for approval is never remembered. The /memories routes (app/api/memories.py) let a
person list, search and delete what is remembered.

Day 13: operations. The routes that start expensive work are rate limited (app/api/ratelimit.py,
429 + Retry-After), `/ready` reports whether the API can serve requests (database reachable, keys
configured), a database outage answers 503 instead of a vague 500, and start-up warns about missing
keys and opens the checkpointer right away so a wrong CHECKPOINT_* setting fails at start, not on
the first question.
"""
import json
import logging
import time
from contextlib import asynccontextmanager
from functools import lru_cache

from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse, StreamingResponse
from langgraph.types import Command
from sqlalchemy import text
from sqlalchemy.exc import OperationalError
from sqlalchemy.exc import TimeoutError as PoolTimeoutError
from sqlalchemy.orm import Session

from app.agent.checkpoint import close_checkpointer, delete_checkpoints, get_checkpointer
from app.agent.graph import build_graph
from app.agent.state import initial_state
from app.agent.streaming import stream_research, stream_resume
from app.config import settings
from app.db import crud
from app.db.models import Thread, User
from app.db.session import SessionLocal, get_db, init_db
from app.memory import service as memory_service
from app.tools.mcp_client import get_client

from .deps import get_current_user, get_thread_or_404
from .memories import router as memories_router
from .ratelimit import rate_limit
from .schemas import (
    ApprovalDecision,
    ChatRequest,
    ChatResponse,
    ErrorResponse,
    HealthResponse,
    ReadyResponse,
    RunStatus,
)
from .threads import router as threads_router

logging.basicConfig(level=settings.log_level.upper(), format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger(__name__)

VERSION = "0.13.0"


@lru_cache
def get_graph():
    """Compile the LangGraph once (with the checkpointer) and reuse it for every request."""
    return build_graph(checkpointer=get_checkpointer())


@asynccontextmanager
async def lifespan(app: FastAPI):
    for name, value in (("GEMINI_API_KEY", settings.gemini_api_key), ("TAVILY_API_KEY", settings.tavily_api_key)):
        if not value:
            log.warning("%s is not set: research runs will fail until it is configured.", name)
    init_db()  # create the tables on first start (and enable pgvector on PostgreSQL)
    get_graph()  # compile the graph and open the checkpointer now: a wrong CHECKPOINT_* setting stops the start-up
    yield
    # Shutdown: stop the MCP server subprocess and close the checkpoint database.
    get_client().close()
    close_checkpointer()


app = FastAPI(
    title="Research Assistant Agent",
    description=(
        "Ask a research question, get a cited Markdown report. Chats are saved in threads, "
        "runs can pause for human approval and resume after a restart, and findings are "
        "remembered across threads."
    ),
    version=VERSION,
    lifespan=lifespan,
)
app.include_router(threads_router)
app.include_router(memories_router)


async def _database_unavailable(request: Request, exc: Exception) -> JSONResponse:
    """The database cannot be reached: a clear, retryable 503 instead of a vague 500 (details only in the log)."""
    log.error("database unavailable on %s %s: %s", request.method, request.url.path, exc)
    return JSONResponse(
        status_code=503,
        content={"detail": "The database is unavailable. Try again in a moment."},
        headers={"Retry-After": "5"},
    )


app.add_exception_handler(OperationalError, _database_unavailable)
app.add_exception_handler(PoolTimeoutError, _database_unavailable)


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    """Liveness: the process is up. (Docker uses this one.)"""
    return HealthResponse(status="ok", version=VERSION)


def _check_database() -> bool:
    try:
        with SessionLocal() as session:
            session.execute(text("SELECT 1"))
        return True
    except Exception:  # noqa: BLE001
        log.warning("readiness check: the database is not reachable", exc_info=True)
        return False


@app.get("/ready", response_model=ReadyResponse, responses={503: {"model": ReadyResponse}})
def ready():
    """Readiness: can the API serve requests? (/health only says the process is alive.)
    Reports whether the API keys are configured, never their values."""
    database = _check_database()
    body = ReadyResponse(
        status="ready" if database else "not_ready",
        database=database,
        llm_key_set=bool(settings.gemini_api_key),
        search_key_set=bool(settings.tavily_api_key),
    )
    if not database:
        return JSONResponse(status_code=503, content=body.model_dump())
    return body


# ------------------------------------------------------------ persistence
def _prepare_thread(db: Session, user: User, request: ChatRequest) -> Thread:
    """Find (or create) the thread for this question and save the question in it."""
    if request.thread_id:
        thread = get_thread_or_404(db, user, request.thread_id)
        _ensure_idle(thread.id)  # 409 if the thread still has a paused or interrupted run
        if thread.title == crud.DEFAULT_TITLE:  # an empty thread made by POST /threads
            thread.title = crud.title_from(request.question)
    else:
        thread = crud.create_thread(db, user, crud.title_from(request.question))
    crud.add_message(db, thread, "user", request.question)
    return thread


def _remember(thread_id: str, answer: dict) -> None:
    """Keep the sources a finished report cited as long-term memories (best effort).

    The passages are not in `answer` (the API never returns them), so they are read from the run's
    final checkpoint. A failure here is logged and never touches the report the user already has.
    """
    if not settings.memory_enabled:
        return
    try:
        sources = get_graph().get_state(_config(thread_id)).values.get("sources", [])
        memory_service.remember_run(thread_id, answer["question"], answer["report"], sources)
    except Exception:  # noqa: BLE001
        log.exception("could not remember the findings of thread %s", thread_id)


def _save_answer(thread_id: str, answer: dict) -> int | None:
    """Save a finished report. Returns the message id, or None if it could not be saved.

    Uses its own short session: the agent may have run for minutes, and for /chat/stream
    this runs inside the response generator, after the request-scoped session is gone.
    A failure here is logged but never throws away a report the user already waited for.
    Once the report is saved, its findings are remembered (Day 10).
    """
    try:
        with SessionLocal() as session:
            thread = crud.get_thread_by_id(session, thread_id)
            if thread is None:  # the thread was deleted while the agent was running
                return None
            message_id = crud.save_answer(session, thread, answer).id
    except Exception:  # noqa: BLE001
        log.exception("could not save the answer to thread %s", thread_id)
        return None
    _remember(thread_id, answer)
    return message_id


# ------------------------------------------------------- runs (Day 9)
def _config(thread_id: str) -> dict:
    """The chat thread's id doubles as the checkpointer's thread_id."""
    return {"configurable": {"thread_id": thread_id}}


def _run_status(thread_id: str):
    """('idle' | 'awaiting_approval' | 'interrupted', state snapshot) of a thread's agent run."""
    snapshot = get_graph().get_state(_config(thread_id))
    if not snapshot.next:
        return "idle", snapshot
    if any(task.interrupts for task in snapshot.tasks):
        return "awaiting_approval", snapshot
    return "interrupted", snapshot


def _ensure_idle(thread_id: str) -> None:
    status, _ = _run_status(thread_id)
    if status != "idle":
        raise HTTPException(
            status_code=409,
            detail=(
                f"This thread has an unfinished run ({status}). Continue it with POST /threads/{thread_id}/resume "
                f"or discard it with DELETE /threads/{thread_id}/run before asking a new question."
            ),
        )


def _decision(thread_id: str, body: ApprovalDecision | None) -> dict | None:
    """What to resume with: a decision dict (paused run) or None (interrupted run). 409/400 otherwise."""
    status, _ = _run_status(thread_id)
    if status == "idle":
        raise HTTPException(status_code=409, detail="This thread has no unfinished run to resume.")
    if status == "awaiting_approval":
        if body is None:
            raise HTTPException(
                status_code=400,
                detail='This run is waiting for approval. Send {"approved": true} or {"approved": false, "feedback": "..."}.',
            )
        return {"approved": body.approved, "feedback": body.feedback or ""}
    return None  # interrupted: just continue, a decision in the body is ignored


def _answer(values: dict, elapsed: float) -> dict:
    return {
        "question": values["question"],
        "report": values["draft"],
        "sub_questions": values["sub_questions"],
        "sources": [{"id": s["id"], "title": s["title"], "url": s["url"]} for s in values["sources"]],
        "revision_count": values["revision_count"],
        "elapsed_seconds": round(elapsed, 2),
    }


def _execute(thread_id: str, graph_input) -> ChatResponse:
    """Run (or continue) the agent on a thread and build the response.

    graph_input: a fresh initial state, Command(resume=decision) for a paused run, or None for an
    interrupted one. A finished report is saved; a paused run returns its draft and saves nothing yet.
    """
    started = time.perf_counter()
    try:
        get_graph().invoke(graph_input, _config(thread_id))
        status, snapshot = _run_status(thread_id)
    except RuntimeError as exc:
        # Expected failures raised by the nodes: all searches failed, no readable
        # sources, missing API key... The message says what went wrong. The saved state stays,
        # so POST /threads/{id}/resume can try again from the failed step.
        log.warning("agent failed: %s", exc)
        raise HTTPException(status_code=502, detail=f"The research agent could not finish: {exc}") from exc
    except Exception as exc:  # noqa: BLE001 - a real bug: log it fully, hide the details from the client
        log.exception("unexpected error while running the agent")
        raise HTTPException(status_code=500, detail="Internal error while running the agent.") from exc

    answer = _answer(snapshot.values, time.perf_counter() - started)
    if status == "awaiting_approval":
        return ChatResponse(thread_id=thread_id, status="awaiting_approval", message_id=None, **answer)
    message_id = _save_answer(thread_id, answer)
    return ChatResponse(thread_id=thread_id, status="completed", message_id=message_id, **answer)


# ------------------------------------------------------------------- chat
@app.post(
    "/chat",
    response_model=ChatResponse,
    dependencies=[Depends(rate_limit)],
    responses={
        404: {"model": ErrorResponse},
        409: {"model": ErrorResponse},
        429: {"model": ErrorResponse},
        502: {"model": ErrorResponse},
        500: {"model": ErrorResponse},
    },
)
def chat(
    request: ChatRequest,
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> ChatResponse:
    """Run the full research loop (recall, plan, search, read, write, critique) and return the report.

    The question and the report are saved in a thread: pass `thread_id` to continue one,
    or leave it out to start a new thread (its id is in the response). Findings from your
    earlier threads can be reused, and this report's sources are remembered for later.

    With `require_approval: true` the run pauses before the report is final: the response has
    status "awaiting_approval" and the draft; answer it with POST /threads/{thread_id}/resume.

    Rate limited per client: over the limit the answer is 429 with a Retry-After header.
    """
    thread_id = _prepare_thread(db, user, request).id  # 404/409 for a bad thread, before any agent work
    return _execute(thread_id, initial_state(request.question, request.require_approval, user.id))


def _sse(event: dict) -> str:
    """Format one event as Server-Sent Events text: 'event: name', 'data: json', blank line."""
    return f"event: {event['event']}\ndata: {json.dumps(event['data'], ensure_ascii=False)}\n\n"


def _decorate(event: dict, thread_id: str) -> dict:
    """Add the thread id (and, for a finished report, the saved message id) to an agent event."""
    if event["event"] in ("start", "approval_required"):
        return {"event": event["event"], "data": {**event["data"], "thread_id": thread_id}}
    if event["event"] == "report":
        message_id = _save_answer(thread_id, event["data"])
        return {"event": "report", "data": {**event["data"], "thread_id": thread_id, "message_id": message_id}}
    return event


def _sse_response(events) -> StreamingResponse:
    return StreamingResponse(
        events,
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",  # tell nginx-style proxies not to buffer the stream
        },
    )


_SSE_DOC = {
    200: {
        "description": (
            "A stream of Server-Sent Events: start, step_start, token, step_done, then one of "
            "report (success), approval_required (the run paused, waiting for a person) or error (failure). "
            "`start`, `approval_required` and `report` also carry the thread_id. "
            "Swagger UI cannot display a live stream: use scripts/stream_cli.py or curl -N."
        ),
        "content": {"text/event-stream": {"schema": {"type": "string"}}},
    },
    404: {"model": ErrorResponse},
    409: {"model": ErrorResponse},
    429: {"model": ErrorResponse},
}


@app.post("/chat/stream", responses=_SSE_DOC, dependencies=[Depends(rate_limit)])
def chat_stream(
    request: ChatRequest,
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> StreamingResponse:
    """Same as /chat, but streams progress as Server-Sent Events while the agent works.

    Request validation (422), an unknown thread (404), a thread with an unfinished run (409) and the
    rate limit (429) still return normal errors before any streaming starts. Once the stream has begun
    the status is already 200, so a failure arrives as an `error` event. The question is saved up front;
    the report is saved when it is finished (if the client disconnects earlier, the report is not saved).
    """
    graph = get_graph()
    thread_id = _prepare_thread(db, user, request).id
    user_id = user.id

    def events():
        for event in stream_research(graph, request.question, _config(thread_id), request.require_approval, user_id):
            yield _sse(_decorate(event, thread_id))

    return _sse_response(events())


# ------------------------------------------------- unfinished runs (Day 9)
_RUN_ERRORS = {404: {"model": ErrorResponse}, 400: {"model": ErrorResponse}, 409: {"model": ErrorResponse}}


@app.get("/threads/{thread_id}/run", response_model=RunStatus, responses={404: {"model": ErrorResponse}}, tags=["threads"])
def read_run(
    thread_id: str,
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> RunStatus:
    """Is this thread's last run finished, waiting for approval, or interrupted? Includes the current draft."""
    get_thread_or_404(db, user, thread_id)
    status, snapshot = _run_status(thread_id)
    if status == "idle":
        return RunStatus(thread_id=thread_id, status="idle")
    values = snapshot.values
    return RunStatus(
        thread_id=thread_id,
        status=status,
        next=list(snapshot.next),
        question=values.get("question"),
        draft=values.get("draft", ""),
        sources=[{"id": s["id"], "title": s["title"], "url": s["url"]} for s in values.get("sources", [])],
        revision_count=values.get("revision_count"),
    )


@app.post(
    "/threads/{thread_id}/resume",
    response_model=ChatResponse,
    responses={**_RUN_ERRORS, 429: {"model": ErrorResponse}, 502: {"model": ErrorResponse}},
    tags=["threads"],
    dependencies=[Depends(rate_limit)],
)
def resume_run(
    thread_id: str,
    body: ApprovalDecision | None = None,
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> ChatResponse:
    """Continue this thread's unfinished run.

    * Paused for approval: send {"approved": true} to accept the draft, or
      {"approved": false, "feedback": "..."} to have it rewritten (it then comes back for approval again).
    * Interrupted (a failure or a restart): send no body; the run continues from the last finished step.
    """
    get_thread_or_404(db, user, thread_id)
    decision = _decision(thread_id, body)
    return _execute(thread_id, Command(resume=decision) if decision is not None else None)


@app.post(
    "/threads/{thread_id}/resume/stream",
    responses=_SSE_DOC,
    tags=["threads"],
    dependencies=[Depends(rate_limit)],
)
def resume_run_stream(
    thread_id: str,
    body: ApprovalDecision | None = None,
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> StreamingResponse:
    """Same as POST /threads/{id}/resume, but streams the continued run as Server-Sent Events."""
    get_thread_or_404(db, user, thread_id)
    decision = _decision(thread_id, body)
    graph = get_graph()

    def events():
        for event in stream_resume(graph, _config(thread_id), decision):
            yield _sse(_decorate(event, thread_id))

    return _sse_response(events())


@app.delete("/threads/{thread_id}/run", status_code=204, responses={404: {"model": ErrorResponse}, 409: {"model": ErrorResponse}}, tags=["threads"])
def discard_run(
    thread_id: str,
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> None:
    """Throw away a paused or interrupted run (its question stays in the history; no report is saved)."""
    get_thread_or_404(db, user, thread_id)
    if _run_status(thread_id)[0] == "idle":
        raise HTTPException(status_code=409, detail="This thread has no unfinished run to discard.")
    delete_checkpoints(thread_id)
