"""The FastAPI application.

Run:  uvicorn app.api.main:app --reload
Docs: http://127.0.0.1:8000/docs   (interactive, try /chat right there)

/chat is a plain `def` on purpose: the agent is synchronous and takes a while, and
FastAPI runs sync endpoints in a thread pool, so one slow request never blocks the
others (or /health).

/chat/stream (Day 7) runs the same agent but sends Server-Sent Events while it works:
step start/finish, the writer's tokens, and finally the finished report. It is also a
plain sync generator, which Starlette iterates in a thread pool for the same reason.
"""
import json
import logging
import time
from contextlib import asynccontextmanager
from functools import lru_cache

from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse

from app.agent.graph import build_graph
from app.agent.state import initial_state
from app.agent.streaming import stream_research
from app.tools.mcp_client import get_client

from .schemas import ChatRequest, ChatResponse, ErrorResponse, HealthResponse, SourceOut

log = logging.getLogger(__name__)

VERSION = "0.7.0"


@lru_cache
def get_graph():
    """Compile the LangGraph once and reuse it for every request."""
    return build_graph()


@asynccontextmanager
async def lifespan(app: FastAPI):
    yield
    # Shutdown: stop the MCP server subprocess so it is not left running.
    get_client().close()


app = FastAPI(
    title="Research Assistant Agent",
    description="Ask a research question, get a cited Markdown report.",
    version=VERSION,
    lifespan=lifespan,
)


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    return HealthResponse(status="ok", version=VERSION)


@app.post(
    "/chat",
    response_model=ChatResponse,
    responses={502: {"model": ErrorResponse}, 500: {"model": ErrorResponse}},
)
def chat(request: ChatRequest) -> ChatResponse:
    """Run the full research loop (plan, search, read, write, critique) and return the report."""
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

    return ChatResponse(
        question=request.question,
        report=state["draft"],
        sub_questions=state["sub_questions"],
        sources=[SourceOut(id=s["id"], title=s["title"], url=s["url"]) for s in state["sources"]],
        revision_count=state["revision_count"],
        elapsed_seconds=round(time.perf_counter() - started, 2),
    )


def _sse(event: dict) -> str:
    """Format one event as Server-Sent Events text: 'event: name', 'data: json', blank line."""
    return f"event: {event['event']}\ndata: {json.dumps(event['data'], ensure_ascii=False)}\n\n"


_SSE_DOC = {
    200: {
        "description": (
            "A stream of Server-Sent Events: start, step_start, token, step_done, then "
            "report (success) or error (failure). Swagger UI cannot display a live stream: "
            "use scripts/stream_cli.py or curl -N."
        ),
        "content": {"text/event-stream": {"schema": {"type": "string"}}},
    }
}


@app.post("/chat/stream", responses=_SSE_DOC)
def chat_stream(request: ChatRequest) -> StreamingResponse:
    """Same as /chat, but streams progress as Server-Sent Events while the agent works.

    Request validation still returns a normal 422 before any streaming starts. Once the
    stream has begun the status is already 200, so a failure arrives as an `error` event.
    """
    graph = get_graph()

    def events():
        for event in stream_research(graph, request.question):
            yield _sse(event)

    return StreamingResponse(
        events(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",  # tell nginx-style proxies not to buffer the stream
        },
    )
