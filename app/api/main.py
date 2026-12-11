"""The FastAPI application.

Run:  uvicorn app.api.main:app --reload
Docs: http://127.0.0.1:8000/docs   (interactive, try /chat right there)

/chat is a plain `def` on purpose: the agent is synchronous and takes a while, and
FastAPI runs sync endpoints in a thread pool, so one slow request never blocks the
others (or /health).
"""
import logging
import time
from contextlib import asynccontextmanager
from functools import lru_cache

from fastapi import FastAPI, HTTPException

from app.agent.graph import build_graph
from app.agent.state import initial_state
from app.tools.mcp_client import get_client

from .schemas import ChatRequest, ChatResponse, ErrorResponse, HealthResponse, SourceOut

log = logging.getLogger(__name__)

VERSION = "0.6.0"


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
