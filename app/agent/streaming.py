"""Turns one LangGraph run into a stream of small, UI-friendly events (Day 7).

`stream_research(graph, question)` is a plain generator of {"event": str, "data": dict}.
It knows nothing about HTTP: app/api/main.py formats the events as Server-Sent Events,
and tests can consume it directly.

Events, in the order a client sees them:
    start        {question}
    step_start   {node, label, round?}           a node begins (round = writer/critic round, 1-based)
    token        {text}                          a piece of the writer's draft, as the LLM produces it
    step_done    {node, label, seconds, ...}     a node finished (+ a small per-node summary)
    report       {question, report, sub_questions, sources, revision_count, elapsed_seconds}
    error        {detail}                        the run failed; nothing else follows

The live tokens are a preview. The `report` event carries the finalized text (invalid
citations removed, Sources list appended), so a client should replace the preview with it.
When the critic sends the draft back, a new `step_start` for "writer" arrives: clear the preview.

Two LangGraph stream modes are combined:
    "updates"  -> one chunk per finished node  (steps)
    "messages" -> one chunk per LLM token      (tokens; we keep only the writer's)
"""
import logging
import time
from typing import Iterator

from langgraph.graph import END

from .graph import route_after_critic
from .nodes import _as_text
from .state import ResearchState, initial_state

log = logging.getLogger(__name__)

LABELS = {
    "planner": "Planning sub-questions",
    "searcher": "Searching the web",
    "reader": "Reading sources",
    "writer": "Writing the report",
    "critic": "Fact-checking the draft",
}

# The graph is a straight line until the critic decides whether to loop back.
_NEXT = {"planner": "searcher", "searcher": "reader", "reader": "writer", "writer": "critic"}


def _next_node(node: str, state: ResearchState) -> str | None:
    if node == "critic":
        nxt = route_after_critic(state)
        return None if nxt == END else nxt
    return _NEXT.get(node)


def _step_start(node: str, state: ResearchState) -> dict:
    data = {"node": node, "label": LABELS[node]}
    if node in ("writer", "critic"):
        data["round"] = state["revision_count"] + 1
    return {"event": "step_start", "data": data}


def _summary(node: str, update: dict) -> dict:
    """A few facts about what the node produced (never the full text: the report event has that)."""
    if node == "planner":
        return {"sub_questions": update["sub_questions"]}
    if node == "searcher":
        entries = update["search_results"]
        return {
            "searches": len(entries),
            "failed_searches": sum(1 for e in entries if e["error"]),
            "hits": sum(len(e["results"]) for e in entries),
        }
    if node == "reader":
        return {"sources": [{"id": s["id"], "title": s["title"], "url": s["url"]} for s in update["sources"]]}
    if node == "writer":
        return {"draft_chars": len(update["draft"])}
    if node == "critic":
        return {
            "needs_revision": update["needs_revision"],
            "revision_count": update["revision_count"],
            "critique": update["critique"],
        }
    return {}


def stream_research(graph, question: str) -> Iterator[dict]:
    """Run the agent and yield events. Failures become a final `error` event instead of raising."""
    started = time.perf_counter()
    state = initial_state(question)  # our own copy, updated as nodes finish
    node = "planner"
    step_started = time.perf_counter()

    yield {"event": "start", "data": {"question": question}}
    yield _step_start(node, state)

    try:
        for mode, payload in graph.stream(initial_state(question), stream_mode=["updates", "messages"]):
            if mode == "messages":
                chunk, meta = payload
                # Planner and critic also call the LLM (structured output): their tokens are not for the user.
                if meta.get("langgraph_node") == "writer":
                    text = _as_text(chunk.content) if chunk.content else ""
                    if text:
                        yield {"event": "token", "data": {"text": text}}
                continue

            for node, update in payload.items():  # "updates": {node_name: partial_state}
                state.update(update)
                now = time.perf_counter()
                yield {
                    "event": "step_done",
                    "data": {
                        "node": node,
                        "label": LABELS[node],
                        "seconds": round(now - step_started, 2),
                        **_summary(node, update),
                    },
                }
                step_started = now
                nxt = _next_node(node, state)
                if nxt:
                    yield _step_start(nxt, state)
    except RuntimeError as exc:
        # Expected failures raised by the nodes (all searches failed, no sources, missing key...).
        log.warning("agent failed while streaming: %s", exc)
        yield {"event": "error", "data": {"detail": f"The research agent could not finish: {exc}"}}
        return
    except Exception:  # noqa: BLE001 - a real bug: log it fully, hide the details from the client
        log.exception("unexpected error while streaming")
        yield {"event": "error", "data": {"detail": "Internal error while running the agent."}}
        return

    yield {
        "event": "report",
        "data": {
            "question": question,
            "report": state["draft"],
            "sub_questions": state["sub_questions"],
            "sources": [{"id": s["id"], "title": s["title"], "url": s["url"]} for s in state["sources"]],
            "revision_count": state["revision_count"],
            "elapsed_seconds": round(time.perf_counter() - started, 2),
        },
    }
