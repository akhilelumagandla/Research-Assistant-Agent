"""Turns one LangGraph run into a stream of small, UI-friendly events (Day 7, extended on Days 9 and 10).

`stream_research(graph, question)` and `stream_resume(graph, config, decision)` are plain
generators of {"event": str, "data": dict}. They know nothing about HTTP: app/api/main.py
formats the events as Server-Sent Events, and tests can consume them directly.

Events, in the order a client sees them:
    start              {question}
    step_start         {node, label, round?}   a node begins (round = writer/critic round, 1-based)
    token              {text}                  a piece of the writer's draft, as the LLM produces it
    step_done          {node, label, seconds, ...}   a node finished (+ a small per-node summary)
    approval_required  {question, draft, sources, revision_count, human_rounds}
                                               the run PAUSED and waits for a person (Day 9); nothing follows
    report             {question, report, sub_questions, sources, revision_count, elapsed_seconds}
    error              {detail}                the run failed; nothing else follows

Every stream ends with exactly one of: report, approval_required or error.

The first step of a new run is `recall` (Day 10): its step_done says how many earlier findings
were recalled from long-term memory, and the reader's step_done says how many of the sources are
such findings.

The live tokens are a preview. The `report` event carries the finalized text (invalid
citations removed, Sources list appended), so a client should replace the preview with it.
When the draft is sent back (by the critic or by a person), a new `step_start` for "writer"
arrives: clear the preview.

Two LangGraph stream modes are combined:
    "updates"  -> one chunk per finished node  (steps), plus an "__interrupt__" chunk on a pause
    "messages" -> one chunk per LLM token      (tokens; we keep only the writer's)
"""
import logging
import time
from typing import Iterator

from langgraph.graph import END
from langgraph.types import Command

from .graph import route_after_approval, route_after_critic
from .nodes import _as_text
from .state import ResearchState, initial_state

log = logging.getLogger(__name__)

LABELS = {
    "recall": "Recalling earlier findings",
    "planner": "Planning sub-questions",
    "searcher": "Searching the web",
    "reader": "Reading sources",
    "writer": "Writing the report",
    "critic": "Fact-checking the draft",
    "approval": "Waiting for your approval",
}

INTERRUPT_KEY = "__interrupt__"

# The graph is a straight line until the critic (and then the approval) decide whether to loop back.
_NEXT = {"recall": "planner", "planner": "searcher", "searcher": "reader", "reader": "writer", "writer": "critic"}


def _next_node(node: str, state: ResearchState) -> str | None:
    if node == "critic":
        nxt = route_after_critic(state)
    elif node == "approval":
        nxt = route_after_approval(state)
    else:
        return _NEXT.get(node)
    return None if nxt == END else nxt


def _step_start(node: str, state: ResearchState) -> dict:
    data = {"node": node, "label": LABELS[node]}
    if node in ("writer", "critic"):
        data["round"] = state["revision_count"] + 1
    return {"event": "step_start", "data": data}


def _summary(node: str, update: dict) -> dict:
    """A few facts about what the node produced (never the full text: the report event has that)."""
    if node == "recall":
        return {"recalled": len(update["memories"])}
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
        return {
            "sources": [{"id": s["id"], "title": s["title"], "url": s["url"]} for s in update["sources"]],
            "recalled": sum(1 for s in update["sources"] if s.get("from_memory")),
        }
    if node == "writer":
        return {"draft_chars": len(update["draft"])}
    if node == "critic":
        return {
            "needs_revision": update["needs_revision"],
            "revision_count": update["revision_count"],
            "critique": update["critique"],
        }
    if node == "approval":
        return {"approval": update["approval"], "human_feedback": update["human_feedback"]}
    return {}


def _stream(graph, graph_input, state: dict, config, node: str, question: str) -> Iterator[dict]:
    """Run (or continue) the graph and yield events. `state` is our own copy, updated as nodes finish;
    `node` is the first node that will run."""
    started = time.perf_counter()
    step_started = time.perf_counter()
    paused = False

    yield {"event": "start", "data": {"question": question}}
    yield _step_start(node, state)

    try:
        for mode, payload in graph.stream(graph_input, config, stream_mode=["updates", "messages"]):
            if mode == "messages":
                chunk, meta = payload
                # Planner and critic also call the LLM (structured output): their tokens are not for the user.
                if meta.get("langgraph_node") == "writer":
                    text = _as_text(chunk.content) if chunk.content else ""
                    if text:
                        yield {"event": "token", "data": {"text": text}}
                continue

            for name, update in payload.items():  # "updates": {node_name: partial_state}
                if name == INTERRUPT_KEY:
                    # The approval node called interrupt(): the run is saved and paused, not finished.
                    paused = True
                    yield {"event": "approval_required", "data": {"question": question, **update[0].value}}
                    continue
                state.update(update)
                now = time.perf_counter()
                yield {
                    "event": "step_done",
                    "data": {
                        "node": name,
                        "label": LABELS[name],
                        "seconds": round(now - step_started, 2),
                        **_summary(name, update),
                    },
                }
                step_started = now
                nxt = _next_node(name, state)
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

    if paused:
        return  # approval_required was the last event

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


def stream_research(
    graph, question: str, config=None, require_approval: bool = False, user_id: int | None = None
) -> Iterator[dict]:
    """Start a new run and yield events. Failures become a final `error` event instead of raising.

    `config` ({"configurable": {"thread_id": ...}}) is needed when the graph has a checkpointer.
    `user_id` (Day 10) selects whose long-term memory the run may recall from; None recalls nothing.
    """
    state = initial_state(question, require_approval, user_id)
    yield from _stream(graph, dict(state), dict(state), config, "recall", question)


def stream_resume(graph, config, decision: dict | None = None) -> Iterator[dict]:
    """Continue a saved run and yield events.

    decision given -> the run is paused at the approval step: {"approved": bool, "feedback": str}.
    decision None  -> the run was interrupted (crash, restart): continue from the last finished step.
    The caller checks beforehand that there is something to resume. `elapsed_seconds` in the final
    report only covers this part of the run.
    """
    snapshot = graph.get_state(config)
    state = dict(snapshot.values)
    graph_input = Command(resume=decision) if decision is not None else None
    yield from _stream(graph, graph_input, state, config, snapshot.next[0], state["question"])
