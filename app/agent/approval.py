"""The human-approval node (Day 9).

When a run was started with require_approval=True, the graph reaches this node after the
critic is done. `interrupt()` then *pauses the whole run*: LangGraph saves the state with
the checkpointer and returns control to the caller. Nothing keeps running or waiting in
memory, so the person can answer minutes or days later, even after the server restarted.

The answer is sent back with `Command(resume={"approved": bool, "feedback": str})`. LangGraph
re-runs this node from its first line, and this time `interrupt()` returns that answer
instead of pausing. For that reason the node must stay free of side effects before the
`interrupt()` call.
"""
from langgraph.types import interrupt

from .state import ResearchState

DEFAULT_FEEDBACK = "The reviewer rejected this draft. Improve accuracy, clarity and citations."


def _parse_decision(decision) -> tuple[bool, str]:
    """Accept {"approved": bool, "feedback": str} (or a bare bool) and return (approved, feedback)."""
    if isinstance(decision, dict):
        return bool(decision.get("approved")), str(decision.get("feedback") or "").strip()
    return bool(decision), ""


def approval(state: ResearchState) -> dict:
    request = {
        "question": state["question"],
        "draft": state["draft"],
        "sources": [{"id": s["id"], "title": s["title"], "url": s["url"]} for s in state["sources"]],
        "revision_count": state["revision_count"],
        "human_rounds": state["human_rounds"],
    }
    decision = interrupt(request)  # pauses here until the run is resumed with a decision

    approved, feedback = _parse_decision(decision)
    if approved:
        return {"approval": "approved", "human_feedback": ""}

    feedback = feedback or DEFAULT_FEEDBACK
    return {
        "approval": "rejected",
        "human_feedback": feedback,
        # The writer already knows how to rewrite from `critique`, so the person's feedback goes there.
        "critique": f"Human reviewer feedback: {feedback}",
        "needs_revision": True,
        "human_rounds": state["human_rounds"] + 1,
    }
