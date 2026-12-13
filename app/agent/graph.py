"""Wires the nodes into a LangGraph and decides when the loops stop.

Run live:  python -m app.agent.graph "your research question"

Day 9: build_graph() takes an optional checkpointer, and there is a new `approval` node:

    critic ──(needs revision and rounds < max)──────────────→ writer
       └────(good enough, require_approval)──→ approval ──(rejected)──→ writer
       └────(good enough, no approval)──────→ END   approval ──(approved)──→ END

Day 10: a `recall` node runs first. It looks up findings from the user's earlier runs (long-term
memory) and the reader adds them to the sources. Saving a finished report's findings is NOT a
node: it happens where the report is saved (app/api/main.py), so a draft nobody approved never
becomes a memory.

Runs started without `require_approval` never touch the approval node, and runs without a
`user_id` (like the CLI below) recall nothing.
"""
import sys

from langgraph.graph import END, START, StateGraph

from app.config import settings

from . import nodes
from .approval import approval
from .state import ResearchState, initial_state

NODE_NAMES = ["recall", "planner", "searcher", "reader", "writer", "critic"]


def route_after_critic(state: ResearchState) -> str:
    """Loop back to the writer until the critic is satisfied or the cap is hit, then ask a person (if requested)."""
    if state["needs_revision"] and state["revision_count"] < settings.max_revisions:
        return "writer"
    if state.get("require_approval"):
        return "approval"
    return END


def route_after_approval(state: ResearchState) -> str:
    """A rejected draft goes back to the writer, up to settings.max_human_revisions times."""
    if state["approval"] == "rejected" and state["human_rounds"] <= settings.max_human_revisions:
        return "writer"
    return END


def build_graph(checkpointer=None):
    """Compile the agent. Pass a checkpointer to make runs resumable (required for human approval)."""
    g = StateGraph(ResearchState)
    for name in NODE_NAMES:
        g.add_node(name, getattr(nodes, name))
    g.add_node("approval", approval)
    g.add_edge(START, "recall")
    g.add_edge("recall", "planner")
    g.add_edge("planner", "searcher")
    g.add_edge("searcher", "reader")
    g.add_edge("reader", "writer")
    g.add_edge("writer", "critic")
    g.add_conditional_edges("critic", route_after_critic, {"writer": "writer", "approval": "approval", END: END})
    g.add_conditional_edges("approval", route_after_approval, {"writer": "writer", END: END})
    return g.compile(checkpointer=checkpointer)


if __name__ == "__main__":
    from app.tools.mcp_client import call_summary, get_client

    graph = build_graph()  # no checkpointer: a quick one-shot run without approval or memory
    question = " ".join(sys.argv[1:]) or "How do transformers handle long context?"
    state = initial_state(question)
    try:
        for step in graph.stream(state, stream_mode="updates"):
            for node, update in step.items():
                print(f"--- {node} ---")
                print(update)
                print()
    finally:
        print(f"MCP tool calls this run: {call_summary() or 'none (MCP disabled or not used)'}")
        get_client().close()  # stops the MCP server subprocess
