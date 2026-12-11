"""Wires the nodes into a LangGraph and decides when the revise loop stops.

Run live:  python -m app.agent.graph "your research question"
"""
import sys

from langgraph.graph import END, START, StateGraph

from app.config import settings

from . import nodes
from .state import ResearchState, initial_state

NODE_NAMES = ["planner", "searcher", "reader", "writer", "critic"]


def route_after_critic(state: ResearchState) -> str:
    """Loop back to the writer until the critic is satisfied or the cap is hit."""
    if state["needs_revision"] and state["revision_count"] < settings.max_revisions:
        return "writer"
    return END


def build_graph():
    g = StateGraph(ResearchState)
    for name in NODE_NAMES:
        g.add_node(name, getattr(nodes, name))
    g.add_edge(START, "planner")
    g.add_edge("planner", "searcher")
    g.add_edge("searcher", "reader")
    g.add_edge("reader", "writer")
    g.add_edge("writer", "critic")
    g.add_conditional_edges("critic", route_after_critic, {"writer": "writer", END: END})
    return g.compile()


if __name__ == "__main__":
    from app.tools.mcp_client import call_summary, get_client

    graph = build_graph()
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
