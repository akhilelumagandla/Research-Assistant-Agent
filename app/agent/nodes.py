"""Graph nodes. Each takes the state and returns a partial state update.

These are STUBS returning dummy data so the wiring can be tested before any
LLM or search calls exist. Real logic replaces them from Day 2 onward.
"""
from .state import ResearchState


def planner(state: ResearchState) -> dict:
    q = state["question"]
    return {"sub_questions": [f"Background of: {q}", f"Key facts about: {q}", f"Recent developments in: {q}"]}


def searcher(state: ResearchState) -> dict:
    results = [{"sub_question": sq, "urls": [f"https://example.com/{i}"]} for i, sq in enumerate(state["sub_questions"], 1)]
    return {"search_results": results}


def reader(state: ResearchState) -> dict:
    sources = [
        {"id": i, "url": f"https://example.com/{i}", "title": f"Source {i}", "passages": [f"Dummy passage {i}."]}
        for i, _ in enumerate(state["search_results"], 1)
    ]
    return {"sources": sources}


def writer(state: ResearchState) -> dict:
    cites = " ".join(f"[{s['id']}]" for s in state["sources"])
    note = f" (revised after: {state['critique']})" if state["critique"] else ""
    return {"draft": f"# Report: {state['question']}\n\nDummy findings {cites}{note}"}


def critic(state: ResearchState) -> dict:
    # Stub always asks for a revision so the writer <-> critic loop is exercised.
    return {
        "critique": "stub feedback: tighten claims",
        "needs_revision": True,
        "revision_count": state["revision_count"] + 1,
    }
