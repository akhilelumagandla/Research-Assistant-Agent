"""Shared state that flows through the graph.

Each node receives this dict and returns only the keys it wants to update.
Designing the state first makes every later node easy to write and test.
"""
from typing import TypedDict


class Source(TypedDict):
    id: int               # citation number used in the report, e.g. [1]
    url: str
    title: str
    passages: list[str]   # extracted text the writer is allowed to cite


class ResearchState(TypedDict):
    question: str
    sub_questions: list[str]
    # one entry per sub-question: {"sub_question": str, "results": [{title, url, content}], "error": str | None}
    search_results: list[dict]
    sources: list[Source]
    draft: str
    critique: str
    needs_revision: bool
    revision_count: int


def initial_state(question: str) -> ResearchState:
    """Build a clean starting state for a new research question."""
    return ResearchState(
        question=question,
        sub_questions=[],
        search_results=[],
        sources=[],
        draft="",
        critique="",
        needs_revision=False,
        revision_count=0,
    )
