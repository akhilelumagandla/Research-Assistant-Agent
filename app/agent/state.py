"""Shared state that flows through the graph.

Each node receives this dict and returns only the keys it wants to update.
Designing the state first makes every later node easy to write and test.

Day 9: the state is also what the checkpointer saves after every step, so everything
in it must be plain, serialisable data (strings, numbers, lists, dicts).
Day 10: `user_id` says whose long-term memory to use, and `memories` holds the findings
recalled from it.
"""
from typing import TypedDict


class _SourceBase(TypedDict):
    id: int               # citation number used in the report, e.g. [1]
    url: str
    title: str
    passages: list[str]   # extracted text the writer is allowed to cite


class Source(_SourceBase, total=False):
    from_memory: bool     # Day 10: True for a finding recalled from an earlier run (absent otherwise)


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
    # Day 9: human approval before the report is final
    require_approval: bool  # False: the run never pauses (the default)
    approval: str           # "" (not asked yet) | "approved" | "rejected"
    human_feedback: str     # what the person typed when rejecting a draft
    human_rounds: int       # how many times a person rejected a draft in this run
    # Day 10: long-term memory
    user_id: int | None     # whose memory to recall from; None = no memory (e.g. the plain CLI run)
    # findings recalled for this question: {memory_id, url, title, passages, question, created_at, score}
    memories: list[dict]


def initial_state(question: str, require_approval: bool = False, user_id: int | None = None) -> ResearchState:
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
        require_approval=require_approval,
        approval="",
        human_feedback="",
        human_rounds=0,
        user_id=user_id,
        memories=[],
    )
