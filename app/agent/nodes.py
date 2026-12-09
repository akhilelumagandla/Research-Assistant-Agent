"""Graph nodes. Each takes the state and returns a partial state update.

Day 2: planner (LLM) and searcher (Tavily) are real.
reader, writer and critic are still stubs and get replaced on Days 3-4.
"""
import logging

from pydantic import BaseModel, Field

from app.config import settings
from app.llm import get_llm
from app.tools.search import SearchError, search_web

from .prompts import PLANNER_PROMPT
from .state import ResearchState

log = logging.getLogger(__name__)


# ---------------------------------------------------------------- planner
class SubQuestions(BaseModel):
    """Structured output the LLM must return."""

    sub_questions: list[str] = Field(description="3 to 5 specific, self-contained research sub-questions")


def planner(state: ResearchState) -> dict:
    llm = get_llm().with_structured_output(SubQuestions)
    result = llm.invoke([("system", PLANNER_PROMPT), ("human", state["question"])])

    # Clean up: strip, drop empties and duplicates, cap the count.
    seen, cleaned = set(), []
    for q in result.sub_questions:
        q = q.strip()
        if q and q.lower() not in seen:
            seen.add(q.lower())
            cleaned.append(q)
    cleaned = cleaned[: settings.max_sub_questions]

    if not cleaned:
        raise ValueError("Planner returned no sub-questions")
    return {"sub_questions": cleaned}


# --------------------------------------------------------------- searcher
def searcher(state: ResearchState) -> dict:
    results = []
    for sq in state["sub_questions"]:
        try:
            hits = search_web(sq)
            results.append({"sub_question": sq, "results": hits, "error": None})
        except SearchError as exc:
            # One failed search should not kill the whole run.
            log.warning("search failed: %s", exc)
            results.append({"sub_question": sq, "results": [], "error": str(exc)})

    if not any(r["results"] for r in results):
        raise RuntimeError("All searches failed or returned nothing")
    return {"search_results": results}


# ----------------------------------------------- STUBS (Days 3-4 replace)
def reader(state: ResearchState) -> dict:
    """Interim: turn search snippets into numbered sources (deduplicated by URL).
    Day 3 replaces this with real page fetching and passage extraction."""
    sources, seen = [], set()
    for entry in state["search_results"]:
        for hit in entry["results"]:
            if hit["url"] in seen:
                continue
            seen.add(hit["url"])
            sources.append(
                {
                    "id": len(sources) + 1,
                    "url": hit["url"],
                    "title": hit["title"],
                    "passages": [hit["content"]] if hit["content"] else [],
                }
            )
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
