"""Graph nodes. Each takes the state and returns a partial state update.

Day 2: planner (LLM) and searcher (Tavily) are real.
Day 3: reader (page fetching + passage extraction) and writer (cited report) are real.
Day 4: critic (LLM fact-checker) is real, and every LLM call retries transient errors.
Day 5: search and page reading go through our own MCP server (see app/tools/mcp_tools.py),
       which also adds PDF and arXiv reading.
Day 10: recall (long-term memory) runs first; the reader adds the recalled findings to the sources.
"""
import logging
import re
from concurrent.futures import ThreadPoolExecutor
from itertools import zip_longest
from typing import Literal

from pydantic import BaseModel, Field

from app.config import settings
from app.llm import get_llm
from app.memory.service import recall_for_question
from app.tools.fetch import FetchError
from app.tools.mcp_tools import fetch_page, search_web  # served by mcp_server/server.py
from app.tools.search import SearchError

from .prompts import CRITIC_PROMPT, PLANNER_PROMPT, WRITER_PROMPT
from .retry import invoke_with_retry
from .state import ResearchState

log = logging.getLogger(__name__)


# ----------------------------------------------------------------- recall
def recall(state: ResearchState) -> dict:
    """Look up findings from the user's earlier runs that are relevant to this question.

    Never fails the run: without a user, with memory switched off or on any error it recalls nothing.
    """
    user_id = state.get("user_id")
    if user_id is None:
        return {"memories": []}
    return {"memories": recall_for_question(user_id, state["question"])}


# ---------------------------------------------------------------- planner
class SubQuestions(BaseModel):
    """Structured output the LLM must return."""

    sub_questions: list[str] = Field(description="3 to 5 specific, self-contained research sub-questions")


def planner(state: ResearchState) -> dict:
    llm = get_llm().with_structured_output(SubQuestions)
    result = invoke_with_retry(llm, [("system", PLANNER_PROMPT), ("human", state["question"])])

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


# ----------------------------------------------------------------- reader
def _candidates(search_results: list[dict]) -> list[dict]:
    """Unique hits, interleaved across sub-questions (every sub-question's top hit
    first, then every second hit, ...) so the source cap doesn't favour the first one."""
    out, seen = [], set()
    for rank_group in zip_longest(*[e["results"] for e in search_results]):
        for entry, hit in zip(search_results, rank_group):
            if hit is None or hit["url"] in seen:
                continue
            seen.add(hit["url"])
            out.append({**hit, "sub_question": entry["sub_question"]})
    return out


def _chunk_text(text: str, size: int) -> list[str]:
    """Group paragraphs into chunks of at most ~`size` characters."""
    chunks, current = [], ""
    for para in (p.strip() for p in text.split("\n")):
        if not para:
            continue
        if current and len(current) + len(para) + 1 > size:
            chunks.append(current)
            current = ""
        current = f"{current}\n{para}".strip()
    if current:
        chunks.append(current)
    return [c[:size] for c in chunks]


def _pick_passages(text: str, query: str, k: int, size: int) -> list[str]:
    """Keep the k chunks that share the most words with the query, in page order."""
    chunks = _chunk_text(text, size)
    terms = {w for w in re.findall(r"[a-z0-9]+", query.lower()) if len(w) > 3}

    def score(i: int) -> int:
        low = chunks[i].lower()
        return sum(t in low for t in terms)

    best = sorted(range(len(chunks)), key=lambda i: -score(i))[:k]  # stable: ties keep page order
    return [chunks[i] for i in sorted(best)]


def _read_one(cand: dict) -> list[str]:
    """Passages for one search hit. Falls back to the search snippet if the page can't be read."""
    try:
        text = fetch_page(cand["url"])
        passages = _pick_passages(text, cand["sub_question"], settings.passages_per_source, settings.passage_chars)
        if passages:
            return passages
    except FetchError as exc:
        log.warning("fetch failed, falling back to snippet: %s", exc)
    return [cand["content"]] if cand.get("content") else []


def reader(state: ResearchState) -> dict:
    """Fetch the pages behind the search hits and keep the passages the writer may cite.

    Day 10: findings recalled from memory are appended after the fresh sources (a fresh page
    wins when both have the same URL). They get the next citation numbers and `from_memory: True`.
    """
    cands = _candidates(state["search_results"])[: settings.max_sources]
    with ThreadPoolExecutor(max_workers=settings.fetch_workers) as pool:
        all_passages = list(pool.map(_read_one, cands))

    sources = []
    for cand, passages in zip(cands, all_passages):
        if not passages:
            continue
        sources.append(
            {
                "id": len(sources) + 1,
                "url": cand["url"],
                "title": cand["title"] or cand["url"],
                "passages": passages,
            }
        )

    seen = {s["url"] for s in sources}
    for memory in state.get("memories", []):
        if memory["url"] in seen or not memory["passages"]:
            continue
        seen.add(memory["url"])
        sources.append(
            {
                "id": len(sources) + 1,
                "url": memory["url"],
                "title": memory["title"] or memory["url"],
                "passages": memory["passages"],
                "from_memory": True,
            }
        )

    if not sources:
        raise RuntimeError("Reader found no readable sources")
    return {"sources": sources}


# ----------------------------------------------------------------- writer
_CITATION = re.compile(r"\[(\d+(?:\s*,\s*\d+)*)\]")
_SOURCES_TAIL = re.compile(r"\n#{1,6}\s*(?:sources|references)\b.*\Z", re.IGNORECASE | re.DOTALL)


def _as_text(content) -> str:
    """Gemini may return a plain string or a list of content parts."""
    if isinstance(content, str):
        return content
    return "".join(p if isinstance(p, str) else p.get("text", "") for p in content)


def _format_sources(sources: list[dict]) -> str:
    return "\n\n".join(
        f"[{s['id']}] {s['title']}\nURL: {s['url']}\n" + "\n".join(s["passages"]) for s in sources
    )


def _finalize_report(body: str, sources: list[dict]) -> str:
    """Drop citations that point to non-existent sources, then append the Sources list
    ourselves, so every URL in the report comes from the state and never from the LLM."""
    valid = {s["id"] for s in sources}

    def fix(match: re.Match) -> str:
        keep = [n for n in re.findall(r"\d+", match.group(1)) if int(n) in valid]
        return f"[{', '.join(keep)}]" if keep else ""

    body = _SOURCES_TAIL.sub("", body.strip())
    body = _CITATION.sub(fix, body).strip()
    refs = "\n".join(f"- [{s['id']}] [{s['title']}]({s['url']})" for s in sources)
    return f"{body}\n\n## Sources\n\n{refs}"


def writer(state: ResearchState) -> dict:
    if not state["sources"]:
        raise RuntimeError("Writer has no sources to cite")
    human = f"Question: {state['question']}\n\nSources:\n{_format_sources(state['sources'])}"
    if state["critique"] and state["draft"]:
        human += f"\n\nPrevious draft:\n{state['draft']}\n\nReviewer feedback to address:\n{state['critique']}"
    response = invoke_with_retry(get_llm(), [("system", WRITER_PROMPT), ("human", human)])
    return {"draft": _finalize_report(_as_text(response.content), state["sources"])}


# ----------------------------------------------------------------- critic
class Critique(BaseModel):
    """Structured output the critic LLM must return."""

    unsupported_claims: list[str] = Field(
        default_factory=list, description="One short line per real problem found; empty if none"
    )
    verdict: Literal["PASS", "REVISE"]
    feedback: str = Field(description="2 to 4 sentences telling the writer exactly what to fix")


def critic(state: ResearchState) -> dict:
    """Fact-check the draft against the sources and decide whether the writer should try again."""
    round_no = state["revision_count"] + 1
    human = f"Draft:\n{state['draft']}\n\nSources:\n{_format_sources(state['sources'])}"
    try:
        llm = get_llm().with_structured_output(Critique)
        result = invoke_with_retry(llm, [("system", CRITIC_PROMPT), ("human", human)])
    except Exception as exc:
        # A broken critic must not throw away a finished draft: accept it and move on.
        log.warning("critic failed, accepting the draft as-is: %s", exc)
        return {"critique": "", "needs_revision": False, "revision_count": round_no}

    # Only loop when the critic names at least one concrete problem (no revisions for vague nitpicks).
    claims = [c.strip() for c in result.unsupported_claims if c.strip()]
    needs_revision = result.verdict == "REVISE" and bool(claims)
    critique = ""
    if needs_revision:
        issues = "\n".join(f"- {c}" for c in claims)
        critique = f"{result.feedback.strip()}\n{issues}".strip()
    log.info("critic round %d: %s (%d issues)", round_no, result.verdict, len(claims))
    return {"critique": critique, "needs_revision": needs_revision, "revision_count": round_no}
