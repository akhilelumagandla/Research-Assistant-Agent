"""LLM judges for the evaluation (Day 12).

1. check_citations(): is every cited claim really supported by the passages of the sources it cites?
   This is the "citation accuracy" number. Verdicts: yes (fully supported), partial, no.
2. score_quality(): relevance, completeness and clarity of the report, 1 to 5 each.

Both are best effort: a judge failure is stored as {"error": ...} and the question is left out of
that metric instead of crashing the run. Set JUDGE_MODEL in .env to grade with a different model than
the one that wrote the reports (a model grading its own text tends to be too kind, and a second
model also has its own free-tier quota).
"""
from pydantic import BaseModel, Field

from app.agent.retry import invoke_with_retry
from app.config import settings
from app.llm import get_llm

from .metrics import citation_coverage, extract_claims, mean

CLAIMS_PER_CALL = 40

CLAIM_JUDGE_PROMPT = """You are a strict fact-checker. You get numbered claims taken from a research
report. Each claim lists the source numbers it cites, and the passages of those sources are given.

For each claim decide whether the passages of the sources IT CITES support it. Use ONLY the given
passages, never your own knowledge.
- "yes": the cited passages clearly state or directly imply the whole claim.
- "partial": they support only part of the claim, or only loosely.
- "no": they do not support it, they contradict it, or the cited source is unrelated.

Return one verdict per claim, with the claim's number as claim_id. Add a note of at most 15 words
when the verdict is not "yes"."""

QUALITY_PROMPT = """You are an expert reviewer grading a research report against the question it answers.
Score each dimension from 1 (poor) to 5 (excellent):
- relevance: does it answer the question that was asked, without drifting off topic?
- completeness: does it cover the important aspects a knowledgeable reader would expect?
- clarity: is it well organised, precise and easy to follow?
Do not reward length. Do not judge citations or sources (checked separately).
Give a one or two sentence reasoning."""


class ClaimVerdict(BaseModel):
    claim_id: int
    supported: str = Field(description='"yes", "partial" or "no"')
    note: str = ""


class ClaimChecks(BaseModel):
    verdicts: list[ClaimVerdict]


class QualityScores(BaseModel):
    relevance: int = Field(description="1 to 5")
    completeness: int = Field(description="1 to 5")
    clarity: int = Field(description="1 to 5")
    reasoning: str = ""


def get_judge_llm():
    """The grader model: JUDGE_MODEL if set, otherwise the same model as the agent."""
    if not settings.judge_model:
        return get_llm()
    if not settings.gemini_api_key:
        raise RuntimeError("GEMINI_API_KEY is not set. Add it to your .env file.")
    from langchain_google_genai import ChatGoogleGenerativeAI

    return ChatGoogleGenerativeAI(model=settings.judge_model, google_api_key=settings.gemini_api_key, max_retries=5)


def _claims_message(chunk: list[tuple[int, dict]], by_id: dict[int, dict]) -> str:
    needed = sorted({n for _, claim in chunk for n in claim["cites"] if n in by_id})
    sources = "\n\n".join(
        f"[{n}] {by_id[n]['title']}\nURL: {by_id[n]['url']}\n" + "\n".join(by_id[n]["passages"]) for n in needed
    )
    claims = "\n".join(
        f"C{i} (cites {', '.join(f'[{n}]' for n in claim['cites'])}): {claim['text']}" for i, claim in chunk
    )
    return f"Sources:\n{sources}\n\nClaims:\n{claims}"


def check_citations(report: str, sources: list[dict], llm=None) -> dict:
    """Judge every cited claim of a report. Returns counts, strict/lenient accuracy and the unsupported claims."""
    claims = extract_claims(report)
    cited = [(i, c) for i, c in enumerate(claims, 1) if c["cites"]]
    out = {
        "total_claims": len(claims),
        "cited_claims": len(cited),
        "coverage": citation_coverage(claims),
        "judged": 0, "yes": 0, "partial": 0, "no": 0, "unjudged": 0,
        "accuracy_strict": None, "accuracy_lenient": None,
        "unsupported": [], "error": None,
    }
    if not cited:
        return out

    by_id = {s["id"]: s for s in sources}
    verdicts: dict[int, ClaimVerdict] = {}
    try:
        structured = (llm or get_judge_llm()).with_structured_output(ClaimChecks)
        for start in range(0, len(cited), CLAIMS_PER_CALL):
            chunk = cited[start : start + CLAIMS_PER_CALL]
            result = invoke_with_retry(
                structured, [("system", CLAIM_JUDGE_PROMPT), ("human", _claims_message(chunk, by_id))]
            )
            verdicts.update({v.claim_id: v for v in result.verdicts})
    except Exception as exc:  # noqa: BLE001 - a broken judge must not crash the evaluation
        out["error"] = f"{type(exc).__name__}: {exc}"
        return out

    for i, claim in cited:
        verdict = verdicts.get(i)
        label = verdict.supported.strip().lower() if verdict else ""
        if label not in ("yes", "partial", "no"):
            out["unjudged"] += 1
            continue
        out[label] += 1
        out["judged"] += 1
        if label == "no":
            out["unsupported"].append({"claim": claim["text"], "cites": claim["cites"], "note": verdict.note})
    if out["judged"]:
        out["accuracy_strict"] = out["yes"] / out["judged"]
        out["accuracy_lenient"] = (out["yes"] + out["partial"]) / out["judged"]
    return out


def _clamp(value: int) -> int:
    return max(1, min(5, int(value)))


def score_quality(question: str, report: str, llm=None) -> dict:
    """Relevance / completeness / clarity (1-5) and their mean as `overall`."""
    body = report.split("\n## Sources")[0]
    try:
        structured = (llm or get_judge_llm()).with_structured_output(QualityScores)
        result = invoke_with_retry(
            structured, [("system", QUALITY_PROMPT), ("human", f"Question: {question}\n\nReport:\n{body}")]
        )
    except Exception as exc:  # noqa: BLE001
        return {"error": f"{type(exc).__name__}: {exc}"}
    scores = {k: _clamp(getattr(result, k)) for k in ("relevance", "completeness", "clarity")}
    return {**scores, "overall": mean(scores.values()), "reasoning": result.reasoning, "error": None}
