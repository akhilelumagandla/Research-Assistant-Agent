"""Pure scoring helpers for the Day 12 evaluation. No LLM and no network: easy to test."""
import math
import re

_CITATION = re.compile(r"\[(\d+(?:\s*,\s*\d+)*)\]")
_SOURCES_TAIL = re.compile(r"\n#{1,6}\s*(?:sources|references)\b.*\Z", re.IGNORECASE | re.DOTALL)
_BULLET = re.compile(r"^\s*(?:[-*+]|\d+\.)\s+")
_SENTENCE_END = re.compile(r"(?<=[.!?])\s+(?=[A-Z])")
MIN_CLAIM_WORDS = 4  # shorter sentences are headings, transitions or fragments, not claims


def extract_claims(report: str) -> list[dict]:
    """Split a report into sentence-level claims: [{"text": str, "cites": [source ids]}].

    Headings, table rows and the generated Sources list are skipped. `text` has the [n] markers
    removed, `cites` lists the source numbers the sentence cited (empty = uncited claim).
    """
    body = _SOURCES_TAIL.sub("", report.strip())
    claims = []
    for line in body.splitlines():
        line = line.strip()
        if not line or line.startswith(("#", "|")):
            continue
        line = _BULLET.sub("", line).replace("**", "")
        for sentence in _SENTENCE_END.split(line):
            cites = sorted({int(n) for m in _CITATION.finditer(sentence) for n in re.findall(r"\d+", m.group(1))})
            text = re.sub(r"\s+", " ", _CITATION.sub("", sentence)).strip()
            text = re.sub(r"\s+([.,;:!?])", r"\1", text)
            if len(text.split()) >= MIN_CLAIM_WORDS:
                claims.append({"text": text, "cites": cites})
    return claims


def citation_coverage(claims: list[dict]) -> float | None:
    """Share of claims that carry at least one citation (None when the report has no claims)."""
    if not claims:
        return None
    return sum(1 for c in claims if c["cites"]) / len(claims)


def percentile(values: list[float], q: float) -> float | None:
    """The q-th percentile (0-100) with linear interpolation; None for an empty list."""
    if not values:
        return None
    ordered = sorted(values)
    pos = (len(ordered) - 1) * q / 100
    low, high = math.floor(pos), math.ceil(pos)
    if low == high:
        return ordered[low]
    return ordered[low] + (ordered[high] - ordered[low]) * (pos - low)


def mean(values) -> float | None:
    vals = [v for v in values if v is not None]
    return sum(vals) / len(vals) if vals else None


def usage_totals(usage: dict) -> tuple[int, int]:
    """(input_tokens, output_tokens) summed over a LangChain usage_metadata dict {model: {...}}."""
    tokens_in = sum(int(m.get("input_tokens", 0) or 0) for m in usage.values())
    tokens_out = sum(int(m.get("output_tokens", 0) or 0) for m in usage.values())
    return tokens_in, tokens_out


def llm_cost(tokens_in: int, tokens_out: int, price_in_per_m: float, price_out_per_m: float) -> float | None:
    """USD cost of the tokens, or None when no prices are configured (so we never invent a number)."""
    if not (price_in_per_m or price_out_per_m):
        return None
    return tokens_in / 1_000_000 * price_in_per_m + tokens_out / 1_000_000 * price_out_per_m
