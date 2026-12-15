"""Turn per-question results into summary numbers and Markdown (Day 12)."""
from .metrics import mean, percentile


def _micro(cits: list[dict], key: str) -> float | None:
    """Accuracy pooled over all judged claims of all reports ('yes' share, or 'yes'+'partial' share)."""
    judged = sum(c["judged"] for c in cits)
    if not judged:
        return None
    good = sum(c["yes"] + (c["partial"] if key == "lenient" else 0) for c in cits)
    return good / judged


def _citation_stats(ok: list[dict]) -> dict:
    cits = [r["citations"] for r in ok if r.get("citations") and not r["citations"].get("error")]
    graded = [c for c in cits if c.get("judged")]
    per_report = [c["accuracy_strict"] for c in graded]
    return {
        "reports_judged": len(graded),
        "claims_judged": sum(c["judged"] for c in graded),
        "accuracy_strict": _micro(graded, "strict"),
        "accuracy_lenient": _micro(graded, "lenient"),
        "accuracy_strict_macro": mean(per_report),
        "reports_at_least_80": (sum(1 for a in per_report if a >= 0.8) / len(per_report)) if per_report else None,
        "coverage": mean(c["coverage"] for c in cits),
    }


def _quality_stats(ok: list[dict]) -> dict:
    quals = [r["quality"] for r in ok if r.get("quality") and not r["quality"].get("error")]
    return {k: mean(q[k] for q in quals) for k in ("relevance", "completeness", "clarity", "overall")}


def summarize(results: list[dict]) -> dict:
    ok = [r for r in results if r.get("ok")]
    latencies = [r["latency_seconds"] for r in ok]
    costs = [r["cost_usd"] for r in ok if r.get("cost_usd") is not None]
    by_type = {}
    for kind in sorted({r["type"] for r in results}):
        rows = [r for r in ok if r["type"] == kind]
        by_type[kind] = {
            "n": sum(1 for r in results if r["type"] == kind),
            "succeeded": len(rows),
            "citation_accuracy": _citation_stats(rows)["accuracy_strict"],
            "quality": _quality_stats(rows)["overall"],
            "latency_mean": mean(r["latency_seconds"] for r in rows),
        }
    return {
        "questions": len(results),
        "succeeded": len(ok),
        "success_rate": len(ok) / len(results) if results else None,
        "latency": {
            "mean": mean(latencies),
            "p50": percentile(latencies, 50),
            "p95": percentile(latencies, 95),
            "max": max(latencies) if latencies else None,
            "under_120s": (sum(1 for x in latencies if x < 120) / len(latencies)) if latencies else None,
        },
        "cost": {
            "mean_usd": mean(costs),
            "total_usd": sum(costs) if costs else None,
            "mean_input_tokens": mean(r.get("input_tokens") for r in ok),
            "mean_output_tokens": mean(r.get("output_tokens") for r in ok),
            "mean_searches": mean(r.get("searches") for r in ok),
        },
        "agent": {
            "mean_critic_rounds": mean(r["revision_count"] for r in ok),
            "share_rewritten": (sum(1 for r in ok if r["revision_count"] > 1) / len(ok)) if ok else None,
            "mean_sources": mean(len(r.get("sources", [])) for r in ok),
        },
        "citations": _citation_stats(ok),
        "quality": _quality_stats(ok),
        "by_type": by_type,
        "failures": [{"id": r["id"], "error": r.get("error")} for r in results if not r.get("ok")],
    }


def _pct(x):
    return "n/a" if x is None else f"{x * 100:.1f}%"


def _num(x, digits=1, unit=""):
    return "n/a" if x is None else f"{x:.{digits}f}{unit}"


def _usd(x):
    return "n/a (set EVAL_PRICE_INPUT_PER_M / EVAL_PRICE_OUTPUT_PER_M)" if x is None else f"${x:.4f}"


def to_markdown(s: dict, meta: dict | None = None) -> str:
    meta = meta or {}
    c, q, lat, cost, ag = s["citations"], s["quality"], s["latency"], s["cost"], s["agent"]
    lines = [f"# Evaluation: {meta.get('label') or 'run'}", ""]
    if meta:
        lines += [
            f"Agent model `{meta.get('agent_model')}`, judge `{meta.get('judge_model')}`, "
            f"max critic revisions {meta.get('max_revisions')}, LangSmith tracing {'on' if meta.get('tracing') else 'off'}.",
            "",
        ]
    lines += [
        "| Metric | Value |",
        "|---|---|",
        f"| Questions answered | {s['succeeded']} / {s['questions']} ({_pct(s['success_rate'])}) |",
        f"| **Citation accuracy** (claims fully supported by their cited source) | **{_pct(c['accuracy_strict'])}** over {c['claims_judged']} claims in {c['reports_judged']} reports |",
        f"| Citation accuracy, lenient (fully or partly supported) | {_pct(c['accuracy_lenient'])} |",
        f"| Reports with at least 80% accurate citations | {_pct(c['reports_at_least_80'])} |",
        f"| Citation coverage (claims that carry a citation) | {_pct(c['coverage'])} |",
        f"| **Answer quality** (1-5, mean of relevance / completeness / clarity) | **{_num(q['overall'], 2)}** (relevance {_num(q['relevance'], 2)}, completeness {_num(q['completeness'], 2)}, clarity {_num(q['clarity'], 2)}) |",
        f"| **Latency** median / p95 / max | **{_num(lat['p50'], 0, 's')}** / {_num(lat['p95'], 0, 's')} / {_num(lat['max'], 0, 's')} (mean {_num(lat['mean'], 0, 's')}) |",
        f"| Reports finished in under 2 minutes | {_pct(lat['under_120s'])} |",
        f"| **Cost per report** | **{_usd(cost['mean_usd'])}** (total {_usd(cost['total_usd'])}) |",
        f"| Tokens per report (in / out) | {_num(cost['mean_input_tokens'], 0)} / {_num(cost['mean_output_tokens'], 0)} |",
        f"| Web searches per report | {_num(cost['mean_searches'], 1)} |",
        f"| Critic rounds per report | {_num(ag['mean_critic_rounds'], 2)} (rewritten after the critic: {_pct(ag['share_rewritten'])}) |",
        f"| Sources per report | {_num(ag['mean_sources'], 1)} |",
        "",
        "## By question type",
        "",
        "| Type | Questions | Citation accuracy | Quality (1-5) | Mean latency |",
        "|---|---|---|---|---|",
    ]
    for kind, t in s["by_type"].items():
        lines.append(
            f"| {kind} | {t['succeeded']} / {t['n']} | {_pct(t['citation_accuracy'])} | {_num(t['quality'], 2)} | {_num(t['latency_mean'], 0, 's')} |"
        )
    if s["failures"]:
        lines += ["", "## Failed questions", ""]
        lines += [f"- #{f['id']}: {f['error']}" for f in s["failures"]]
    return "\n".join(lines) + "\n"


def compare_markdown(a: dict, b: dict, name_a: str, name_b: str) -> str:
    rows = [
        ("Questions answered", _pct(a["success_rate"]), _pct(b["success_rate"])),
        ("Citation accuracy (strict)", _pct(a["citations"]["accuracy_strict"]), _pct(b["citations"]["accuracy_strict"])),
        ("Citation accuracy (lenient)", _pct(a["citations"]["accuracy_lenient"]), _pct(b["citations"]["accuracy_lenient"])),
        ("Citation coverage", _pct(a["citations"]["coverage"]), _pct(b["citations"]["coverage"])),
        ("Answer quality (1-5)", _num(a["quality"]["overall"], 2), _num(b["quality"]["overall"], 2)),
        ("Latency median", _num(a["latency"]["p50"], 0, "s"), _num(b["latency"]["p50"], 0, "s")),
        ("Cost per report", _usd(a["cost"]["mean_usd"]), _usd(b["cost"]["mean_usd"])),
        ("Critic rounds", _num(a["agent"]["mean_critic_rounds"], 2), _num(b["agent"]["mean_critic_rounds"], 2)),
    ]
    lines = [f"| Metric | {name_a} | {name_b} |", "|---|---|---|"]
    lines += [f"| {label} | {x} | {y} |" for label, x, y in rows]
    return "\n".join(lines) + "\n"
