"""Run the agent on the evaluation questions and measure it (Day 12).

    python -m evals.run_eval                          # all questions, with the LLM judges
    python -m evals.run_eval --limit 3 --delay 10     # a small, slow smoke run (free-tier friendly)
    python -m evals.run_eval --ids 1,4,7 --no-judge   # only generate reports, grade later
    python -m evals.run_eval --resume evals/runs/<id> # continue a run that stopped (quota, Ctrl+C)
    python -m evals.run_eval --rescore evals/runs/<id>   # re-grade saved reports, no new agent runs
    python -m evals.run_eval --max-revisions 0 --label no-critic   # baseline: the first draft is final
    python -m evals.run_eval --compare evals/runs/A evals/runs/B   # side-by-side table

For each question the agent graph runs in-process (no API, no checkpointer, no long-term memory, so
every question is independent). Measured per question: wall-clock latency (and per node), LLM tokens
(and cost when EVAL_PRICE_* are set), search count, critic rounds, then the judges grade citation
accuracy and answer quality. Everything lands in evals/runs/<timestamp>[-label]/:
    results.jsonl  one line per question (report, sources and passages included, so it can be re-graded)
    meta.json      settings of the run
    summary.json / summary.md   the numbers
With LANGSMITH_TRACING=true and LANGSMITH_API_KEY in .env, every run is traced in LangSmith
(run name eval-q<id>, tags "eval" and the question type).
"""
import argparse
import json
import os
import sys
import time
from datetime import datetime
from pathlib import Path

from app.agent.graph import build_graph
from app.agent.state import initial_state
from app.config import settings
from app.tools.mcp_client import call_summary, get_client

from . import judge
from .metrics import llm_cost, usage_totals
from .report import compare_markdown, summarize, to_markdown

try:  # langchain-core >= 0.3.49
    from langchain_core.callbacks import UsageMetadataCallbackHandler
except ImportError:  # pragma: no cover
    UsageMetadataCallbackHandler = None

EVALS_DIR = Path(__file__).resolve().parent
QUESTIONS_PATH = EVALS_DIR / "questions.json"
RUNS_DIR = EVALS_DIR / "runs"


# ------------------------------------------------------------------ questions
def load_questions(path: Path = QUESTIONS_PATH, ids=None, types=None, limit=None) -> list[dict]:
    items = json.loads(Path(path).read_text(encoding="utf-8"))
    if ids:
        items = [q for q in items if q["id"] in ids]
    if types:
        items = [q for q in items if q["type"] in types]
    return items[:limit] if limit else items


# ------------------------------------------------------------------ one question
def run_question(graph, item: dict) -> dict:
    """Run the agent on one question and measure it. Never raises: a failure becomes ok=False."""
    handler = UsageMetadataCallbackHandler() if UsageMetadataCallbackHandler else None
    config = {
        "run_name": f"eval-q{item['id']}",
        "tags": ["eval", item["type"]],
        "metadata": {"eval_question_id": item["id"], "eval_type": item["type"]},
    }
    if handler:
        config["callbacks"] = [handler]

    state = dict(initial_state(item["question"]))
    tools_before = call_summary()
    node_seconds: dict[str, float] = {}
    error = None
    started = last = time.perf_counter()
    try:
        for step in graph.stream(dict(state), config, stream_mode="updates"):
            now = time.perf_counter()
            for node, update in step.items():
                state.update(update)
                node_seconds[node] = node_seconds.get(node, 0.0) + (now - last)
            last = now
    except Exception as exc:  # noqa: BLE001 - one bad question must not stop the evaluation
        error = f"{type(exc).__name__}: {exc}"
    latency = time.perf_counter() - started

    usage = dict(handler.usage_metadata) if handler else {}
    tokens_in, tokens_out = usage_totals(usage)
    searches = len(state["search_results"])
    llm_usd = llm_cost(tokens_in, tokens_out, settings.eval_price_input_per_m, settings.eval_price_output_per_m)
    tools_after = call_summary()
    ok = error is None and bool(state["draft"])
    return {
        "id": item["id"],
        "type": item["type"],
        "question": item["question"],
        "ok": ok,
        "error": error if error else (None if ok else "The run ended without a report"),
        "latency_seconds": round(latency, 2),
        "node_seconds": {k: round(v, 2) for k, v in node_seconds.items()},
        "revision_count": state["revision_count"],
        "searches": searches,
        "tool_calls": {k: v - tools_before.get(k, 0) for k, v in tools_after.items() if v - tools_before.get(k, 0)},
        "input_tokens": tokens_in,
        "output_tokens": tokens_out,
        "cost_usd": None if llm_usd is None else round(llm_usd + searches * settings.eval_tavily_cost_per_search, 5),
        "report": state["draft"],
        "sources": state["sources"],
    }


def score_result(result: dict) -> dict:
    """Add the judges' verdicts to a successful result (in place)."""
    if result["ok"]:
        result["citations"] = judge.check_citations(result["report"], result["sources"])
        result["quality"] = judge.score_quality(result["question"], result["report"])
    return result


# ------------------------------------------------------------------ files
def load_results(run_dir: Path) -> list[dict]:
    path = Path(run_dir) / "results.jsonl"
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def append_result(run_dir: Path, result: dict) -> None:
    with open(Path(run_dir) / "results.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(result, ensure_ascii=False) + "\n")


def save_results(run_dir: Path, results: list[dict]) -> None:
    text = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in results)
    (Path(run_dir) / "results.jsonl").write_text(text, encoding="utf-8")


def load_meta(run_dir: Path) -> dict:
    path = Path(run_dir) / "meta.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def write_meta(run_dir: Path, args, n_questions: int) -> None:
    path = Path(run_dir) / "meta.json"
    if path.exists():  # a resumed run keeps its original settings
        return
    tracing = os.environ.get("LANGSMITH_TRACING", "").lower() == "true"
    meta = {
        "label": args.label or "default",
        "started": datetime.now().isoformat(timespec="seconds"),
        "agent_model": settings.llm_model,
        "judge_model": settings.judge_model or settings.llm_model,
        "max_revisions": settings.max_revisions,
        "questions": n_questions,
        "price_input_per_m": settings.eval_price_input_per_m,
        "price_output_per_m": settings.eval_price_output_per_m,
        "tavily_cost_per_search": settings.eval_tavily_cost_per_search,
        "tracing": tracing,
    }
    path.write_text(json.dumps(meta, indent=2), encoding="utf-8")


def finish(run_dir: Path, results: list[dict]) -> None:
    summary = summarize(results)
    (Path(run_dir) / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    markdown = to_markdown(summary, load_meta(run_dir))
    (Path(run_dir) / "summary.md").write_text(markdown, encoding="utf-8")
    print("\n" + markdown)
    print(f"Saved in {run_dir}")


def _close_mcp() -> None:
    try:
        get_client().close()  # stops the MCP server subprocess (harmless if it never started)
    except Exception:  # noqa: BLE001
        pass


# ------------------------------------------------------------------ commands
def rescore(run_dir: Path) -> int:
    results = load_results(run_dir)
    if not results:
        print(f"No results found in {run_dir}")
        return 1
    for n, result in enumerate(results, 1):
        print(f"[{n}/{len(results)}] grading #{result['id']}")
        result.pop("citations", None)
        result.pop("quality", None)
        score_result(result)
        save_results(run_dir, results)  # keep progress if the quota runs out half-way
    finish(run_dir, results)
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Evaluate the research agent.")
    p.add_argument("--questions", default=str(QUESTIONS_PATH), help="path of the questions JSON")
    p.add_argument("--ids", help="comma separated question ids, e.g. 1,4,7")
    p.add_argument("--types", help="comma separated types: factual,comparative,recent")
    p.add_argument("--limit", type=int, help="only the first N questions (after filtering)")
    p.add_argument("--label", help="name of this run (used in the folder name and the report)")
    p.add_argument("--delay", type=float, default=0.0, help="seconds to wait between questions (rate limits)")
    p.add_argument("--max-revisions", type=int, help="override MAX_REVISIONS (0 = no rewrite: the first draft is final)")
    p.add_argument("--no-judge", action="store_true", help="do not grade now (use --rescore later)")
    p.add_argument("--resume", metavar="RUN_DIR", help="continue a run: finished questions are skipped")
    p.add_argument("--rescore", metavar="RUN_DIR", help="re-grade the saved reports of a run")
    p.add_argument("--compare", nargs=2, metavar=("RUN_A", "RUN_B"), help="print a comparison of two runs")
    return p


def main(argv=None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")  # Windows consoles default to cp1252
    args = build_parser().parse_args(argv)

    if args.compare:
        a, b = (Path(x) for x in args.compare)
        sa, sb = summarize(load_results(a)), summarize(load_results(b))
        print(compare_markdown(sa, sb, load_meta(a).get("label", a.name), load_meta(b).get("label", b.name)))
        return 0
    if args.rescore:
        return rescore(Path(args.rescore))

    ids = {int(x) for x in args.ids.split(",")} if args.ids else None
    types = set(args.types.split(",")) if args.types else None
    questions = load_questions(Path(args.questions), ids, types, args.limit)
    if not questions:
        print("No questions selected.")
        return 1
    if args.max_revisions is not None:
        settings.max_revisions = args.max_revisions

    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    run_dir = Path(args.resume) if args.resume else RUNS_DIR / (stamp + (f"-{args.label}" if args.label else ""))
    run_dir.mkdir(parents=True, exist_ok=True)
    write_meta(run_dir, args, len(questions))
    results = load_results(run_dir)
    done = {r["id"] for r in results}

    graph = build_graph()  # no checkpointer, no user: independent runs without long-term memory
    code = 0
    try:
        for n, item in enumerate(questions, 1):
            if item["id"] in done:
                print(f"[{n}/{len(questions)}] #{item['id']} already done, skipping")
                continue
            print(f"[{n}/{len(questions)}] #{item['id']} ({item['type']}) {item['question']}")
            result = run_question(graph, item)
            if not args.no_judge:
                score_result(result)
            append_result(run_dir, result)
            results.append(result)
            acc = (result.get("citations") or {}).get("accuracy_strict")
            print(
                f"    {'ok' if result['ok'] else 'FAILED: ' + str(result['error'])} | {result['latency_seconds']}s | "
                f"{result['revision_count']} critic rounds | citation accuracy "
                f"{'n/a' if acc is None else f'{acc:.0%}'}"
            )
            if args.delay and n < len(questions):
                time.sleep(args.delay)
    except KeyboardInterrupt:
        print(f"\nStopped. Continue with: python -m evals.run_eval --resume {run_dir}")
        code = 130
    finally:
        _close_mcp()
    finish(run_dir, results)
    return code


if __name__ == "__main__":
    sys.exit(main())
