"""Day 12 tests: the evaluation harness (evals/). Offline, on the fakes from conftest.py."""
import json
import re

import pytest

from app.agent.graph import build_graph
from evals import judge, run_eval
from evals.metrics import citation_coverage, extract_claims, llm_cost, percentile, usage_totals
from evals.report import compare_markdown, summarize, to_markdown

REPORT = (
    "# Title\n\nBoosting trains learners one after another [1]. Bagging trains them in parallel [2][3]. "
    "This sentence has no citation at all.\n\n## Details\n\n- Random forests average many deep trees [3].\n"
    "- Short one.\n\n## Sources\n\n- [1] [A](https://a)\n"
)


# ------------------------------------------------------------------ metrics
def test_extract_claims_splits_sentences_and_reads_citations():
    claims = extract_claims(REPORT)
    assert [c["cites"] for c in claims] == [[1], [2, 3], [], [3]]
    assert claims[0]["text"] == "Boosting trains learners one after another."
    assert all("[" not in c["text"] for c in claims)  # headings, sources list and short bullets are skipped


def test_citation_coverage():
    assert citation_coverage(extract_claims(REPORT)) == 0.75
    assert citation_coverage([]) is None


def test_percentile_interpolates():
    assert percentile([1, 2, 3, 4], 50) == 2.5
    assert percentile([10], 95) == 10 and percentile([], 50) is None


def test_cost_is_unknown_without_prices_and_exact_with_them():
    assert llm_cost(1000, 1000, 0, 0) is None
    assert llm_cost(2_000_000, 500_000, 0.1, 0.4) == pytest.approx(0.4)
    assert usage_totals({"m": {"input_tokens": 3, "output_tokens": 4}, "n": {"input_tokens": 1}}) == (4, 4)


# ------------------------------------------------------------------- judges
class FakeJudge:
    """Odd claim numbers are 'yes', even ones 'no'. Quality scores are out of range on purpose."""

    def with_structured_output(self, schema):
        class S:
            def invoke(_, messages):
                if schema is judge.ClaimChecks:
                    ids = [int(n) for n in re.findall(r"^C(\d+) ", messages[1][1], re.M)]
                    return judge.ClaimChecks(
                        verdicts=[judge.ClaimVerdict(claim_id=i, supported="yes" if i % 2 else "no", note="n") for i in ids]
                    )
                return judge.QualityScores(relevance=5, completeness=4, clarity=9, reasoning="ok")

        return S()


SOURCES = [{"id": i, "url": f"https://e.com/{i}", "title": f"T{i}", "passages": [f"text {i}"]} for i in (1, 2, 3)]


def test_check_citations_counts_verdicts():
    out = judge.check_citations(REPORT, SOURCES, llm=FakeJudge())
    # cited claims are numbers 1, 2 and 4 of the report: yes, no, no
    assert (out["cited_claims"], out["judged"], out["yes"], out["no"]) == (3, 3, 1, 2)
    assert out["accuracy_strict"] == pytest.approx(1 / 3) and out["coverage"] == 0.75
    assert len(out["unsupported"]) == 2 and out["error"] is None


def test_check_citations_survives_a_broken_judge():
    class Broken:
        def with_structured_output(self, schema):
            raise ValueError("bad key")

    out = judge.check_citations(REPORT, SOURCES, llm=Broken())
    assert out["error"].startswith("ValueError") and out["accuracy_strict"] is None


def test_report_without_citations_has_nothing_to_judge():
    out = judge.check_citations("# T\n\nA sentence with enough words in it.", SOURCES, llm=FakeJudge())
    assert out["cited_claims"] == 0 and out["accuracy_strict"] is None and out["coverage"] == 0.0


def test_quality_scores_are_clamped_and_averaged():
    q = judge.score_quality("q?", REPORT, llm=FakeJudge())
    assert q["clarity"] == 5 and q["overall"] == pytest.approx((5 + 4 + 5) / 3)


# ------------------------------------------------------------------- runner
ITEM = {"id": 1, "type": "factual", "question": "What is X?"}


def test_run_question_measures_a_run():
    result = run_eval.run_question(build_graph(), ITEM)
    assert result["ok"] and result["revision_count"] == 2 and len(result["sources"]) == 3
    assert result["latency_seconds"] >= 0 and result["searches"] == 3
    assert {"recall", "planner", "searcher", "reader", "writer", "critic"} <= set(result["node_seconds"])
    assert result["cost_usd"] is None  # no prices configured
    assert "passages" in result["sources"][0]  # kept so the report can be re-graded later


def test_run_question_turns_a_failure_into_a_result(monkeypatch):
    def boom(query, max_results=None):
        raise RuntimeError("search down")

    monkeypatch.setattr("app.agent.nodes.search_web", boom)
    result = run_eval.run_question(build_graph(), ITEM)
    assert result["ok"] is False and "RuntimeError" in result["error"]


def test_load_questions_filters():
    all_q = run_eval.load_questions()
    assert 20 <= len(all_q) <= 30 and len({q["id"] for q in all_q}) == len(all_q)
    assert {q["type"] for q in all_q} == {"factual", "comparative", "recent"}
    assert [q["id"] for q in run_eval.load_questions(ids={2, 4})] == [2, 4]
    assert all(q["type"] == "recent" for q in run_eval.load_questions(types={"recent"}))
    assert len(run_eval.load_questions(limit=3)) == 3


def test_main_runs_grades_resumes_and_rescores(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(run_eval, "RUNS_DIR", tmp_path)
    monkeypatch.setattr(judge, "get_judge_llm", lambda: FakeJudge())
    assert run_eval.main(["--limit", "2", "--label", "t"]) == 0
    (run_dir,) = tmp_path.iterdir()
    assert run_dir.name.endswith("-t")
    results = run_eval.load_results(run_dir)
    assert [r["id"] for r in results] == [1, 2] and results[0]["quality"]["overall"] > 0
    summary = json.loads((run_dir / "summary.json").read_text())
    assert summary["succeeded"] == 2 and summary["citations"]["accuracy_strict"] == 1.0

    # resuming skips the finished questions and only runs the new one
    assert run_eval.main(["--limit", "3", "--resume", str(run_dir)]) == 0
    assert [r["id"] for r in run_eval.load_results(run_dir)] == [1, 2, 3]

    assert run_eval.rescore(run_dir) == 0
    assert run_eval.main(["--compare", str(run_dir), str(run_dir)]) == 0
    assert "Citation accuracy" in capsys.readouterr().out


def test_no_judge_leaves_results_ungraded(tmp_path, monkeypatch):
    monkeypatch.setattr(run_eval, "RUNS_DIR", tmp_path)
    assert run_eval.main(["--limit", "1", "--no-judge"]) == 0
    (run_dir,) = tmp_path.iterdir()
    (result,) = run_eval.load_results(run_dir)
    assert "citations" not in result
    assert summarize([result])["citations"]["accuracy_strict"] is None


# ------------------------------------------------------------------- report
def test_summary_and_markdown_handle_failures_and_missing_data():
    good = {
        "id": 1, "type": "factual", "ok": True, "latency_seconds": 50.0, "revision_count": 2, "sources": [1, 2],
        "input_tokens": 100, "output_tokens": 50, "searches": 3, "cost_usd": 0.02,
        "citations": {"judged": 4, "yes": 3, "partial": 1, "no": 0, "accuracy_strict": 0.75, "coverage": 0.9, "error": None},
        "quality": {"relevance": 5, "completeness": 4, "clarity": 4, "overall": 13 / 3, "error": None},
    }
    bad = {"id": 2, "type": "recent", "ok": False, "error": "boom"}
    s = summarize([good, bad])
    assert s["success_rate"] == 0.5 and s["citations"]["accuracy_strict"] == 0.75
    assert s["citations"]["accuracy_lenient"] == 1.0 and s["cost"]["mean_usd"] == 0.02
    assert s["failures"] == [{"id": 2, "error": "boom"}]
    md = to_markdown(s, {"label": "x", "agent_model": "m", "judge_model": "j", "max_revisions": 2})
    assert "75.0%" in md and "#2: boom" in md
    assert "Citation accuracy (strict)" in compare_markdown(s, s, "a", "b")


def test_empty_summary_does_not_crash():
    assert "n/a" in to_markdown(summarize([]))
