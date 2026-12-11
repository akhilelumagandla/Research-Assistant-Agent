from types import SimpleNamespace

from app.agent.graph import build_graph
from app.agent.nodes import Critique
from app.agent.state import initial_state


def test_graph_runs_and_revision_loop_stops():
    result = build_graph().invoke(initial_state("test question"))
    assert result["draft"]
    assert len(result["sources"]) == 3
    assert result["revision_count"] == 2  # loop ran twice, then stopped at the cap


def test_graph_stops_early_when_critic_passes(monkeypatch):
    class LLM:
        def with_structured_output(self, schema):
            class S:
                def invoke(_, messages):
                    if schema is Critique:
                        return Critique(verdict="PASS", unsupported_claims=[], feedback="all good")
                    return schema(sub_questions=["a?", "b?", "c?"])
            return S()

        def invoke(self, messages):
            return SimpleNamespace(content="# Report\n\nClaim [1].")

    monkeypatch.setattr("app.agent.nodes.get_llm", lambda *a, **k: LLM())
    result = build_graph().invoke(initial_state("q"))
    assert result["revision_count"] == 1  # critic passed in the first round, no rewrite
    assert result["needs_revision"] is False


def test_graph_rewrites_once_then_accepts(monkeypatch):
    verdicts = iter(["REVISE", "PASS"])
    drafts = []

    class LLM:
        def with_structured_output(self, schema):
            class S:
                def invoke(_, messages):
                    if schema is Critique:
                        v = next(verdicts)
                        claims = ["claim X unsupported"] if v == "REVISE" else []
                        return Critique(verdict=v, unsupported_claims=claims, feedback="Fix claim X.")
                    return schema(sub_questions=["a?", "b?", "c?"])
            return S()

        def invoke(self, messages):
            drafts.append(messages[1][1])
            return SimpleNamespace(content="# Report\n\nClaim [1].")

    monkeypatch.setattr("app.agent.nodes.get_llm", lambda *a, **k: LLM())
    result = build_graph().invoke(initial_state("q"))
    assert result["revision_count"] == 2 and len(drafts) == 2
    assert "Fix claim X." in drafts[1]  # the second writer call saw the critic's feedback


def test_initial_state_is_clean():
    s = initial_state("q")
    assert s["question"] == "q" and s["revision_count"] == 0 and s["draft"] == ""
