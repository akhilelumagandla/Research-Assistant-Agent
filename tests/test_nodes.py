import pytest

from app.agent import nodes
from app.agent.state import initial_state
from app.tools.search import SearchError


def test_planner_returns_between_3_and_5_clean_sub_questions():
    out = nodes.planner(initial_state("What is X?"))
    assert 3 <= len(out["sub_questions"]) <= 5
    assert all(q == q.strip() and q for q in out["sub_questions"])


def test_planner_dedupes_and_caps(monkeypatch):
    class Messy:
        def with_structured_output(self, schema):
            class S:
                def invoke(_, m):
                    return schema(sub_questions=["A?", " a? ", "", "B?", "C?", "D?", "E?", "F?"])
            return S()

    monkeypatch.setattr("app.agent.nodes.get_llm", lambda *a, **k: Messy())
    out = nodes.planner(initial_state("q"))
    assert out["sub_questions"] == ["A?", "B?", "C?", "D?", "E?"]


def test_searcher_returns_one_entry_per_sub_question():
    state = initial_state("q") | {"sub_questions": ["one", "two", "three"]}
    out = nodes.searcher(state)
    assert [e["sub_question"] for e in out["search_results"]] == ["one", "two", "three"]
    assert all(e["results"] and e["error"] is None for e in out["search_results"])


def test_searcher_survives_one_failed_search(monkeypatch):
    def flaky(query, max_results=None):
        if query == "bad":
            raise SearchError("boom")
        return [{"title": "t", "url": f"https://example.com/{query}", "content": "c"}]

    monkeypatch.setattr("app.agent.nodes.search_web", flaky)
    state = initial_state("q") | {"sub_questions": ["good", "bad"]}
    out = nodes.searcher(state)
    assert out["search_results"][1]["error"] == "boom"
    assert out["search_results"][0]["results"]


def test_searcher_raises_when_everything_fails(monkeypatch):
    def always_fail(query, max_results=None):
        raise SearchError("down")

    monkeypatch.setattr("app.agent.nodes.search_web", always_fail)
    with pytest.raises(RuntimeError):
        nodes.searcher(initial_state("q") | {"sub_questions": ["a", "b"]})


def test_reader_dedupes_sources_by_url():
    hit = {"title": "t", "url": "https://example.com/same", "content": "c"}
    state = initial_state("q") | {
        "search_results": [
            {"sub_question": "a", "results": [hit], "error": None},
            {"sub_question": "b", "results": [hit], "error": None},
        ]
    }
    out = nodes.reader(state)
    assert len(out["sources"]) == 1 and out["sources"][0]["id"] == 1
