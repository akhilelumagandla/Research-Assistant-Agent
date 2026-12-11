import pytest

from app.agent import nodes
from app.agent.retry import invoke_with_retry
from app.agent.state import initial_state
from app.tools.fetch import FetchError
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


# ----------------------------------------------------------------- reader
def _entry(sub_question, *urls):
    hits = [{"title": f"title {u}", "url": f"https://example.com/{u}", "content": f"snippet {u}"} for u in urls]
    return {"sub_question": sub_question, "results": hits, "error": None}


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


def test_reader_numbers_sources_and_uses_page_text():
    state = initial_state("q") | {"search_results": [_entry("a", "p1", "p2"), _entry("b", "p3")]}
    out = nodes.reader(state)
    assert [s["id"] for s in out["sources"]] == [1, 2, 3]
    assert all("Full page text" in s["passages"][0] for s in out["sources"])


def test_reader_falls_back_to_snippet_when_fetch_fails(monkeypatch):
    def broken(url):
        raise FetchError("blocked")

    monkeypatch.setattr("app.agent.nodes.fetch_page", broken)
    out = nodes.reader(initial_state("q") | {"search_results": [_entry("a", "p1")]})
    assert out["sources"][0]["passages"] == ["snippet p1"]


def test_reader_skips_hits_with_no_text_at_all(monkeypatch):
    def broken(url):
        raise FetchError("blocked")

    monkeypatch.setattr("app.agent.nodes.fetch_page", broken)
    empty = {"title": "t", "url": "https://example.com/empty", "content": ""}
    good = {"title": "g", "url": "https://example.com/good", "content": "snippet"}
    state = initial_state("q") | {"search_results": [{"sub_question": "a", "results": [empty, good], "error": None}]}
    out = nodes.reader(state)
    assert [s["url"] for s in out["sources"]] == ["https://example.com/good"]
    assert out["sources"][0]["id"] == 1


def test_reader_raises_when_nothing_is_readable(monkeypatch):
    def broken(url):
        raise FetchError("blocked")

    monkeypatch.setattr("app.agent.nodes.fetch_page", broken)
    empty = {"title": "t", "url": "https://example.com/empty", "content": ""}
    state = initial_state("q") | {"search_results": [{"sub_question": "a", "results": [empty], "error": None}]}
    with pytest.raises(RuntimeError):
        nodes.reader(state)


def test_reader_caps_sources_and_spreads_them_across_sub_questions(monkeypatch):
    monkeypatch.setattr(nodes.settings, "max_sources", 2)
    state = initial_state("q") | {
        "search_results": [_entry("a", "a1", "a2"), _entry("b", "b1", "b2")]
    }
    urls = [s["url"] for s in nodes.reader(state)["sources"]]
    assert urls == ["https://example.com/a1", "https://example.com/b1"]


def test_reader_keeps_the_most_relevant_passages(monkeypatch):
    page = "Cats are small.\nBoosting combines weak learners sequentially.\nThe weather is nice."
    monkeypatch.setattr("app.agent.nodes.fetch_page", lambda url: page)
    monkeypatch.setattr(nodes.settings, "passage_chars", 50)
    monkeypatch.setattr(nodes.settings, "passages_per_source", 1)
    state = initial_state("q") | {"search_results": [_entry("how does boosting combine learners", "p1")]}
    assert nodes.reader(state)["sources"][0]["passages"] == ["Boosting combines weak learners sequentially."]


# ----------------------------------------------------------------- writer
def _sources(n):
    return [
        {"id": i, "url": f"https://example.com/{i}", "title": f"Title {i}", "passages": [f"text {i}"]}
        for i in range(1, n + 1)
    ]


def test_writer_strips_invalid_citations_and_appends_sources():
    out = nodes.writer(initial_state("q") | {"sources": _sources(3)})
    draft = out["draft"]
    assert "[1][2]" in draft and "[3]" in draft
    assert "99" not in draft.split("## Sources")[0]
    assert "## Sources" in draft
    assert "- [1] [Title 1](https://example.com/1)" in draft


def test_writer_replaces_a_sources_section_written_by_the_llm(monkeypatch):
    class Chatty:
        def invoke(self, messages):
            from types import SimpleNamespace
            return SimpleNamespace(content="# R\n\nClaim [1].\n\n## References\n[1] made-up: https://evil.example")

    monkeypatch.setattr("app.agent.nodes.get_llm", lambda *a, **k: Chatty())
    draft = nodes.writer(initial_state("q") | {"sources": _sources(1)})["draft"]
    assert "evil.example" not in draft and "https://example.com/1" in draft


def test_writer_handles_list_content_from_gemini(monkeypatch):
    class Parts:
        def invoke(self, messages):
            from types import SimpleNamespace
            return SimpleNamespace(content=[{"type": "text", "text": "# R\n\nClaim [1]."}])

    monkeypatch.setattr("app.agent.nodes.get_llm", lambda *a, **k: Parts())
    assert "Claim [1]." in nodes.writer(initial_state("q") | {"sources": _sources(1)})["draft"]


def test_writer_passes_critique_and_previous_draft_on_revision(monkeypatch):
    seen = {}

    class Spy:
        def invoke(self, messages):
            from types import SimpleNamespace
            seen["human"] = messages[1][1]
            return SimpleNamespace(content="# R\n\nClaim [1].")

    monkeypatch.setattr("app.agent.nodes.get_llm", lambda *a, **k: Spy())
    state = initial_state("q") | {"sources": _sources(1), "draft": "OLD DRAFT", "critique": "fix claim 2"}
    nodes.writer(state)
    assert "OLD DRAFT" in seen["human"] and "fix claim 2" in seen["human"]


def test_writer_raises_without_sources():
    with pytest.raises(RuntimeError):
        nodes.writer(initial_state("q"))


# ----------------------------------------------------------------- critic
def _drafted(**extra):
    return initial_state("q") | {"draft": "Claim A [1].", "sources": _sources(1)} | extra


def _fake_critic(monkeypatch, **fields):
    class LLM:
        def with_structured_output(self, schema):
            class S:
                def invoke(_, m):
                    return nodes.Critique(**fields)
            return S()

    monkeypatch.setattr("app.agent.nodes.get_llm", lambda *a, **k: LLM())


def test_critic_revise_sets_flag_counts_round_and_builds_feedback():
    out = nodes.critic(_drafted())
    assert out["needs_revision"] is True and out["revision_count"] == 1
    assert "Fix claim X." in out["critique"] and "claim X is not supported" in out["critique"]


def test_critic_counts_rounds_cumulatively():
    assert nodes.critic(_drafted(revision_count=1))["revision_count"] == 2


def test_critic_pass_clears_the_revision_flag(monkeypatch):
    _fake_critic(monkeypatch, verdict="PASS", unsupported_claims=[], feedback="all good")
    out = nodes.critic(_drafted())
    assert out["needs_revision"] is False and out["critique"] == ""


def test_critic_ignores_revise_without_a_concrete_issue(monkeypatch):
    _fake_critic(monkeypatch, verdict="REVISE", unsupported_claims=["  "], feedback="make it nicer")
    assert nodes.critic(_drafted())["needs_revision"] is False


def test_critic_failure_keeps_the_draft(monkeypatch):
    class Broken:
        def with_structured_output(self, schema):
            class S:
                def invoke(_, m):
                    raise ValueError("bad schema output")
            return S()

    monkeypatch.setattr("app.agent.nodes.get_llm", lambda *a, **k: Broken())
    out = nodes.critic(_drafted())
    assert out["needs_revision"] is False and out["revision_count"] == 1


# ------------------------------------------------------------------ retry
def test_retry_recovers_from_a_transient_503():
    calls = {"n": 0}

    class Flaky:
        def invoke(self, messages):
            calls["n"] += 1
            if calls["n"] < 3:
                raise RuntimeError("503 UNAVAILABLE. This model is currently experiencing high demand.")
            return "ok"

    assert invoke_with_retry(Flaky(), []) == "ok" and calls["n"] == 3


def test_retry_gives_up_after_the_last_attempt():
    class Down:
        def invoke(self, messages):
            raise RuntimeError("503 UNAVAILABLE")

    with pytest.raises(RuntimeError):
        invoke_with_retry(Down(), [], attempts=2)


def test_retry_does_not_retry_non_transient_errors():
    calls = {"n": 0}

    class Bad:
        def invoke(self, messages):
            calls["n"] += 1
            raise ValueError("invalid API key")

    with pytest.raises(ValueError):
        invoke_with_retry(Bad(), [])
    assert calls["n"] == 1
