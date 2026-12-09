from app.agent.graph import build_graph
from app.agent.state import initial_state


def test_graph_runs_and_revision_loop_stops():
    result = build_graph().invoke(initial_state("test question"))
    assert result["draft"]
    assert len(result["sources"]) == 3
    assert result["revision_count"] == 2  # loop ran twice, then stopped at the cap


def test_initial_state_is_clean():
    s = initial_state("q")
    assert s["question"] == "q" and s["revision_count"] == 0 and s["draft"] == ""
