"""Evaluation harness (Day 12): run the agent on a fixed question set and measure it.

    questions.json  the test questions (factual / comparative / recent)
    metrics.py      pure helpers: claim extraction, citation coverage, percentiles, cost
    judge.py        LLM judges: are the cited claims supported? how good is the answer?
    report.py       turns per-question results into summary numbers and Markdown
    run_eval.py     the command line runner:  python -m evals.run_eval
"""
