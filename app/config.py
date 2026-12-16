"""Central settings loaded from environment variables / .env.

Every other module imports `settings` from here instead of reading
os.environ directly, so configuration lives in one place.
"""
import os

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    gemini_api_key: str = ""
    tavily_api_key: str = ""
    langsmith_api_key: str = ""
    langsmith_tracing: bool = False
    langsmith_project: str = "research-assistant-agent"  # Day 12: where the traces appear in LangSmith
    database_url: str = "sqlite:///./research.db"
    max_revisions: int = 2

    max_sub_questions: int = 5
    search_max_results: int = 5

    # Day 3: reader
    max_sources: int = 8
    fetch_timeout: float = 10.0
    fetch_workers: int = 4
    min_page_chars: int = 200
    max_page_chars: int = 20000
    passages_per_source: int = 3
    passage_chars: int = 1200

    # Day 5: MCP server and PDF/arXiv tools
    use_mcp: bool = True  # False: call the tools directly in-process (no MCP subprocess)
    mcp_call_timeout: float = 90.0
    mcp_start_timeout: float = 30.0
    max_pdf_pages: int = 30
    max_pdf_bytes: int = 15_000_000
    mcp_server_log_level: str = "WARNING"  # INFO shows every tool call the server handles

    # Day 9: checkpointer (saves the agent's state after every step) and human approval
    checkpoint_backend: str = "sqlite"  # "sqlite" | "memory" (tests) | "postgres" (needs the postgres extra)
    checkpoint_path: str = "checkpoints.db"  # SQLite file used when checkpoint_backend == "sqlite"
    checkpoint_postgres_url: str = ""  # e.g. postgresql://user:pass@localhost:5432/research
    max_human_revisions: int = 3  # how many times a person may reject a draft before the run just ends

    # Day 10: long-term memory (findings kept across threads, found again by vector similarity)
    memory_enabled: bool = True  # False: nothing is recalled or saved
    embedding_model: str = "gemini-embedding-001"
    # Size of the stored vectors. Changing it later needs a new `memories` table (and re-embedding).
    embedding_dim: int = 768
    memory_top_k: int = 3  # how many past findings a new question can pull in
    memory_min_score: float = 0.6  # cosine similarity (0-1); weaker matches are ignored. Tune it in the Day 12 evals
    memory_max_age_days: int = 90  # ignore findings older than this (0 = no limit)
    memory_max_chars: int = 4000  # text kept per finding

    # Day 12: evaluation (see evals/run_eval.py)
    judge_model: str = ""  # model that grades the reports; empty = same as llm_model. A different one is fairer
    # Prices in USD per 1 million tokens, copied from your provider's pricing page. 0 = unknown (cost shows n/a).
    eval_price_input_per_m: float = 0.0
    eval_price_output_per_m: float = 0.0
    eval_tavily_cost_per_search: float = 0.008  # USD per basic search (1 credit); check your Tavily plan

    # Day 13: operations (logging and rate limiting, see app/api/ratelimit.py)
    log_level: str = "INFO"
    rate_limit_enabled: bool = True
    rate_limit_requests: int = 10  # research runs / expensive calls allowed per client...
    rate_limit_window_seconds: int = 60  # ...in this many seconds
    trust_proxy_headers: bool = False  # True only behind a reverse proxy: use X-Forwarded-For as the client address

    llm_model: str = "gemini-3.8-flash"
    fetch_user_agent: str = "ResearchAssistantBot/0.1 (+https://github.com/akhilelumagandla/Research-Assistant-Agent) httpx"

settings = Settings()


def _enable_langsmith(cfg: Settings) -> None:
    """Export the LangSmith settings to the process environment (Day 12).

    pydantic-settings reads .env but does not copy it into os.environ, and LangChain / LangGraph
    look for LANGSMITH_* there. Runs once at import, before any traced call, because LangSmith
    caches what it reads. Without a key or with tracing off, nothing is exported (no traces sent).
    """
    if not (cfg.langsmith_tracing and cfg.langsmith_api_key):
        return
    os.environ.setdefault("LANGSMITH_TRACING", "true")
    os.environ.setdefault("LANGSMITH_API_KEY", cfg.langsmith_api_key)
    os.environ.setdefault("LANGSMITH_PROJECT", cfg.langsmith_project)


_enable_langsmith(settings)
