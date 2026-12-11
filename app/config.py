"""Central settings loaded from environment variables / .env.

Every other module imports `settings` from here instead of reading
os.environ directly, so configuration lives in one place.
"""
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    gemini_api_key: str = ""
    tavily_api_key: str = ""
    langsmith_api_key: str = ""
    langsmith_tracing: bool = False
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

    llm_model: str = "gemini-3.8-flash"
    fetch_user_agent: str = "ResearchAssistantBot/0.1 (+https://github.com/akhilelumagandla/Research-Assistant-Agent) httpx"

settings = Settings()
