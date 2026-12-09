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


settings = Settings()
