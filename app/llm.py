"""One place that builds the Gemini chat model.

Every node calls `get_llm()` instead of creating its own client, so switching
the model (or the provider) later means changing only this file / the .env.
"""
from langchain_google_genai import ChatGoogleGenerativeAI

from app.config import settings


def get_llm() -> ChatGoogleGenerativeAI:
    if not settings.gemini_api_key:
        # Configuration problem, not a transient failure: fail loudly and early.
        raise RuntimeError("GEMINI_API_KEY is not set. Add it to your .env file.")
    # No temperature/top_p/top_k: current Gemini models deprecate them.
    return ChatGoogleGenerativeAI(
        model=settings.llm_model,
        google_api_key=settings.gemini_api_key,
        max_retries=5,
    )
