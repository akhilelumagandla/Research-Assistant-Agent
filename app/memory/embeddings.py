"""Text embeddings for long-term memory (Day 10).

Like app/llm.py, this is the one place that builds the embedding client, so changing the
model means changing only this file / the .env. Vectors are L2-normalised, so cosine
similarity is just a dot product and results do not depend on the model's output scale
(gemini-embedding-001 only returns unit-length vectors at its full size, not when shortened).
"""
import math
from functools import lru_cache

from app.config import settings


@lru_cache
def get_embeddings():
    # Imported here so that importing the memory package never loads the Google SDK
    # (tests replace this function with a fake).
    from langchain_google_genai import GoogleGenerativeAIEmbeddings

    if not settings.gemini_api_key:
        # Configuration problem, not a transient failure: fail loudly and early.
        raise RuntimeError("GEMINI_API_KEY is not set. Add it to your .env file.")
    return GoogleGenerativeAIEmbeddings(
        model=settings.embedding_model,
        google_api_key=settings.gemini_api_key,
        output_dimensionality=settings.embedding_dim,
    )


def _normalize(vector: list[float]) -> list[float]:
    norm = math.sqrt(sum(x * x for x in vector))
    return [x / norm for x in vector] if norm else list(vector)


def embed_documents(texts: list[str]) -> list[list[float]]:
    """One vector per text (used when saving findings)."""
    if not texts:
        return []
    return [_normalize(v) for v in get_embeddings().embed_documents(texts)]


def embed_query(text: str) -> list[float]:
    """One vector for a search question (the model treats queries and documents differently)."""
    return _normalize(get_embeddings().embed_query(text))
