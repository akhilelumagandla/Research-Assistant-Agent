"""Retry helper for flaky LLM calls (Gemini 503 high demand, 429 rate limits).

The Gemini client already retries a few times quickly. Spikes in demand often
last longer than that, so this adds an outer layer with longer backoff.
Configuration errors (bad key, bad schema) are NOT retried: they fail fast.
"""
import logging
import random
import time

log = logging.getLogger(__name__)

_TRANSIENT_MARKERS = ("503", "unavailable", "429", "resource_exhausted", "timeout", "timed out", "overloaded")


def _is_transient(exc: Exception) -> bool:
    text = str(exc).lower()
    return any(marker in text for marker in _TRANSIENT_MARKERS)


def invoke_with_retry(runnable, messages, attempts: int = 4):
    """Call runnable.invoke(messages), retrying transient errors with exponential backoff."""
    for attempt in range(1, attempts + 1):
        try:
            return runnable.invoke(messages)
        except Exception as exc:
            if attempt == attempts or not _is_transient(exc):
                raise
            delay = min(2**attempt, 20) + random.random()
            log.warning("LLM call failed (%s). Retry %d/%d in %.1fs", exc, attempt, attempts - 1, delay)
            time.sleep(delay)
