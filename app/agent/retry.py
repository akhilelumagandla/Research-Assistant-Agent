"""Retry helper for flaky LLM calls (Gemini 503 high demand, 429 rate limits).

The Gemini client already retries a few times quickly. Spikes in demand often
last longer than that, so this adds an outer layer with longer backoff.
Configuration errors (bad key, bad schema) are NOT retried: they fail fast.
A used-up DAILY quota is not retried either: waiting a few seconds cannot fix it.

When the call finally fails for one of these reasons, a RuntimeError with a readable message is
raised (the API turns RuntimeErrors into a clear 502 / `error` event instead of a vague
"Internal error", and the run stays saved so it can be resumed from the failed step).
"""
import logging
import random
import time

log = logging.getLogger(__name__)

_TRANSIENT_MARKERS = ("503", "unavailable", "429", "resource_exhausted", "timeout", "timed out", "overloaded")
# Google's wording for a quota that resets once a day (free tier: a small number of requests per day).
_DAILY_QUOTA_MARKERS = ("perday", "per day", "requests per day")


def _is_transient(exc: Exception) -> bool:
    text = str(exc).lower()
    return any(marker in text for marker in _TRANSIENT_MARKERS)


def _is_daily_quota(exc: Exception) -> bool:
    text = str(exc).lower()
    return any(marker in text for marker in _DAILY_QUOTA_MARKERS)


def invoke_with_retry(runnable, messages, attempts: int = 4):
    """Call runnable.invoke(messages), retrying transient errors with exponential backoff."""
    for attempt in range(1, attempts + 1):
        try:
            return runnable.invoke(messages)
        except Exception as exc:
            if _is_daily_quota(exc):
                raise RuntimeError(
                    "The Gemini daily quota for this model is used up (free tier allows only a few requests "
                    "per day). Retrying will not help. Wait for the quota to reset, set LLM_MODEL in .env to "
                    "another model, or enable billing. The run is saved: continue it later with "
                    "POST /threads/{id}/resume."
                ) from exc
            if not _is_transient(exc):
                raise
            if attempt == attempts:
                raise RuntimeError(
                    f"The language model is overloaded or rate limited and did not recover after {attempts} "
                    f"attempts ({str(exc)[:200]}). The run is saved: resume it in a few minutes."
                ) from exc
            delay = min(2**attempt, 20) + random.random()
            log.warning("LLM call failed (%s). Retry %d/%d in %.1fs", exc, attempt, attempts - 1, delay)
            time.sleep(delay)
