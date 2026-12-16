"""A small in-memory rate limiter (Day 13).

Every research run costs LLM and search quota (and 30-120 seconds), so the endpoints that start one
are limited per client: at most RATE_LIMIT_REQUESTS calls in any RATE_LIMIT_WINDOW_SECONDS window.
Over the limit the API answers 429 with a Retry-After header, before any thread is created or any
agent work starts.

The counters live in this process's memory: right for a single uvicorn process (how we deploy it).
Several workers or servers would each count separately; use Redis (or a gateway) if that ever matters.

Who is a "client"? The IP address. The X-User header is just a label anyone can change, so it
cannot be used for limiting. Behind a reverse proxy every request has the proxy's address: set
TRUST_PROXY_HEADERS=true there so the first X-Forwarded-For address is used (never turn it on when
the API is directly reachable, because then a caller could fake the header).
"""
import math
import threading
import time
from collections import defaultdict, deque

from fastapi import HTTPException, Request

from app.config import settings


class SlidingWindowLimiter:
    MAX_KEYS = 10_000  # when more clients than this are tracked, forgotten ones are dropped

    def __init__(self) -> None:
        self._hits: dict[str, deque] = defaultdict(deque)
        self._lock = threading.Lock()

    def check(self, key: str, limit: int, window: float, now: float | None = None) -> float:
        """Count one request. Returns 0.0 when it is allowed, else the seconds until it would be.

        A refused request is not counted, so waiting out the Retry-After always works."""
        now = time.monotonic() if now is None else now
        with self._lock:
            if len(self._hits) > self.MAX_KEYS:
                self._prune(now, window)
            hits = self._hits[key]
            while hits and hits[0] <= now - window:
                hits.popleft()
            if len(hits) >= limit:
                return hits[0] + window - now
            hits.append(now)
            return 0.0

    def _prune(self, now: float, window: float) -> None:
        for key in [k for k, hits in self._hits.items() if not hits or hits[-1] <= now - window]:
            del self._hits[key]

    def reset(self) -> None:
        with self._lock:
            self._hits.clear()


limiter = SlidingWindowLimiter()


def client_key(request: Request) -> str:
    if settings.trust_proxy_headers:
        forwarded = request.headers.get("x-forwarded-for", "").split(",")[0].strip()
        if forwarded:
            return forwarded
    return request.client.host if request.client else "unknown"


def rate_limit(request: Request) -> None:
    """FastAPI dependency: add it to the routes that start expensive work."""
    if not settings.rate_limit_enabled:
        return
    wait = limiter.check(client_key(request), settings.rate_limit_requests, settings.rate_limit_window_seconds)
    if wait > 0:
        seconds = max(1, math.ceil(wait))
        raise HTTPException(
            status_code=429,
            detail=f"Too many requests. Try again in {seconds} seconds.",
            headers={"Retry-After": str(seconds)},
        )
