"""A small HTTP client for the research API, used by the Streamlit frontend (Day 11).

It has no Streamlit code in it, so it is easy to test (tests/test_frontend_client.py) and
could be reused by any other Python client. Every failure becomes one exception type,
`ApiError(status, detail)`; status 0 means "could not reach the API at all".

    client = ApiClient("http://127.0.0.1:8000", user="akhil")
    for event, data in client.chat_stream("What is bagging?"):
        ...                      # start, step_start, token, step_done, report | approval_required | error

The streaming methods are generators: errors (including a dropped connection) are raised while
you iterate, so wrap the `for` loop in `try/except ApiError`.
"""
import json
import os
from typing import Iterator

import httpx

DEFAULT_API_URL = os.environ.get("API_URL", "http://127.0.0.1:8000")


class ApiError(Exception):
    """The API answered with an error, or could not be reached (status 0)."""

    def __init__(self, status: int, detail: str):
        super().__init__(detail)
        self.status = status
        self.detail = detail


def parse_sse(lines) -> Iterator[tuple[str, dict]]:
    """Turn an iterator of text lines into (event_name, data_dict) pairs."""
    event, data = None, []
    for line in lines:
        if line.startswith("event:"):
            event = line[len("event:"):].strip()
        elif line.startswith("data:"):
            data.append(line[len("data:"):].strip())
        elif line == "" and event:  # a blank line ends one event
            yield event, json.loads("\n".join(data))
            event, data = None, []


def _error_detail(resp: httpx.Response) -> str:
    """The message of an error response (FastAPI sends {"detail": ...})."""
    try:
        detail = resp.json().get("detail")
    except (ValueError, AttributeError):
        detail = None
    if isinstance(detail, list):  # 422 validation errors: a list of {loc, msg, ...}
        parts = []
        for item in detail:
            field = ".".join(str(p) for p in item.get("loc", [])[1:])
            parts.append(f"{field}: {item.get('msg', 'invalid')}" if field else str(item.get("msg", "invalid")))
        detail = "; ".join(parts)
    return str(detail) if detail else f"HTTP {resp.status_code}"


def describe_step(data: dict) -> str:
    """A short human-readable summary of a `step_done` event."""
    node = data.get("node")
    if node == "recall":
        n = data.get("recalled", 0)
        return f"{n} earlier finding{'s' if n != 1 else ''} recalled"
    if node == "planner":
        return f"{len(data.get('sub_questions', []))} sub-questions"
    if node == "searcher":
        text = f"{data.get('hits', 0)} hits"
        failed = data.get("failed_searches", 0)
        return f"{text}, {failed} failed searches" if failed else text
    if node == "reader":
        text = f"{len(data.get('sources', []))} sources"
        recalled = data.get("recalled", 0)
        return f"{text} ({recalled} from memory)" if recalled else text
    if node == "writer":
        return f"{data.get('draft_chars', 0)} characters"
    if node == "critic":
        return "needs revision" if data.get("needs_revision") else "looks good"
    if node == "approval":
        return str(data.get("approval", ""))
    return ""


class ApiClient:
    def __init__(self, base_url: str | None = None, user: str | None = None, transport=None, timeout: float = 30.0):
        self.base_url = (base_url or DEFAULT_API_URL).rstrip("/")
        self.user = user
        self._transport = transport  # tests pass an httpx.MockTransport
        self._timeout = timeout

    # ------------------------------------------------------------ plumbing
    def _client(self, timeout=None) -> httpx.Client:
        headers = {"X-User": self.user} if self.user else {}
        return httpx.Client(
            base_url=self.base_url,
            headers=headers,
            timeout=timeout if timeout is not None else self._timeout,
            transport=self._transport,
        )

    def _unreachable(self, exc: Exception) -> ApiError:
        return ApiError(0, f"Could not reach the API at {self.base_url}: {exc}")

    def _request(self, method: str, path: str, **kwargs):
        try:
            with self._client() as client:
                resp = client.request(method, path, **kwargs)
        except httpx.HTTPError as exc:
            raise self._unreachable(exc) from exc
        if resp.status_code >= 400:
            raise ApiError(resp.status_code, _error_detail(resp))
        return None if resp.status_code == 204 else resp.json()

    def _stream(self, path: str, payload: dict | None) -> Iterator[tuple[str, dict]]:
        # No read timeout: a step (for example the writer) can be silent for a while.
        try:
            with self._client(timeout=httpx.Timeout(None, connect=10)) as client:
                with client.stream("POST", path, json=payload) as resp:
                    if resp.status_code != 200:
                        resp.read()
                        raise ApiError(resp.status_code, _error_detail(resp))
                    yield from parse_sse(resp.iter_lines())
        except httpx.HTTPError as exc:
            raise self._unreachable(exc) from exc

    # -------------------------------------------------------------- health
    def health(self) -> dict:
        return self._request("GET", "/health")

    # ------------------------------------------------------------- threads
    def list_threads(self, limit: int = 50, offset: int = 0) -> list[dict]:
        return self._request("GET", "/threads", params={"limit": limit, "offset": offset})

    def get_thread(self, thread_id: str) -> dict:
        return self._request("GET", f"/threads/{thread_id}")

    def rename_thread(self, thread_id: str, title: str) -> dict:
        return self._request("PATCH", f"/threads/{thread_id}", json={"title": title})

    def delete_thread(self, thread_id: str) -> None:
        self._request("DELETE", f"/threads/{thread_id}")

    # ---------------------------------------------------------------- runs
    def run_status(self, thread_id: str) -> dict:
        """{"status": "idle" | "awaiting_approval" | "interrupted", "draft", "next", ...}"""
        return self._request("GET", f"/threads/{thread_id}/run")

    def discard_run(self, thread_id: str) -> None:
        self._request("DELETE", f"/threads/{thread_id}/run")

    def chat_stream(self, question: str, thread_id: str | None = None, require_approval: bool = False):
        payload: dict = {"question": question, "require_approval": require_approval}
        if thread_id:
            payload["thread_id"] = thread_id
        return self._stream("/chat/stream", payload)

    def resume_stream(self, thread_id: str, decision: dict | None = None):
        """decision: {"approved": bool, "feedback": str | None} for a paused run, None for an interrupted one."""
        return self._stream(f"/threads/{thread_id}/resume/stream", decision)

    # ------------------------------------------------------------- memories
    def list_memories(self, limit: int = 50, offset: int = 0) -> list[dict]:
        return self._request("GET", "/memories", params={"limit": limit, "offset": offset})

    def search_memories(self, query: str, limit: int = 5) -> list[dict]:
        return self._request("GET", "/memories/search", params={"q": query, "limit": limit})

    def delete_memory(self, memory_id: int) -> None:
        self._request("DELETE", f"/memories/{memory_id}")

    def clear_memories(self) -> int:
        return self._request("DELETE", "/memories")["deleted"]
