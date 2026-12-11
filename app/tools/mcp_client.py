"""A small synchronous bridge to the MCP server.

The graph and its nodes are synchronous, but the MCP SDK is async. This module starts
the server (python -m mcp_server.server) ONCE as a subprocess, keeps the session open on
a background thread with its own event loop, and exposes plain blocking calls:

    client = get_client()
    text = client.call_tool_text("web_search", {"query": "..."})

It is thread-safe: the reader calls tools from several worker threads at once.
Debug it by itself:  python -m app.tools.mcp_client
"""
import asyncio
import atexit
import logging
import os
import sys
import threading
from collections import Counter
from pathlib import Path

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from app.config import settings

log = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[2]  # the folder that contains app/ and mcp_server/


class McpUnavailable(Exception):
    """The MCP server could not be started or has stopped."""


class McpToolError(Exception):
    """The server ran the tool, and the tool reported an error."""


class McpToolClient:
    def __init__(self, command: str | None = None, args: list[str] | None = None):
        self._command = command or sys.executable
        self._args = args or ["-m", "mcp_server.server"]
        self._lock = threading.Lock()
        self._ready = threading.Event()
        self._thread: threading.Thread | None = None
        self._loop: asyncio.AbstractEventLoop | None = None
        self._session: ClientSession | None = None
        self._stop: asyncio.Event | None = None
        self._error: BaseException | None = None
        self.calls: Counter = Counter()

    # ------------------------------------------------------------ lifecycle
    async def _main(self) -> None:
        params = StdioServerParameters(
            command=self._command,
            args=self._args,
            cwd=str(PROJECT_ROOT),
            env=dict(os.environ),  # the SDK passes only a few variables by default
        )
        try:
            async with stdio_client(params) as (read, write):
                async with ClientSession(read, write) as session:
                    await session.initialize()
                    self._session = session
                    self._stop = asyncio.Event()
                    self._ready.set()
                    await self._stop.wait()
        except BaseException as exc:  # noqa: BLE001 - reported to the caller via start()
            self._error = exc
        finally:
            self._session = None
            self._ready.set()

    def _run_loop(self) -> None:
        self._loop = asyncio.new_event_loop()
        asyncio.set_event_loop(self._loop)
        self._loop.run_until_complete(self._main())
        self._loop.close()

    def start(self) -> None:
        with self._lock:
            if self._session is not None:
                return
            if self._thread is not None and self._error is not None:
                raise McpUnavailable(f"MCP server failed earlier: {self._error!r}")
            if self._thread is None:
                self._thread = threading.Thread(target=self._run_loop, name="mcp-client", daemon=True)
                self._thread.start()
                atexit.register(self.close)
        if not self._ready.wait(settings.mcp_start_timeout):
            raise McpUnavailable("Timed out waiting for the MCP server to start")
        if self._session is None:
            raise McpUnavailable(f"MCP server did not start: {self._error!r}")

    def close(self) -> None:
        if self._loop is not None and self._stop is not None and self._loop.is_running():
            self._loop.call_soon_threadsafe(self._stop.set)
        if self._thread is not None:
            self._thread.join(timeout=10)

    # ---------------------------------------------------------------- calls
    def _run(self, coro_factory, timeout: float):
        self.start()
        assert self._loop is not None and self._session is not None
        future = asyncio.run_coroutine_threadsafe(coro_factory(self._session), self._loop)
        try:
            return future.result(timeout)
        except TimeoutError as exc:
            future.cancel()
            raise McpToolError(f"MCP call timed out after {timeout:.0f}s") from exc

    def list_tools(self) -> list[str]:
        result = self._run(lambda s: s.list_tools(), settings.mcp_call_timeout)
        return [t.name for t in result.tools]

    def call_tool_text(self, name: str, arguments: dict) -> str:
        """Call a tool and return its text. Raises McpToolError if the tool reports an error."""
        result = self._run(lambda s: s.call_tool(name, arguments), settings.mcp_call_timeout)
        self.calls[name] += 1
        text = "\n".join(block.text for block in result.content if getattr(block, "text", None))
        if result.is_error:
            raise McpToolError(text or f"tool {name} failed")
        return text


_client: McpToolClient | None = None
_client_lock = threading.Lock()


def get_client() -> McpToolClient:
    """The shared client (created on first use; the server starts on the first call)."""
    global _client
    with _client_lock:
        if _client is None:
            _client = McpToolClient()
        return _client


def call_summary() -> dict:
    """How many times each MCP tool was called in this process."""
    return dict(_client.calls) if _client else {}


if __name__ == "__main__":
    client = get_client()
    print("Tools exposed by the MCP server:", client.list_tools())
    client.close()
