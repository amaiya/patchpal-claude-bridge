"""One background asyncio loop that hosts every Claude Code session.

PatchPal calls LiteLLM synchronously from its own thread, while the Agent SDK is async and
its client must be entered and exited in the same task. Each session therefore runs as a
long-lived task on this loop, and the synchronous side talks to it through thread-safe
queues and ``call_soon_threadsafe``.
"""

from __future__ import annotations

import asyncio
import atexit
import concurrent.futures
import threading
from typing import Any, Awaitable, Callable, Coroutine

_lock = threading.Lock()
_loop: asyncio.AbstractEventLoop | None = None
_thread: threading.Thread | None = None
_shutdown_hooks: list[Callable[[], Awaitable[None]]] = []


def get_loop() -> asyncio.AbstractEventLoop:
    global _loop, _thread
    with _lock:
        if _loop is None or _loop.is_closed():
            loop = asyncio.new_event_loop()
            ready = threading.Event()

            def run() -> None:
                asyncio.set_event_loop(loop)
                loop.call_soon(ready.set)
                loop.run_forever()

            _thread = threading.Thread(target=run, name="patchpal-claude-bridge", daemon=True)
            _thread.start()
            ready.wait()
            _loop = loop
        return _loop


def submit(coro: Coroutine[Any, Any, Any]) -> concurrent.futures.Future:
    """Schedule ``coro`` on the bridge loop from any thread."""
    return asyncio.run_coroutine_threadsafe(coro, get_loop())


def run(coro: Coroutine[Any, Any, Any], timeout: float | None = None) -> Any:
    """Run ``coro`` on the bridge loop and wait for its result (call from a non-loop thread)."""
    return submit(coro).result(timeout)


def call_soon(callback: Callable[..., Any], *args: Any) -> None:
    get_loop().call_soon_threadsafe(callback, *args)


def on_shutdown(hook: Callable[[], Awaitable[None]]) -> None:
    """Register an async cleanup run at interpreter exit (closes Claude Code processes)."""
    _shutdown_hooks.append(hook)


def _shutdown() -> None:
    loop = _loop
    if loop is None or loop.is_closed() or not loop.is_running():
        return

    async def run_hooks() -> None:
        await asyncio.gather(*(hook() for hook in _shutdown_hooks), return_exceptions=True)

    try:
        asyncio.run_coroutine_threadsafe(run_hooks(), loop).result(timeout=10)
    except Exception:
        pass
    loop.call_soon_threadsafe(loop.stop)


atexit.register(_shutdown)
