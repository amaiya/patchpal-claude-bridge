"""One live Claude Code session per PatchPal conversation.

How a PatchPal agent loop maps onto Claude Code:

1. PatchPal calls the model. The session sends the user message to Claude Code and streams
   the reply back as LiteLLM chunks.
2. Claude asks for tools. When the API message ends with ``stop_reason == "tool_use"``,
   the PatchPal call returns those tool calls. Claude Code meanwhile calls the matching MCP
   handlers (``mcp_server.py``), which *park* on a future.
3. PatchPal runs the tools (with its own permission prompts and audit log) and calls the
   model again with the results. The session hands each result to its parked handler (by
   tool_use id), Claude Code continues, and the next API message streams back.
4. When Claude Code finishes its turn (``ResultMessage``), the session goes idle; the next
   user message is sent on the same live process, so Claude Code's prompt cache and
   thinking carry over.

All SDK work happens on the bridge loop (``loop.py``); the synchronous side reads SDK
messages from ``self.events``, a thread-safe queue fed by the pump task.
"""

from __future__ import annotations

import asyncio
import json
import logging
import queue
import time
from contextlib import suppress
from typing import Any, Callable, Iterator

from . import loop
from .config import MCP_SERVER_NAME, PROVIDER, child_env, config
from .convert import strip_tool_prefix, to_claude_content
from .mcp_server import build_tool_server

logger = logging.getLogger("patchpal_claude_bridge")

ClientFactory = Callable[[Any], Any]
"""Builds an async-context-manager client from ClaudeAgentOptions (ClaudeSDKClient)."""

SETTLE_TIMEOUT = 15.0
"""Seconds to wait for an interrupted turn to wind down before giving up on the session."""


class BridgeError(RuntimeError):
    def __init__(self, message: str, status_code: int = 500):
        super().__init__(message)
        self.status_code = status_code


def text_chunk(text: str) -> dict:
    return {
        "text": text,
        "tool_use": None,
        "is_finished": False,
        "finish_reason": "",
        "usage": None,
        "index": 0,
    }


def usage_block(usage: dict | None) -> dict | None:
    """Anthropic usage -> LiteLLM usage. Prompt tokens include cached ones, so PatchPal's
    context accounting sees Claude Code's real context size."""
    if not usage:
        return None
    cache_read = int(usage.get("cache_read_input_tokens") or 0)
    cache_write = int(usage.get("cache_creation_input_tokens") or 0)
    prompt = int(usage.get("input_tokens") or 0) + cache_read + cache_write
    completion = int(usage.get("output_tokens") or 0)
    block = {
        "prompt_tokens": prompt,
        "completion_tokens": completion,
        "total_tokens": prompt + completion,
    }
    if cache_read:
        block["cache_read_input_tokens"] = cache_read
    if cache_write:
        block["cache_creation_input_tokens"] = cache_write
    return block


def final_chunk(finish_reason: str, usage: dict | None) -> dict:
    return {
        "text": "",
        "tool_use": None,
        "is_finished": True,
        "finish_reason": finish_reason,
        "usage": usage_block(usage),
        "index": 0,
    }


def default_client_factory(options: Any) -> Any:
    from claude_agent_sdk import ClaudeSDKClient

    return ClaudeSDKClient(options=options)


def build_options(
    *,
    model: str,
    system_prompt: str,
    mcp_server: Any | None,
    cwd: str | None,
    stderr: Callable[[str], None] | None = None,
) -> Any:
    """ClaudeAgentOptions for a bridge session (mirrors pi-claude-bridge's provider query)."""
    from claude_agent_sdk import ClaudeAgentOptions
    from claude_agent_sdk.types import McpSdkServerConfig

    from .auth import cli_path
    from .config import CLAUDE_MD_EXCLUDES

    if config.SYSTEM_PROMPT == "patchpal":
        prompt: Any = system_prompt
    else:
        prompt = {"type": "preset", "preset": "claude_code", "append": system_prompt}
    settings = {
        "autoMemoryEnabled": False,
        "claudeMdExcludes": CLAUDE_MD_EXCLUDES,
        # The gitStatus block is the tail of the cached system prompt; leaving it in would
        # bust the prompt cache on every git state change. PatchPal has its own git tools.
        "includeGitInstructions": False,
        "outputStyle": "default",
    }
    kwargs: dict[str, Any] = {
        "tools": [],  # no Claude Code built-ins: every tool is PatchPal's
        "permission_mode": "bypassPermissions",  # PatchPal asks for permission itself
        "include_partial_messages": True,
        "setting_sources": ["user"] if config.USER_SETTINGS else [],
        "settings": json.dumps(settings),
        "system_prompt": prompt,
        "model": model,
        "strict_mcp_config": True,  # ignore ~/.claude.json and .mcp.json servers
        "env": child_env(),
        "cwd": cwd,
        "cli_path": cli_path(),
    }
    if mcp_server is not None:
        kwargs["mcp_servers"] = {
            MCP_SERVER_NAME: McpSdkServerConfig(
                type="sdk", name=MCP_SERVER_NAME, instance=mcp_server
            )
        }
    if config.EFFORT:
        kwargs["effort"] = config.EFFORT
    if stderr is not None:
        kwargs["stderr"] = stderr
    return ClaudeAgentOptions(**kwargs)


class BridgeSession:
    """A Claude Code process plus the bookkeeping to resume PatchPal's loop on it."""

    def __init__(
        self,
        *,
        model: str,
        system_prompt: str,
        tool_defs: list[dict],
        key: tuple,
        cwd: str | None = None,
        client_factory: ClientFactory | None = None,
    ):
        self.model = model
        self.system_prompt = system_prompt
        self.tool_defs = tool_defs
        self.key = key
        self.cwd = cwd
        self._client_factory = client_factory or default_client_factory

        # Read and written by the synchronous (PatchPal) side.
        self.events: queue.Queue = queue.Queue()
        # new | busy | awaiting_tools | idle | interrupted | broken | closed
        self.state = "new"
        self.absorbed: list[tuple] = []  # fingerprints of the conversation at the last call
        self.pending_ids: list[str] = []
        self.last_text = ""
        self.last_turn_failed = False  # the last turn ended in an error result
        self.last_used = time.monotonic()
        self._seen_stream_ids: set[str] = set()
        self._stderr_tail: list[str] = []

        # Loop side.
        self._commands: asyncio.Queue | None = None
        self._task: asyncio.Task | None = None
        self._pending_calls: dict[str, asyncio.Future] = {}
        self._pending_results: dict[str, dict] = {}
        self._dispatched: set[str] = set()
        self._announced: dict[str, str] = {}  # tool_use id -> name, from the stream

    # ------------------------------------------------------------------ lifecycle

    @property
    def usable(self) -> bool:
        return self.state in ("awaiting_tools", "idle", "interrupted")

    def start(self, prompt_blocks: list[dict]) -> None:
        """Launch Claude Code and send the first prompt."""
        loop.run(self._start(), timeout=30)
        self.send_prompt(prompt_blocks)

    async def _start(self) -> None:
        self._commands = asyncio.Queue()
        self._task = asyncio.ensure_future(self._run())

    def send_prompt(self, prompt_blocks: list[dict]) -> None:
        self.state = "busy"
        self.last_text = ""
        self.last_turn_failed = False
        loop.call_soon(self._commands.put_nowait, ("query", prompt_blocks))

    def interrupt(self) -> None:
        """Stop Claude Code's current turn (PatchPal stopped reading, e.g. Ctrl-C).

        The process and its conversation are kept, so the next message continues on the same
        prompt cache. Claude Code records the cut-off reply as interrupted, exactly as when
        you press Esc in Claude Code; PatchPal drops it from its own history.
        """
        self.state = "interrupted"
        if self._commands is not None:
            loop.call_soon(self._commands.put_nowait, ("interrupt", None))

    def settle(self, timeout: float | None = None) -> bool:
        """Wait for an interrupted turn to finish (its ResultMessage) and go idle.

        Returns False, and marks the session broken, if Claude Code doesn't finish the turn
        in time or exits; the caller then starts a fresh session instead.
        """
        if self.state != "interrupted":
            return self.usable
        deadline = time.monotonic() + (SETTLE_TIMEOUT if timeout is None else timeout)
        while True:
            remaining = deadline - time.monotonic()
            try:
                kind, payload = self.events.get(timeout=max(remaining, 0.01))
            except queue.Empty:
                break
            if kind in ("error", "closed"):
                break
            if kind == "msg" and type(payload).__name__ == "ResultMessage":
                if not getattr(payload, "parent_tool_use_id", None):
                    self.state = "idle"
                    self.last_text = ""
                    return True
            if remaining <= 0:
                break
        self.state = "broken"
        return False

    def close(self, wait: float = 5.0) -> None:
        """Stop Claude Code. Parked tool handlers are answered so nothing hangs."""
        if self.state == "closed" or self._commands is None:
            self.state = "closed"
            return
        self.state = "closed"
        with suppress(Exception):
            loop.run(self.aclose(), timeout=wait + 5)

    async def aclose(self) -> None:
        if self._commands is not None:
            self._commands.put_nowait(("close", None))
        if self._task is not None:
            with suppress(Exception):
                await asyncio.wait_for(asyncio.shield(self._task), timeout=5)
            if not self._task.done():
                self._task.cancel()

    def _on_stderr(self, line: str) -> None:
        self._stderr_tail = (self._stderr_tail + [line])[-20:]
        if config.DEBUG:
            logger.debug("cc stderr: %s", line.rstrip())

    async def _run(self) -> None:
        try:
            server = (
                build_tool_server(MCP_SERVER_NAME, self.tool_defs, self._handle_tool_call)
                if self.tool_defs
                else None
            )
            options = build_options(
                model=self.model,
                system_prompt=self.system_prompt,
                mcp_server=server,
                cwd=self.cwd,
                stderr=self._on_stderr,
            )
            async with self._client_factory(options) as client:
                pump = asyncio.ensure_future(self._pump(client))
                try:
                    while True:
                        command, arg = await self._commands.get()
                        if command == "query":
                            await client.query(self._prompt_stream(arg))
                        elif command == "interrupt":
                            with suppress(Exception):
                                await client.interrupt()
                        elif command == "close":
                            break
                finally:
                    self._release_pending("The Claude Code session was closed.")
                    pump.cancel()
                    with suppress(BaseException):
                        await pump
        except asyncio.CancelledError:
            pass
        except BaseException as e:  # surfaced to whoever is waiting on the turn
            logger.debug("session error: %r", e)
            self.events.put(("error", e))
        finally:
            self._release_pending("The Claude Code session was closed.")
            self.events.put(("closed", None))

    @staticmethod
    async def _prompt_stream(blocks: list[dict]):
        yield {
            "type": "user",
            "message": {"role": "user", "content": to_claude_content(blocks)},
            "parent_tool_use_id": None,
            "session_id": "default",
        }

    async def _pump(self, client: Any) -> None:
        async for message in client.receive_messages():
            self._note_tool_use(message)
            self.events.put(("msg", message))
        self.events.put(("closed", None))

    def _note_tool_use(self, message: Any) -> None:
        """Remember tool_use ids as they stream (loop side), for calls without _meta."""
        event = getattr(message, "event", None)
        if isinstance(event, dict) and event.get("type") == "content_block_start":
            block = event.get("content_block") or {}
            if block.get("type") == "tool_use" and block.get("id"):
                self._announced[block["id"]] = strip_tool_prefix(block.get("name", ""))

    # ------------------------------------------------------------------ tools (loop side)

    async def _handle_tool_call(self, name: str, tool_use_id: str | None, arguments: dict) -> dict:
        tool_use_id = tool_use_id or self._guess_tool_use_id(strip_tool_prefix(name))
        if not tool_use_id:
            return {
                "content": [
                    {"type": "text", "text": "Could not pair this tool call with PatchPal."}
                ],
                "is_error": True,
            }
        self._dispatched.add(tool_use_id)
        self.events.put(("dispatched", tool_use_id))
        if tool_use_id in self._pending_results:
            return self._pending_results.pop(tool_use_id)
        future = asyncio.get_running_loop().create_future()
        self._pending_calls[tool_use_id] = future
        try:
            return await future
        finally:
            self._pending_calls.pop(tool_use_id, None)

    def _guess_tool_use_id(self, name: str) -> str | None:
        for tool_use_id, announced in self._announced.items():
            if announced == name and tool_use_id not in self._dispatched:
                return tool_use_id
        return None

    def _deliver(self, results: dict[str, dict]) -> None:
        self._pending_results = {}
        for tool_use_id, result in results.items():
            future = self._pending_calls.get(tool_use_id)
            if future is not None and not future.done():
                future.set_result(result)
            else:
                self._pending_results[tool_use_id] = result

    def _release_pending(self, reason: str) -> None:
        for future in list(self._pending_calls.values()):
            if not future.done():
                future.set_result({"content": [{"type": "text", "text": reason}], "is_error": True})
        self._pending_calls.clear()

    def deliver_tool_results(self, results: dict[str, dict]) -> None:
        """Answer the parked handlers (sync side). ``results`` maps tool_use id -> result."""
        self.state = "busy"
        self.pending_ids = []
        self.last_text = ""
        self.last_turn_failed = False
        loop.call_soon(self._deliver, results)

    # ------------------------------------------------------------------ one PatchPal call

    def iter_turn(self) -> Iterator[dict]:
        """Stream one PatchPal model call: until Claude asks for tools or ends its turn."""
        finished = False
        try:
            yield from self._consume()
            finished = True
        finally:
            self.last_used = time.monotonic()
            if not finished and self.state == "busy":
                # PatchPal stopped reading mid-turn (Ctrl-C, or the consumer went away).
                # Stop Claude Code generating and keep the session for the next message.
                self.interrupt()

    def _consume(self) -> Iterator[dict]:
        blocks: dict[int, dict] = {}
        stop_reason: str | None = None
        usage: dict = {}
        final_stop: str | None = None
        final_usage: dict | None = None
        fallback_tools: list[dict] = []
        overage_error: str | None = None
        rejection: str | None = None
        text_seen = False

        def tool_blocks() -> list[dict]:
            return [blocks[i] for i in sorted(blocks) if blocks[i].get("type") == "tool_use"]

        while True:
            try:
                kind, payload = self.events.get(timeout=config.TIMEOUT)
            except queue.Empty:
                self.state = "broken"
                raise BridgeError(f"Claude Code sent nothing for {config.TIMEOUT}s.", 504)

            if kind == "error":
                self.state = "broken"
                raise BridgeError(f"Claude Code failed: {payload}{self._stderr_hint()}")
            if kind == "closed":
                self.state = "closed"
                raise BridgeError(f"Claude Code exited unexpectedly.{self._stderr_hint()}")
            if kind == "dispatched":
                # Claude Code starts each tool as soon as its block stops streaming, while
                # later blocks (and their arguments) may still be on the way. A dispatch only
                # ends the turn once message_delta has reported stop_reason "tool_use", which
                # comes after every content block; otherwise wait for the rest of the message.
                # (Non-streaming fallback blocks arrive complete, so they need no such wait.)
                pending = tool_blocks() if stop_reason == "tool_use" else []
                pending = pending or fallback_tools
                if any(b["id"] == payload for b in pending):
                    yield from self._end_with_tools(pending, usage)
                    return
                continue

            message = payload
            if getattr(message, "parent_tool_use_id", None):
                continue
            kind_name = type(message).__name__

            if kind_name == "StreamEvent":
                event = message.event or {}
                etype = event.get("type")
                if etype == "message_start":
                    start = event.get("message") or {}
                    if start.get("id"):
                        self._seen_stream_ids.add(start["id"])
                    # A new attempt (e.g. a retried request) replaces unfinished blocks.
                    blocks, stop_reason = {}, None
                    usage = dict(start.get("usage") or {})
                elif etype == "content_block_start":
                    block = event.get("content_block") or {}
                    index = event.get("index", len(blocks))
                    if block.get("type") == "tool_use":
                        blocks[index] = {
                            "type": "tool_use",
                            "id": block.get("id", ""),
                            "name": block.get("name", ""),
                            "json": "",
                            "input": block.get("input") or {},
                        }
                    else:
                        blocks[index] = {"type": block.get("type")}
                        if block.get("type") == "text" and block.get("text"):
                            text_seen = True
                            self.last_text += block["text"]
                            yield text_chunk(block["text"])
                elif etype == "content_block_delta":
                    delta = event.get("delta") or {}
                    index = event.get("index")
                    if delta.get("type") == "text_delta" and delta.get("text"):
                        text_seen = True
                        self.last_text += delta["text"]
                        yield text_chunk(delta["text"])
                    elif delta.get("type") == "input_json_delta" and index in blocks:
                        blocks[index]["json"] += delta.get("partial_json", "")
                elif etype == "message_delta":
                    stop_reason = (event.get("delta") or {}).get("stop_reason") or stop_reason
                    for key, value in (event.get("usage") or {}).items():
                        if value is not None:
                            usage[key] = value
                elif etype == "message_stop":
                    if overage_error:
                        raise self._fail(overage_error, 402)
                    if stop_reason == "tool_use" and tool_blocks():
                        yield from self._end_with_tools(tool_blocks(), usage)
                        return
                    final_stop, final_usage = stop_reason, dict(usage)

            elif kind_name == "AssistantMessage":
                message_id = getattr(message, "message_id", None)
                if message_id and message_id in self._seen_stream_ids:
                    continue
                # Non-streaming fallback (Claude Code retries a stalled stream without
                # stream events): take the complete blocks.
                for block in message.content or []:
                    block_type = type(block).__name__
                    if block_type == "TextBlock" and block.text:
                        text_seen = True
                        self.last_text += block.text
                        yield text_chunk(block.text)
                    elif block_type == "ToolUseBlock":
                        fallback_tools.append(
                            {
                                "type": "tool_use",
                                "id": block.id,
                                "name": block.name,
                                "json": "",
                                "input": block.input,
                            }
                        )
                if getattr(message, "usage", None):
                    usage = dict(message.usage)
                if getattr(message, "stop_reason", None) == "tool_use" and fallback_tools:
                    yield from self._end_with_tools(fallback_tools, usage)
                    return

            elif kind_name == "RateLimitEvent":
                info = message.rate_limit_info
                raw = getattr(info, "raw", None) or {}
                served_from_overage = raw.get("isUsingOverage") or (
                    info.status == "rejected"
                    and info.overage_status in ("allowed", "allowed_warning")
                )
                if served_from_overage and not config.ALLOW_EXTRA_USAGE:
                    overage_error = (
                        "Claude Code reports this request was billed as extra usage (outside "
                        "your plan limits). Stopping; set PATCHPAL_CLAUDE_BRIDGE_ALLOW_EXTRA_USAGE"
                        "=true to continue on extra usage."
                    )
                elif info.status == "rejected":
                    resets = f" (resets at {info.resets_at})" if info.resets_at else ""
                    rejection = f"Claude plan usage limit reached: {info.rate_limit_type or 'limit'}{resets}."

            elif kind_name == "ResultMessage":
                if overage_error:
                    raise self._fail(overage_error, 402)
                if message.is_error or message.subtype != "success":
                    detail = (
                        message.result
                        or "; ".join(map(str, message.errors or []))
                        or message.subtype
                    )
                    status = 429 if rejection else (message.api_error_status or 500)
                    self.state = "idle"  # Claude Code reported and finished its turn
                    self.last_turn_failed = True
                    raise BridgeError(f"{rejection + ' ' if rejection else ''}{detail}", status)
                if not text_seen and message.result:
                    self.last_text += message.result
                    yield text_chunk(message.result)
                stop = final_stop or getattr(message, "stop_reason", None)
                self.state = "idle"
                yield final_chunk(
                    "length" if stop == "max_tokens" else "stop", final_usage or message.usage
                )
                return
            # SystemMessage, UserMessage (tool result echoes), task/hook events: nothing to do

    def _fail(self, message: str, status: int) -> BridgeError:
        self.state = "broken"
        return BridgeError(message, status)

    def _end_with_tools(self, tool_blocks: list[dict], usage: dict) -> Iterator[dict]:
        self.pending_ids = [b["id"] for b in tool_blocks]
        self.state = "awaiting_tools"
        for index, block in enumerate(tool_blocks):
            arguments = block.get("json") or json.dumps(block.get("input") or {})
            yield {
                "text": "",
                "tool_use": {
                    "id": block["id"],
                    "type": "function",
                    "function": {"name": strip_tool_prefix(block["name"]), "arguments": arguments},
                    "index": index,
                },
                "is_finished": False,
                "finish_reason": "",
                "usage": None,
                "index": 0,
            }
        yield final_chunk("tool_calls", usage)

    def _stderr_hint(self) -> str:
        tail = "".join(self._stderr_tail[-5:]).strip()
        return f" Claude Code stderr: {tail[-500:]}" if tail else ""


def model_for_cli(model: str) -> str:
    """``claude-bridge/claude-opus-5-5`` (or bare id) -> the id Claude Code expects."""
    prefix = f"{PROVIDER}/"
    return model[len(prefix) :] if model.startswith(prefix) else model
