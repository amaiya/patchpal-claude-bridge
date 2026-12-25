"""A scripted stand-in for ClaudeSDKClient.

It emits the same SDK message types Claude Code does (StreamEvent / AssistantMessage /
ResultMessage / RateLimitEvent) and calls tools through the bridge's *real* MCP server over
mcp's in-memory transport, stamping ``_meta["claudecode/toolUseId"]`` like Claude Code.

A script is a function ``(prompt_blocks, turn_index) -> list[Step]``; each Step is one API
message. Steps with tool calls wait for PatchPal's results before the next step runs.
"""

from __future__ import annotations

import asyncio
import itertools
from contextlib import AsyncExitStack
from dataclasses import dataclass, field
from typing import Any, Callable

from claude_agent_sdk.types import (
    AssistantMessage,
    RateLimitEvent,
    RateLimitInfo,
    ResultMessage,
    StreamEvent,
    TextBlock,
    ToolUseBlock,
)

_ids = itertools.count(1)


@dataclass
class Tool:
    name: str
    arguments: dict
    id: str = field(default_factory=lambda: f"toolu_{next(_ids):04d}")


@dataclass
class Step:
    text: str = ""
    tools: list[Tool] = field(default_factory=list)
    stop_reason: str | None = None  # default: tool_use if tools else end_turn
    overage: bool = False  # emit a rate_limit_event reporting extra usage
    result_error: str | None = None  # finish the turn with an error result
    hang: bool = False  # stall mid-reply (after the text) until interrupted
    eager_tools: bool = False  # like Claude Code's streaming tool execution: start each
    # tool as soon as its block stops, while later blocks are still streaming


Script = Callable[[list[dict], int], list[Step]]


def _event(event: dict) -> StreamEvent:
    return StreamEvent(uuid=f"u{next(_ids)}", session_id="fake", event=event)


class McpConnection:
    """An MCP client session connected in memory to the bridge's server."""

    def __init__(self, server: Any):
        self.server = server
        self._stack = AsyncExitStack()

    async def __aenter__(self) -> "McpConnection":
        from mcp.client.session import ClientSession
        from mcp.shared.memory import create_client_server_memory_streams

        client_streams, server_streams = await self._stack.enter_async_context(
            create_client_server_memory_streams()
        )
        self._server_task = asyncio.ensure_future(
            self.server.run(
                server_streams[0],
                server_streams[1],
                self.server.create_initialization_options(),
                raise_exceptions=True,
            )
        )
        self.session = await self._stack.enter_async_context(
            ClientSession(client_streams[0], client_streams[1])
        )
        await self.session.initialize()
        return self

    async def __aexit__(self, *exc: Any) -> None:
        self._server_task.cancel()
        try:
            await self._stack.aclose()
        except BaseException:
            pass

    async def list_tools(self) -> list:
        return (await self.session.list_tools()).tools

    async def call(self, name: str, tool_use_id: str | None, arguments: dict):
        meta = {"claudecode/toolUseId": tool_use_id} if tool_use_id else None
        return await self.session.call_tool(name, arguments, meta=meta)


class FakeClient:
    def __init__(self, options: Any, script: Script, registry: "FakeRegistry"):
        self.options = options
        self.script = script
        self.registry = registry
        self.prompts: list[list[dict]] = []
        self.tool_results: dict[str, Any] = {}
        self.closed = False
        self._out: asyncio.Queue = asyncio.Queue()
        self._tasks: list[asyncio.Task] = []
        self.mcp: McpConnection | None = None

    async def __aenter__(self) -> "FakeClient":
        servers = self.options.mcp_servers or {}
        if servers:
            self.mcp = await McpConnection(servers["patchpal"]["instance"]).__aenter__()
        return self

    async def __aexit__(self, *exc: Any) -> None:
        self.closed = True
        for task in self._tasks:
            task.cancel()
        if self.mcp is not None:
            await self.mcp.__aexit__()
        await self._out.put(None)

    async def query(self, prompt: Any) -> None:
        messages = [m async for m in prompt]
        content = messages[0]["message"]["content"]
        self.prompts.append(content)
        steps = self.script(content, len(self.prompts) - 1)
        self._tasks.append(asyncio.ensure_future(self._play(steps)))

    async def receive_messages(self):
        while True:
            message = await self._out.get()
            if message is None:
                return
            yield message

    async def interrupt(self) -> None:
        """Like Claude Code: abort a running turn with one error result; no-op when idle."""
        self.registry.interrupts += 1
        running = [t for t in self._tasks if not t.done()]
        if not running or not self.registry.settle_on_interrupt:
            return
        for task in running:
            task.cancel()
        await self._emit(
            ResultMessage(
                subtype="error_during_execution",
                duration_ms=1,
                duration_api_ms=1,
                is_error=True,
                num_turns=1,
                session_id="fake",
                result="[Request interrupted by user]",
            )
        )

    async def _emit(self, message: Any) -> None:
        await self._out.put(message)

    async def _call_tool(self, tool: Tool) -> None:
        self.tool_results[tool.id] = await self.mcp.call(tool.name, tool.id, tool.arguments)

    async def _play(self, steps: list[Step]) -> None:
        last_text = ""
        for step in steps:
            message_id = f"msg_{next(_ids):04d}"
            await self._emit(
                _event(
                    {
                        "type": "message_start",
                        "message": {
                            "id": message_id,
                            "usage": {"input_tokens": 10, "cache_read_input_tokens": 90},
                        },
                    }
                )
            )
            index = 0
            content: list = []
            if step.text:
                await self._emit(
                    _event(
                        {
                            "type": "content_block_start",
                            "index": index,
                            "content_block": {"type": "text", "text": ""},
                        }
                    )
                )
                half = len(step.text) // 2
                for piece in (step.text[:half], step.text[half:]):
                    if piece:
                        await self._emit(
                            _event(
                                {
                                    "type": "content_block_delta",
                                    "index": index,
                                    "delta": {"type": "text_delta", "text": piece},
                                }
                            )
                        )
                await self._emit(_event({"type": "content_block_stop", "index": index}))
                content.append(TextBlock(text=step.text))
                last_text = step.text
                index += 1
            if step.hang:
                await asyncio.Event().wait()  # until interrupt() cancels this task
            eager: list[asyncio.Task] = []
            for tool in step.tools:
                import json

                await self._emit(
                    _event(
                        {
                            "type": "content_block_start",
                            "index": index,
                            "content_block": {
                                "type": "tool_use",
                                "id": tool.id,
                                "name": f"mcp__patchpal__{tool.name}",
                                "input": {},
                            },
                        }
                    )
                )
                raw = json.dumps(tool.arguments)
                for piece in (raw[: len(raw) // 2], raw[len(raw) // 2 :]):
                    await self._emit(
                        _event(
                            {
                                "type": "content_block_delta",
                                "index": index,
                                "delta": {"type": "input_json_delta", "partial_json": piece},
                            }
                        )
                    )
                await self._emit(_event({"type": "content_block_stop", "index": index}))
                if step.eager_tools:
                    eager.append(asyncio.ensure_future(self._call_tool(tool)))
                    await asyncio.sleep(0.05)  # let the call reach the bridge mid-message
                content.append(
                    ToolUseBlock(
                        id=tool.id, name=f"mcp__patchpal__{tool.name}", input=tool.arguments
                    )
                )
                index += 1
            stop = step.stop_reason or ("tool_use" if step.tools else "end_turn")
            await self._emit(
                _event(
                    {
                        "type": "message_delta",
                        "delta": {"stop_reason": stop},
                        "usage": {"output_tokens": 7},
                    }
                )
            )
            await self._emit(_event({"type": "message_stop"}))
            await self._emit(
                AssistantMessage(
                    content=content, model="fake", message_id=message_id, stop_reason=stop
                )
            )
            if step.overage:
                await self._emit(
                    RateLimitEvent(
                        rate_limit_info=RateLimitInfo(
                            status="allowed_warning", raw={"isUsingOverage": True}
                        ),
                        uuid="rl",
                        session_id="fake",
                    )
                )
            if step.result_error:
                await self._emit(
                    ResultMessage(
                        subtype="success",
                        duration_ms=1,
                        duration_api_ms=1,
                        is_error=True,
                        num_turns=1,
                        session_id="fake",
                        result=step.result_error,
                    )
                )
                return
            if eager:
                await asyncio.gather(*eager)
                continue
            for tool in step.tools:  # Claude Code runs (non-read-only) MCP tools one at a time
                await self._call_tool(tool)
        await self._emit(
            ResultMessage(
                subtype="success",
                duration_ms=1,
                duration_api_ms=1,
                is_error=False,
                num_turns=1,
                session_id="fake",
                result=last_text,
                usage={"input_tokens": 10, "output_tokens": 7},
            )
        )


class FakeRegistry:
    """Client factory that records every client the bridge creates."""

    def __init__(self, script: Script):
        self.script = script
        self.clients: list[FakeClient] = []
        self.interrupts = 0
        self.settle_on_interrupt = True  # False: an interrupted turn never reports back

    def __call__(self, options: Any) -> FakeClient:
        client = FakeClient(options, self.script, self)
        self.clients.append(client)
        return client


def prompt_text(blocks: list[dict]) -> str:
    return "".join(b.get("text", "") for b in blocks if b.get("type") == "text")
