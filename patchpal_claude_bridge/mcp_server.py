"""In-process MCP server that exposes PatchPal's tools to Claude Code.

Claude Code never runs a tool itself here: it runs with ``tools=[]`` (no built-ins), and
every tool it can call is one of PatchPal's, served by this server. A call is handed to the
bridge, which returns it to PatchPal as an ordinary tool call; PatchPal asks for
permission, runs it and logs it, and the result travels back through the parked handler.

Claude Code stamps each ``tools/call`` with ``_meta["claudecode/toolUseId"]``, the id of the
tool_use block it came from. That is the only reliable way to pair a call with its result
(Claude Code does not promise to call tools in block order). It is a Claude Code extension,
not part of MCP; pi-claude-bridge relies on it the same way.

Handlers are registered on a lowlevel ``Server`` (decorators on mcp 1.x, constructor
callbacks on 2.x, as in the SDK's own _mcp_compat) rather than through the SDK's ``@tool``
helper, which hides the request metadata and validates arguments. PatchPal validates its
own tool arguments, and a rejection here would strand the call.
"""

from __future__ import annotations

from typing import Any, Awaitable, Callable

import mcp.types
from mcp.server import Server

TOOL_USE_ID_META = "claudecode/toolUseId"

MCP_MAJOR = 2 if hasattr(mcp.types, "jsonrpc_message_adapter") else 1

ToolHandler = Callable[[str, "str | None", dict], Awaitable[dict]]


def _meta_tool_use_id(meta: Any) -> str | None:
    if meta is None:
        return None
    if not isinstance(meta, dict):
        extra = getattr(meta, "model_extra", None) or {}
        dump = getattr(meta, "model_dump", None)
        meta = {**(dump(by_alias=True) if dump else {}), **extra}
    value = meta.get(TOOL_USE_ID_META)
    return value if isinstance(value, str) and value else None


def _result(raw: dict) -> mcp.types.CallToolResult:
    content = raw.get("content") or [{"type": "text", "text": "(no output)"}]
    return mcp.types.CallToolResult.model_validate(
        {"content": content, "isError": bool(raw.get("is_error"))}
    )


def build_tool_server(name: str, tool_defs: list[dict], handler: ToolHandler) -> Server:
    """A lowlevel MCP server listing ``tool_defs`` and routing calls to ``handler``.

    ``handler(tool_name, tool_use_id, arguments)`` returns ``{"content": [...], "is_error"}``.
    """
    tools = [mcp.types.Tool.model_validate(d) for d in tool_defs]

    if MCP_MAJOR >= 2:

        async def on_list_tools(ctx: Any, params: Any) -> mcp.types.ListToolsResult:
            return mcp.types.ListToolsResult(tools=tools)

        async def on_call_tool(ctx: Any, params: Any) -> mcp.types.CallToolResult:
            tool_use_id = _meta_tool_use_id(getattr(params, "meta", None))
            return _result(await handler(params.name, tool_use_id, params.arguments or {}))

        server: Any = Server
        return server(name, version="1.0.0", on_list_tools=on_list_tools, on_call_tool=on_call_tool)

    legacy: Any = Server(name, version="1.0.0")

    async def list_tools() -> list[mcp.types.Tool]:
        return tools

    async def call_tool(tool_name: str, arguments: dict) -> mcp.types.CallToolResult:
        try:
            meta = legacy.request_context.meta
        except LookupError:
            meta = None
        return _result(await handler(tool_name, _meta_tool_use_id(meta), arguments or {}))

    legacy.list_tools()(list_tools)
    legacy.call_tool(validate_input=False)(call_tool)
    return legacy
