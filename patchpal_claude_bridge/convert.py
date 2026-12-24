"""Pure conversion helpers between PatchPal/LiteLLM (OpenAI chat format) and Claude Code.

Nothing here touches the SDK or a subprocess, so all of it is unit-testable.
"""

from __future__ import annotations

import hashlib
import json
import re
from typing import Any, Iterable

from .config import MCP_TOOL_PREFIX

_DATA_URL = re.compile(r"^data:(?P<mime>[\w.+/-]+);base64,(?P<data>.+)$", re.S)


def field(obj: Any, key: str, default: Any = None) -> Any:
    """Read ``key`` from a dict or an object (LiteLLM hands back both)."""
    if isinstance(obj, dict):
        return obj.get(key, default)
    return getattr(obj, key, default)


# ---------------------------------------------------------------------------
# Content
# ---------------------------------------------------------------------------


def content_blocks(content: Any) -> list[dict[str, str]]:
    """Normalize message content to ``{"type": "text", "text"}`` and
    ``{"type": "image", "media_type", "data"}`` blocks.

    Accepts a string, OpenAI-style content parts (``text`` / ``image_url``), Anthropic-style
    image blocks, or None. ``cache_control`` markers PatchPal adds are dropped.
    """
    if content is None:
        return []
    if isinstance(content, str):
        return [{"type": "text", "text": content}] if content else []
    blocks: list[dict[str, str]] = []
    for part in content if isinstance(content, list) else [content]:
        if isinstance(part, str):
            if part:
                blocks.append({"type": "text", "text": part})
            continue
        kind = field(part, "type")
        if kind == "text":
            text = field(part, "text") or ""
            if text:
                blocks.append({"type": "text", "text": text})
        elif kind == "image_url":
            image_url = field(part, "image_url")
            url = image_url if isinstance(image_url, str) else field(image_url, "url", "")
            match = _DATA_URL.match(url or "")
            if match:
                blocks.append(
                    {"type": "image", "media_type": match["mime"], "data": match["data"].strip()}
                )
            elif url:
                blocks.append({"type": "text", "text": f"[image: {url}]"})
        elif kind == "image":
            source = field(part, "source") or {}
            data = field(source, "data")
            if data:
                media_type = field(source, "media_type") or "image/png"
                blocks.append({"type": "image", "media_type": media_type, "data": data})
        elif kind:
            blocks.append({"type": "text", "text": f"[{kind}]"})
    return blocks


def content_text(content: Any) -> str:
    """Text of message content, without image data (never ``str()`` a content list)."""
    return "\n".join(b["text"] for b in content_blocks(content) if b["type"] == "text")


def to_claude_content(blocks: Iterable[dict[str, str]]) -> list[dict[str, Any]]:
    """Normalized blocks -> Anthropic Messages content blocks (for a Claude Code prompt)."""
    out: list[dict[str, Any]] = []
    for block in blocks:
        if block["type"] == "image":
            out.append(
                {
                    "type": "image",
                    "source": {
                        "type": "base64",
                        "media_type": block["media_type"],
                        "data": block["data"],
                    },
                }
            )
        elif block.get("text"):
            out.append({"type": "text", "text": block["text"]})
    return out


def to_mcp_content(blocks: Iterable[dict[str, str]]) -> list[dict[str, Any]]:
    """Normalized blocks -> MCP tool-result content."""
    out: list[dict[str, Any]] = []
    for block in blocks:
        if block["type"] == "image":
            out.append({"type": "image", "data": block["data"], "mimeType": block["media_type"]})
        elif block.get("text"):
            out.append({"type": "text", "text": block["text"]})
    return out


# ---------------------------------------------------------------------------
# Tool calls and schemas
# ---------------------------------------------------------------------------


def tool_calls_of(message: Any) -> list[dict[str, str]]:
    """An assistant message's tool calls as ``{"id", "name", "arguments"}`` dicts."""
    calls = []
    for call in field(message, "tool_calls") or []:
        function = field(call, "function") or {}
        calls.append(
            {
                "id": field(call, "id") or "",
                "name": field(function, "name") or "",
                "arguments": field(function, "arguments") or "",
            }
        )
    return calls


def strip_tool_prefix(name: str) -> str:
    """``mcp__patchpal__read_file`` -> ``read_file``."""
    return name[len(MCP_TOOL_PREFIX) :] if name.startswith(MCP_TOOL_PREFIX) else name


_COMBINATORS = ("anyOf", "oneOf", "allOf")


def _flatten_root_combinators(schema: dict[str, Any]) -> tuple[dict[str, Any], str | None]:
    """Claude Code drops a tool whose input schema has a top-level anyOf/oneOf/allOf, so
    advertise a flat object instead (root properties win, root ``required`` stays, allOf
    requirements join it) and restate the lost constraint for the description.
    Same approach as pi-claude-bridge's mcp-server.ts."""
    present = [key for key in _COMBINATORS if key in schema]
    if not present:
        return schema, None
    flat = {k: v for k, v in schema.items() if k not in _COMBINATORS}
    properties: dict[str, Any] = dict(schema.get("properties") or {})
    required: list[str] = list(schema.get("required") or [])
    for key in present:
        for branch in schema.get(key) or []:
            if not isinstance(branch, dict):
                continue
            for prop, value in (branch.get("properties") or {}).items():
                properties.setdefault(prop, value)
            if key == "allOf":
                required += [r for r in branch.get("required") or [] if r not in required]
    flat.update({"type": "object", "properties": properties})
    if required:
        flat["required"] = required
    else:
        flat.pop("required", None)
    if "anyOf" in present or "oneOf" in present:
        rule = "exactly one" if "oneOf" in present else "at least one"
        note = (
            f"Input constraint: provide parameters for {rule} of the documented parameter groups."
        )
    else:
        note = "Input constraint: all listed parameters apply together."
    return flat, note


def mcp_tool_defs(tools: list[Any] | None) -> list[dict[str, Any]]:
    """OpenAI-style function tools -> MCP tool definitions (name, description, inputSchema)."""
    defs = []
    for tool in tools or []:
        function = field(tool, "function") or tool
        name = field(function, "name")
        if not name:
            continue
        schema = field(function, "parameters") or {"type": "object", "properties": {}}
        if not isinstance(schema, dict) or schema.get("type") != "object":
            schema = {"type": "object", "properties": {}}
        schema, note = _flatten_root_combinators(dict(schema))
        description = field(function, "description") or ""
        defs.append(
            {
                "name": name,
                "description": "\n\n".join(x for x in (note, description) if x),
                "inputSchema": schema,
            }
        )
    return defs


def digest(value: Any) -> str:
    """Stable short digest of JSON-able data (or a string)."""
    raw = value if isinstance(value, str) else json.dumps(value, sort_keys=True, default=str)
    return hashlib.sha256(raw.encode("utf-8", "replace")).hexdigest()[:16]


# ---------------------------------------------------------------------------
# History
# ---------------------------------------------------------------------------


def split_system(messages: list[Any]) -> tuple[str, list[Any]]:
    """Leading system message(s) -> one system prompt; the rest is the conversation."""
    system_parts = []
    index = 0
    while index < len(messages) and field(messages[index], "role") == "system":
        system_parts.append(content_text(field(messages[index], "content")))
        index += 1
    return "\n\n".join(p for p in system_parts if p), list(messages[index:])


# PatchPal ends its system message with today's date (patchpal/agent/function_calling.py,
# _get_current_datetime_message). Claude Code puts the current date in its own context, so
# a new day must not count as a changed system prompt (that would rebuild the session).
_DATE_BLOCK = re.compile(r"\s*## Current Date\nToday is [^\n]*\.\s*$")


def system_key(system_prompt: str) -> str:
    """The part of the system prompt that decides whether a session can be continued."""
    return _DATE_BLOCK.sub("", system_prompt)


def _blocks_digest(content: Any) -> str:
    return digest(
        [[b["type"], b.get("text") or b.get("data", "")] for b in content_blocks(content)]
    )


def fingerprint(message: Any) -> tuple:
    """What identifies a message for matching PatchPal's history to a live session.

    Tool results are identified by their call id only: PatchPal may prune old tool output
    in place, and Claude Code still holding the full output is harmless. Assistant turns
    with tool calls are identified by the call ids (unique per call).
    """
    role = field(message, "role")
    if role == "tool":
        return ("tool", field(message, "tool_call_id") or "")
    if role == "assistant":
        calls = tool_calls_of(message)
        if calls:
            return ("assistant_tools", tuple(c["id"] for c in calls))
        text = " ".join(content_text(field(message, "content")).split())
        return ("assistant", digest(text))
    return (role or "user", _blocks_digest(field(message, "content")))


def _tool_name_for(call_id: str, conversation: list[Any]) -> str:
    for message in conversation:
        for call in tool_calls_of(message):
            if call["id"] == call_id:
                return call["name"]
    return "tool"


HISTORY_PREAMBLE = (
    "The conversation below was carried over from earlier in this PatchPal session. "
    "Tool calls shown in it were already executed and their results are included. "
    "Continue from where it leaves off; do not repeat work that is already done."
)


def flatten_history(conversation: list[Any]) -> list[dict[str, str]]:
    """Render a conversation (no system messages) as normalized blocks for one prompt.

    Used when a fresh Claude Code session has to pick up a PatchPal history it has not seen
    (after compaction, a restart, a model change...). Images are kept in place.
    """
    blocks: list[dict[str, str]] = []

    def text(value: str) -> None:
        if blocks and blocks[-1]["type"] == "text":
            blocks[-1]["text"] += value
        else:
            blocks.append({"type": "text", "text": value})

    def add_content(content: Any) -> None:
        for block in content_blocks(content):
            if block["type"] == "image":
                blocks.append(dict(block))
            else:
                text(block["text"])

    text(f"{HISTORY_PREAMBLE}\n\n<conversation_history>\n")
    for message in conversation:
        role = field(message, "role")
        if role == "tool":
            name = _tool_name_for(field(message, "tool_call_id") or "", conversation)
            text(f"\n[tool result: {name}]\n")
            add_content(field(message, "content"))
            text("\n")
        elif role == "assistant":
            body = content_text(field(message, "content")).strip()
            if body:
                text(f"\n[assistant]\n{body}\n")
            for call in tool_calls_of(message):
                text(f"\n[assistant called tool] {call['name']}({call['arguments']})\n")
        else:
            text(f"\n[{role or 'user'}]\n")
            add_content(field(message, "content"))
            text("\n")
    text("\n</conversation_history>\n")
    return blocks


def rebuild_prompt(conversation: list[Any]) -> list[dict[str, str]]:
    """Prompt blocks that start a fresh Claude Code session at the end of ``conversation``.

    A conversation that is just one user message is sent as-is. Otherwise earlier history
    is flattened and the last user message (if the conversation ends with one) follows it.
    """
    if len(conversation) == 1 and field(conversation[0], "role") == "user":
        return content_blocks(field(conversation[0], "content")) or [
            {"type": "text", "text": "[empty]"}
        ]
    tail: list[Any] = []
    history = list(conversation)
    while history and field(history[-1], "role") == "user":
        tail.insert(0, history.pop())
    blocks = flatten_history(history) if history else []
    if tail:
        for message in tail:
            blocks += content_blocks(field(message, "content"))
    else:
        blocks.append(
            {"type": "text", "text": "Continue the task using the latest tool results above."}
        )
    return blocks or [{"type": "text", "text": "[empty]"}]
