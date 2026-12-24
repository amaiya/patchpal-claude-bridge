"""The LiteLLM provider: routes each PatchPal model call to a live Claude Code session.

PatchPal sends its whole history on every call, while a Claude Code session holds its own
copy. Before each call the pool looks for a session whose copy the new history extends:

- the session is waiting for tool results, and the history ends with PatchPal's results
  for exactly the tool calls the session returned -> hand the results back;
- the session finished its turn, and the history adds the assistant reply it produced plus
  new user message(s) -> send those on the same session.

Anything else (compaction rewrote the history, the model or system prompt changed, a
session was interrupted, the process restarted...) starts a fresh session that receives the
history flattened into its first prompt. That keeps PatchPal's history the source of truth,
at the cost of Claude Code's prompt cache and thinking for that one rebuild.

Calls without tools (PatchPal's compaction and summaries) run as isolated one-shot
sessions, so they never disturb a live conversation.
"""

from __future__ import annotations

import asyncio
import logging
import os
import threading
import time
from typing import Any, Iterator

from litellm import CustomLLM
from litellm.llms.custom_llm import CustomLLMError

from . import auth, loop
from .config import child_env, config
from .convert import (
    content_blocks,
    digest,
    field,
    fingerprint,
    mcp_tool_defs,
    rebuild_prompt,
    split_system,
    system_key,
    to_mcp_content,
    tool_calls_of,
)
from .session import BridgeError, BridgeSession, ClientFactory, model_for_cli

logger = logging.getLogger("patchpal_claude_bridge")

NO_RESULT = "[No tool result was recorded for this call.]"

RETRY_PROMPT = [
    {
        "type": "text",
        "text": "(The previous request failed with an error. Continue where you left off.)",
    }
]
"""Sent when PatchPal retries a call whose turn failed. PatchPal retries with the very same
messages (its streaming fallback, or the user asking again), and Claude Code's session
already holds them, so only a nudge is needed instead of a rebuild."""


def _tool_results(tail: list[Any], pending_ids: list[str]) -> dict[str, dict] | None:
    """Turn the messages after an assistant tool-call turn into results for its calls.

    ``tail`` must be tool messages, optionally followed by user messages (e.g. images
    PatchPal attaches after a tool result); those are appended to the last result so they
    reach Claude at the same point. Returns None if the tail doesn't fit.
    """
    results: dict[str, dict] = {}
    extra: list[dict] = []
    seen_user = False
    for message in tail:
        role = field(message, "role")
        if role == "tool" and not seen_user:
            call_id = field(message, "tool_call_id") or ""
            if call_id not in pending_ids:
                return None
            blocks = content_blocks(field(message, "content"))
            results[call_id] = {
                "content": to_mcp_content(blocks) or [{"type": "text", "text": "(no output)"}]
            }
        elif role == "user":
            seen_user = True
            extra += content_blocks(field(message, "content"))
        else:
            return None
    for call_id in pending_ids:
        results.setdefault(
            call_id, {"content": [{"type": "text", "text": NO_RESULT}], "is_error": True}
        )
    if extra and pending_ids:
        last = results[pending_ids[-1]]
        last["content"] = last["content"] + to_mcp_content(
            [{"type": "text", "text": "\n[Message from the user]\n"}] + extra
        )
    return results


class SessionPool:
    """Live Claude Code sessions, matched to PatchPal conversations by history prefix."""

    def __init__(self, client_factory: ClientFactory | None = None):
        self._client_factory = client_factory
        self._sessions: list[BridgeSession] = []
        self._lock = threading.Lock()
        self.blocked: str | None = None  # sticky stop (extra-usage guard)
        loop.on_shutdown(self.aclose_all)

    def _match(
        self, session: BridgeSession, key: tuple, conversation: list[Any], fps: list[tuple]
    ) -> tuple[str, Any] | None:
        if session.key != key or not session.usable:
            return None
        n = len(session.absorbed)
        if fps[:n] != session.absorbed:
            return None
        rest = conversation[n:]
        if session.state == "awaiting_tools":
            if not rest or set(c["id"] for c in tool_calls_of(rest[0])) != set(session.pending_ids):
                return None
            results = _tool_results(rest[1:], session.pending_ids)
            return ("deliver", results) if results is not None else None
        if session.state == "interrupted":
            # PatchPal drops a reply it was interrupted in, so only new user messages follow.
            if not rest or any(field(m, "role") != "user" for m in rest):
                return None
            return ("settle", self._user_blocks(rest))
        # idle
        if not rest and session.last_turn_failed:
            return ("query", RETRY_PROMPT)
        # expect our reply, then new user message(s)
        if rest and field(rest[0], "role") == "assistant" and not tool_calls_of(rest[0]):
            rest = rest[1:]
        elif session.last_text.strip():
            return None
        if not rest or any(field(m, "role") != "user" for m in rest):
            return None
        return ("query", self._user_blocks(rest))

    @staticmethod
    def _user_blocks(messages: list[Any]) -> list[dict]:
        blocks: list[dict] = []
        for message in messages:
            blocks += content_blocks(field(message, "content"))
        return blocks or [{"type": "text", "text": "[empty]"}]

    def _evict(self, keep: int) -> None:
        """Close dead sessions, then the least recently used ones beyond ``keep``."""
        for session in [s for s in self._sessions if s.state in ("broken", "closed")]:
            self._sessions.remove(session)
            session.close()
        idle = sorted((s for s in self._sessions if s.state != "busy"), key=lambda s: s.last_used)
        while len(self._sessions) > keep and idle:
            session = idle.pop(0)
            self._sessions.remove(session)
            session.close()

    def acquire(
        self, *, model: str, system_prompt: str, conversation: list[Any], tool_defs: list[dict]
    ) -> BridgeSession:
        """A session that is now producing the reply to ``conversation``."""
        key = (model, digest(system_key(system_prompt)), digest(tool_defs))
        fps = [fingerprint(m) for m in conversation]
        with self._lock:
            for session in self._sessions:
                match = self._match(session, key, conversation, fps)
                if match is None:
                    continue
                action, payload = match
                if action == "settle":
                    if not session.settle():
                        logger.debug("interrupted session did not settle; rebuilding")
                        continue
                    action = "query"
                logger.debug("continue session (%s), %d msgs", action, len(conversation))
                session.absorbed = fps
                if action == "deliver":
                    session.deliver_tool_results(payload)
                else:
                    session.send_prompt(payload)
                return session

            # A session that shares this conversation's opening message is the same
            # conversation diverging (interrupt, edit): it can't be continued, so drop it.
            for session in list(self._sessions):
                if session.key == key and session.absorbed[:1] == fps[:1]:
                    self._sessions.remove(session)
                    session.close()
            self._evict(config.MAX_SESSIONS - 1)
            logger.debug(
                "fresh session: model=%s msgs=%d tools=%d", model, len(conversation), len(tool_defs)
            )
            session = BridgeSession(
                model=model,
                system_prompt=system_prompt,
                tool_defs=tool_defs,
                key=key,
                cwd=os.getcwd(),
                client_factory=self._client_factory,
            )
            session.absorbed = fps
            self._sessions.append(session)
            session.start(rebuild_prompt(conversation))
            return session

    def isolated(
        self, *, model: str, system_prompt: str, conversation: list[Any]
    ) -> Iterator[dict]:
        """A one-shot session with no tools, closed when the reply is complete."""
        session = BridgeSession(
            model=model,
            system_prompt=system_prompt,
            tool_defs=[],
            key=("isolated",),
            cwd=os.getcwd(),
            client_factory=self._client_factory,
        )
        session.start(rebuild_prompt(conversation))
        try:
            yield from session.iter_turn()
        finally:
            session.close()

    def close_all(self) -> None:
        with self._lock:
            sessions, self._sessions = self._sessions, []
        for session in sessions:
            session.close()

    async def aclose_all(self) -> None:
        sessions, self._sessions = self._sessions, []
        await asyncio.gather(*(s.aclose() for s in sessions), return_exceptions=True)

    @property
    def sessions(self) -> list[BridgeSession]:
        return list(self._sessions)


class ClaudeBridgeLLM(CustomLLM):
    """LiteLLM ``CustomLLM`` for ``claude-bridge/<model>``."""

    def __init__(self, client_factory: ClientFactory | None = None, check_auth: bool = True):
        super().__init__()
        self.pool = SessionPool(client_factory)
        self.check_auth = check_auth

    # -- core -----------------------------------------------------------------

    def _chunks(self, model: str, messages: list[Any], optional_params: Any) -> Iterator[dict]:
        if self.pool.blocked and not config.ALLOW_EXTRA_USAGE:
            raise CustomLLMError(status_code=402, message=self.pool.blocked)
        try:
            if self.check_auth:
                auth.ensure_subscription_login(child_env())
            system_prompt, conversation = split_system(list(messages))
            tools = (optional_params or {}).get("tools")
            tool_defs = mcp_tool_defs(tools)
            cc_model = model_for_cli(model)
            if not tool_defs:
                yield from self.pool.isolated(
                    model=cc_model, system_prompt=system_prompt, conversation=conversation
                )
                return
            session = self.pool.acquire(
                model=cc_model,
                system_prompt=system_prompt,
                conversation=conversation,
                tool_defs=tool_defs,
            )
            yield from session.iter_turn()
        except auth.BridgeAuthError as e:
            raise CustomLLMError(status_code=401, message=str(e)) from e
        except BridgeError as e:
            if e.status_code == 402:
                self.pool.blocked = str(e)
            raise CustomLLMError(status_code=e.status_code, message=str(e)) from e

    # -- LiteLLM interface ----------------------------------------------------

    def streaming(self, model: str, messages: list, *args: Any, **kwargs: Any) -> Iterator[dict]:
        yield from self._chunks(model, messages, kwargs.get("optional_params"))

    def completion(self, model: str, messages: list, *args: Any, **kwargs: Any) -> Any:
        from litellm.types.utils import ChatCompletionMessageToolCall, Function, Usage

        response = kwargs["model_response"]
        text, calls, finish, usage = "", [], "stop", None
        for chunk in self._chunks(model, messages, kwargs.get("optional_params")):
            text += chunk.get("text") or ""
            tool_use = chunk.get("tool_use")
            if tool_use:
                calls.append(
                    ChatCompletionMessageToolCall(
                        id=tool_use["id"],
                        type="function",
                        function=Function(
                            name=tool_use["function"]["name"],
                            arguments=tool_use["function"]["arguments"],
                        ),
                    )
                )
            if chunk.get("is_finished"):
                finish = chunk.get("finish_reason") or finish
                usage = chunk.get("usage")
        message = response.choices[0].message
        message.content = text or None
        message.tool_calls = calls or None
        response.choices[0].finish_reason = finish
        response.model = model
        response.created = int(time.time())
        if usage:
            response.usage = Usage(
                prompt_tokens=usage["prompt_tokens"],
                completion_tokens=usage["completion_tokens"],
                total_tokens=usage["total_tokens"],
            )
            for name in ("cache_read_input_tokens", "cache_creation_input_tokens"):
                if usage.get(name):
                    setattr(response.usage, name, usage[name])
        return response

    async def acompletion(self, model: str, messages: list, *args: Any, **kwargs: Any) -> Any:
        return await asyncio.to_thread(self.completion, model, messages, *args, **kwargs)

    async def astreaming(self, model: str, messages: list, *args: Any, **kwargs: Any):
        chunks = await asyncio.to_thread(
            lambda: list(self._chunks(model, messages, kwargs.get("optional_params")))
        )
        for chunk in chunks:
            yield chunk
