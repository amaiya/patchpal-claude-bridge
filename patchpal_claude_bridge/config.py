"""Settings for the bridge, all read from ``PATCHPAL_CLAUDE_BRIDGE_*`` environment variables.

Read on every access (not cached at import) so tests can use ``monkeypatch.setenv``.
"""

from __future__ import annotations

import os
from pathlib import Path

PROVIDER = "claude-bridge"
"""LiteLLM provider prefix: ``claude-bridge/<claude model id>``."""

MCP_SERVER_NAME = "patchpal"
"""Name of the in-process MCP server; Claude Code calls our tools ``mcp__patchpal__<name>``."""

MCP_TOOL_PREFIX = f"mcp__{MCP_SERVER_NAME}__"

# Applied to every Claude Code subprocess. Ported from pi-claude-bridge (src/cc-child.ts),
# which documents each one; in short:
# - claude.ai cloud MCP servers stay out (PatchPal serves its own tools)
# - Claude Code must not compact its copy of the conversation (PatchPal owns compaction)
# - no update checks / telemetry / nonessential traffic from the child
# - no "continue from where you left off", silent-turn or token-countdown reminders that
#   PatchPal never asked for and the user never sees
# - long tool descriptions aren't cut at 4096 chars
CC_CHILD_ENV = {
    "ENABLE_CLAUDEAI_MCP_SERVERS": "0",
    "DISABLE_AUTO_COMPACT": "1",
    "CLAUDE_CODE_ELEGANT_MEADOW": "0",
    "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC": "1",
    "CLAUDE_CODE_RESUME_INTERRUPTED_TURN_MAX_AGE_MS": "1",
    "CLAUDE_CODE_SILENT_TURN_REMINDER": "0",
    "CLAUDE_CODE_TOTAL_TOKENS_REMINDER": "off",
    "CLAUDE_CODE_MAX_MCP_DESCRIPTION_LENGTH": "16384",
}

# Variables that would make Claude Code authenticate (and bill) some other way than the
# subscription login. PatchPal users commonly export ANTHROPIC_API_KEY for anthropic/
# models, and Claude Code prefers it over the login, so without this the bridge would
# quietly bill the API account. An empty value is treated as unset by Claude Code.
AUTH_OVERRIDE_VARS = (
    "ANTHROPIC_API_KEY",
    "ANTHROPIC_AUTH_TOKEN",
    "ANTHROPIC_BASE_URL",
    "CLAUDE_CODE_USE_BEDROCK",
    "CLAUDE_CODE_USE_VERTEX",
    "CLAUDE_CODE_USE_FOUNDRY",
)

# Claude Code must not load its own context files on top of PatchPal's (PatchPal already
# reads MEMORY.md / AGENTS.md / CLAUDE.md into its system prompt).
CLAUDE_MD_EXCLUDES = ["**/CLAUDE.md", "**/AGENTS.md", "**/.claude/rules/**"]


def _bool(name: str, default: bool = False) -> bool:
    value = os.getenv(name)
    if value is None or value == "":
        return default
    return value.strip().lower() in ("1", "true", "yes", "on")


def _int(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, ""))
    except ValueError:
        return default


class Config:
    @property
    def SYSTEM_PROMPT(self) -> str:  # noqa: N802
        """``claude_code`` (default): Claude Code's prompt first, PatchPal's appended.
        ``patchpal``: PatchPal's prompt only."""
        value = os.getenv("PATCHPAL_CLAUDE_BRIDGE_SYSTEM_PROMPT", "claude_code").strip().lower()
        return "patchpal" if value == "patchpal" else "claude_code"

    @property
    def USER_SETTINGS(self) -> bool:  # noqa: N802
        """Load ``~/.claude/settings.json`` (its hooks and plugins then run). Off by default.
        Project ``.claude/settings*.json`` is never loaded."""
        return _bool("PATCHPAL_CLAUDE_BRIDGE_USER_SETTINGS", False)

    @property
    def CLI_PATH(self) -> str | None:  # noqa: N802
        """Claude Code executable. Default: the one bundled with claude-agent-sdk."""
        return os.getenv("PATCHPAL_CLAUDE_BRIDGE_CLI") or None

    @property
    def ALLOW_API_BILLING(self) -> bool:  # noqa: N802
        """Run even when Claude Code is logged in with an API key / Console account
        (billed per token) instead of a Claude subscription."""
        return _bool("PATCHPAL_CLAUDE_BRIDGE_ALLOW_API_BILLING", False)

    @property
    def ALLOW_EXTRA_USAGE(self) -> bool:  # noqa: N802
        """Keep going when Claude Code reports the turn was billed as extra usage
        (overage) rather than drawn from plan limits."""
        return _bool("PATCHPAL_CLAUDE_BRIDGE_ALLOW_EXTRA_USAGE", False)

    @property
    def INHERIT_AUTH_ENV(self) -> bool:  # noqa: N802
        """Pass ANTHROPIC_API_KEY / ANTHROPIC_BASE_URL / Bedrock / Vertex variables through
        to Claude Code (off by default, see AUTH_OVERRIDE_VARS)."""
        return _bool("PATCHPAL_CLAUDE_BRIDGE_INHERIT_AUTH_ENV", False)

    @property
    def EFFORT(self) -> str | None:  # noqa: N802
        """Claude Code effort level: low, medium, high, xhigh or max. Default: Claude Code's."""
        value = os.getenv("PATCHPAL_CLAUDE_BRIDGE_EFFORT", "").strip().lower()
        return value if value in ("low", "medium", "high", "xhigh", "max") else None

    @property
    def MAX_SESSIONS(self) -> int:  # noqa: N802
        """Claude Code processes kept alive at once (one per active conversation)."""
        return max(1, _int("PATCHPAL_CLAUDE_BRIDGE_MAX_SESSIONS", 3))

    @property
    def TIMEOUT(self) -> int:  # noqa: N802
        """Seconds to wait for Claude Code's next event before giving up on a turn."""
        return max(10, _int("PATCHPAL_CLAUDE_BRIDGE_TIMEOUT", 600))

    @property
    def DEBUG(self) -> bool:  # noqa: N802
        return _bool("PATCHPAL_CLAUDE_BRIDGE_DEBUG", False)

    @property
    def DEBUG_PATH(self) -> Path:  # noqa: N802
        default = Path.home() / ".patchpal" / "claude-bridge.log"
        return Path(os.getenv("PATCHPAL_CLAUDE_BRIDGE_DEBUG_PATH") or default)


config = Config()


def child_env() -> dict[str, str]:
    """Overrides for the Claude Code subprocess (layered on the inherited environment)."""
    env: dict[str, str] = {}
    if not config.INHERIT_AUTH_ENV:
        env.update({name: "" for name in AUTH_OVERRIDE_VARS})
    env.update(CC_CHILD_ENV)
    return env
