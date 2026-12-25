"""Find the Claude Code executable and check how it is logged in.

The bridge exists to run PatchPal on a Claude *subscription*. Claude Code can just as well
be logged in with an API key or a Console account (billed per token), so before the first
session the bridge asks ``claude auth status`` and refuses to start on such a login unless
``PATCHPAL_CLAUDE_BRIDGE_ALLOW_API_BILLING=true``.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import threading
from pathlib import Path
from typing import Any

from .config import config

_lock = threading.Lock()
_checked: dict[str, Any] | None = None
_failure: Exception | None = None


class BridgeAuthError(RuntimeError):
    """Claude Code is not logged in the way the bridge requires."""


def cli_location() -> tuple[str | None, str]:
    """``(path, source)`` of the Claude Code executable: PATCHPAL_CLAUDE_BRIDGE_CLI, else the
    SDK's bundled copy, else ``claude`` on PATH. A None path lets the SDK report its own error."""
    if config.CLI_PATH:
        return config.CLI_PATH, "from PATCHPAL_CLAUDE_BRIDGE_CLI"
    try:
        import claude_agent_sdk

        name = "claude.exe" if sys.platform == "win32" else "claude"
        bundled = Path(claude_agent_sdk.__file__).parent / "_bundled" / name
        if bundled.is_file():
            return str(bundled), "bundled with claude-agent-sdk"
    except ImportError:
        pass
    return shutil.which("claude"), "from PATH"


def cli_path() -> str | None:
    """The Claude Code executable (see ``cli_location``)."""
    return cli_location()[0]


NOT_FOUND = (
    "Claude Code executable not found. Install claude-agent-sdk (it bundles Claude Code) "
    "or set PATCHPAL_CLAUDE_BRIDGE_CLI."
)


def merged_env(env_overrides: dict[str, str]) -> dict[str, str]:
    """The inherited environment with the bridge's overrides applied ("" removes a variable)."""
    env = {k: v for k, v in os.environ.items() if k != "CLAUDECODE"}
    for key, value in env_overrides.items():
        if value == "":
            env.pop(key, None)
        else:
            env[key] = value
    return env


def auth_status(env_overrides: dict[str, str], timeout: float = 90) -> dict[str, Any]:
    """Run ``claude auth status`` with the environment the bridge gives Claude Code."""
    path = cli_path()
    if not path:
        raise BridgeAuthError(NOT_FOUND)
    env = merged_env(env_overrides)
    try:
        result = subprocess.run(
            [path, "auth", "status"],
            capture_output=True,
            text=True,
            timeout=timeout,
            env=env,
        )
    except (OSError, subprocess.TimeoutExpired) as e:
        raise BridgeAuthError(f"Could not run `claude auth status`: {e}") from e
    try:
        return json.loads(result.stdout)
    except json.JSONDecodeError as e:
        detail = (result.stderr or result.stdout).strip()[:300]
        raise BridgeAuthError(f"Unexpected `claude auth status` output: {detail}") from e


def describe(status: dict[str, Any]) -> str:
    parts = [f"authMethod={status.get('authMethod')}"]
    for key in ("apiKeySource", "apiProvider", "orgName"):
        if status.get(key):
            parts.append(f"{key}={status[key]}")
    return ", ".join(parts)


def is_api_billed(status: dict[str, Any]) -> bool:
    """True when this login bills per token (API key, Console login, Bedrock/Vertex...)."""
    if status.get("apiProvider") not in (None, "firstParty"):
        return True
    return status.get("authMethod") == "api_key" or bool(status.get("apiKeySource"))


def ensure_subscription_login(env_overrides: dict[str, str]) -> dict[str, Any]:
    """Check once per process that Claude Code is logged in with a Claude subscription.

    A failure is remembered too: PatchPal retries a failed streaming call as a blocking
    one, and the answer will not have changed in between."""
    global _checked, _failure
    with _lock:
        if _checked is not None:
            return _checked
        if _failure is not None:
            raise _failure
        if config.ALLOW_API_BILLING:
            _checked = {"skipped": True}
            return _checked
        try:
            status = _verify(auth_status(env_overrides))
        except BridgeAuthError as e:
            _failure = e
            raise
        _checked = status
        return status


def _verify(status: dict[str, Any]) -> dict[str, Any]:
    if not status.get("loggedIn"):
        raise BridgeAuthError(
            "Claude Code is not logged in. Run `patchpal-claude-auth login` and sign in with "
            "your Claude subscription (Pro/Max/Team)."
        )
    if is_api_billed(status):
        raise BridgeAuthError(
            f"Claude Code is logged in with per-token API billing ({describe(status)}), "
            "not a Claude subscription. Run `patchpal-claude-auth login` and choose your "
            "Claude account, or set PATCHPAL_CLAUDE_BRIDGE_ALLOW_API_BILLING=true to use it anyway."
        )
    return status


def _reset_for_tests() -> None:
    global _checked, _failure
    with _lock:
        _checked = None
        _failure = None
