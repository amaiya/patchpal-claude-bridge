import json
import subprocess

import pytest

from patchpal_claude_bridge import auth
from patchpal_claude_bridge.config import child_env


@pytest.fixture(autouse=True)
def reset_auth(monkeypatch):
    auth._reset_for_tests()
    monkeypatch.setattr(auth, "cli_path", lambda: "/fake/claude")
    yield
    auth._reset_for_tests()


def fake_status(monkeypatch, status, calls):
    def run(cmd, **kwargs):
        calls.append(kwargs["env"])
        return subprocess.CompletedProcess(cmd, 0, stdout=json.dumps(status), stderr="")

    monkeypatch.setattr(auth.subprocess, "run", run)


def test_subscription_login_passes_and_is_checked_once(monkeypatch):
    calls = []
    fake_status(
        monkeypatch,
        {"loggedIn": True, "authMethod": "claude.ai", "apiProvider": "firstParty"},
        calls,
    )
    auth.ensure_subscription_login(child_env())
    auth.ensure_subscription_login(child_env())
    assert len(calls) == 1


def test_api_key_login_is_refused_and_refusal_is_sticky(monkeypatch):
    calls = []
    fake_status(
        monkeypatch,
        {"loggedIn": True, "authMethod": "api_key", "apiKeySource": "/login managed key"},
        calls,
    )
    for _ in range(2):
        with pytest.raises(auth.BridgeAuthError, match="per-token API billing"):
            auth.ensure_subscription_login(child_env())
    assert len(calls) == 1


def test_not_logged_in(monkeypatch):
    fake_status(monkeypatch, {"loggedIn": False}, [])
    with pytest.raises(auth.BridgeAuthError, match="patchpal-claude-auth login"):
        auth.ensure_subscription_login(child_env())


def test_allow_api_billing_skips_the_check(monkeypatch):
    calls = []
    fake_status(monkeypatch, {"loggedIn": True, "authMethod": "api_key"}, calls)
    monkeypatch.setenv("PATCHPAL_CLAUDE_BRIDGE_ALLOW_API_BILLING", "true")
    auth.ensure_subscription_login(child_env())
    assert calls == []


def test_status_check_runs_without_exported_api_key(monkeypatch):
    calls = []
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-should-not-reach-claude-code")
    fake_status(monkeypatch, {"loggedIn": True, "authMethod": "claude.ai"}, calls)
    auth.ensure_subscription_login(child_env())
    assert "ANTHROPIC_API_KEY" not in calls[0]
    assert calls[0]["DISABLE_AUTO_COMPACT"] == "1"
