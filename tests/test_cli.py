import os

import pytest

from patchpal_claude_bridge import cli


def prepare(monkeypatch, argv, env_model=None):
    monkeypatch.setattr("sys.argv", ["patchpal-claude", *argv])
    if env_model is None:
        monkeypatch.delenv("PATCHPAL_MODEL", raising=False)
    else:
        monkeypatch.setenv("PATCHPAL_MODEL", env_model)
    monkeypatch.setattr("patchpal_claude_bridge.register", lambda: None)
    cli._prepare()
    import sys

    return sys.argv[1:], os.environ.get("PATCHPAL_MODEL")


@pytest.mark.parametrize(
    "given, expected",
    [
        ("claude-opus-5-5", "claude-bridge/claude-opus-5-5"),
        ("opus", "claude-bridge/opus"),
        ("claude-bridge/sonnet", "claude-bridge/sonnet"),  # explicit prefix still accepted
    ],
)
def test_bare_claude_models_map_to_bridge(monkeypatch, given, expected):
    argv, _ = prepare(monkeypatch, ["--model", given, "--other"])
    assert argv == ["--model", expected, "--other"]
    argv, _ = prepare(monkeypatch, [f"--model={given}"])
    assert argv == [f"--model={expected}"]


def test_anthropic_prefix_is_rejected_with_billing_hint(monkeypatch):
    with pytest.raises(SystemExit) as exc:
        prepare(monkeypatch, ["--model", "anthropic/claude-opus-5-5"])
    assert "'claude-opus-5-5'" in exc.value.code
    assert "billed per token" in exc.value.code


@pytest.mark.parametrize("given", ["openai/gpt-4o", "gpt-4o", "ollama_chat/llama3.1", ""])
def test_non_claude_models_are_rejected(monkeypatch, given):
    with pytest.raises(SystemExit) as exc:
        prepare(monkeypatch, ["--model", given])
    assert "must be a Claude model" in exc.value.code


def test_env_model_is_validated_and_mapped(monkeypatch):
    _, env = prepare(monkeypatch, [], env_model="haiku")
    assert env == "claude-bridge/haiku"
    with pytest.raises(SystemExit) as exc:
        prepare(monkeypatch, [], env_model="anthropic/claude-sonnet-5-5")
    assert "PATCHPAL_MODEL" in exc.value.code


def test_model_arg_overrides_bad_env_model(monkeypatch):
    argv, env = prepare(monkeypatch, ["--model", "opus"], env_model="openai/gpt-4o")
    assert argv == ["--model", "claude-bridge/opus"]
    assert env == "openai/gpt-4o"  # PatchPal ignores it because --model wins


def test_default_model_without_any_model(monkeypatch):
    _, env = prepare(monkeypatch, [])
    assert env.startswith("claude-bridge/")
