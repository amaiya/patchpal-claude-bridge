import pytest

from patchpal_claude_bridge import auth, cli


def run_auth_cli(monkeypatch, argv, path="/fake/claude", source="bundled with claude-agent-sdk"):
    calls = []

    def call(cmd, env):
        calls.append((cmd, env))
        return 0

    monkeypatch.setattr(auth, "cli_location", lambda: (path, source))
    monkeypatch.setattr("subprocess.call", call)
    monkeypatch.setattr("sys.argv", ["patchpal-claude-auth", *argv])
    with pytest.raises(SystemExit) as exc:
        cli.auth_cli()
    return exc.value.code, calls


def test_forwards_args_to_bridge_claude_with_bridge_env(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-should-not-reach-claude-code")
    code, calls = run_auth_cli(monkeypatch, ["login"])
    assert code == 0
    cmd, env = calls[0]
    assert cmd == ["/fake/claude", "auth", "login"]
    assert "ANTHROPIC_API_KEY" not in env


def test_no_args_shows_help(monkeypatch):
    _, calls = run_auth_cli(monkeypatch, [])
    assert calls[0][0] == ["/fake/claude", "auth", "--help"]


def test_missing_executable(monkeypatch):
    code, calls = run_auth_cli(monkeypatch, ["login"], path=None)
    assert calls == []
    assert "not found" in code


def test_status_names_executable_on_stderr_only(monkeypatch, capsys):
    run_auth_cli(monkeypatch, ["status"])
    out, err = capsys.readouterr()
    assert out == ""
    assert err == "Claude Code: /fake/claude (bundled with claude-agent-sdk)\n"


def test_login_does_not_name_executable(monkeypatch, capsys):
    run_auth_cli(monkeypatch, ["login"])
    assert capsys.readouterr().err == ""


def test_cli_location_prefers_env_override(monkeypatch):
    monkeypatch.setenv("PATCHPAL_CLAUDE_BRIDGE_CLI", "/opt/claude")
    assert auth.cli_location() == ("/opt/claude", "from PATCHPAL_CLAUDE_BRIDGE_CLI")
    assert auth.cli_path() == "/opt/claude"
