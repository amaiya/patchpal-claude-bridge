# patchpal-claude-bridge

**Use Claude models in [PatchPal](https://github.com/amaiya/patchpal) with your Claude subscription.**

The bridge runs Claude Code through the official [Claude Agent SDK](https://github.com/anthropics/claude-agent-sdk-python)
and uses it purely as a model backend. PatchPal keeps doing everything else: it owns the
conversation, runs every tool, asks for permission and writes the audit log. Claude Code
runs with **no built-in tools**; the only tools it can call are PatchPal's, and calling
one just hands the request back to PatchPal.

This is a Python port of the design of [pi-claude-bridge](https://github.com/elidickinson/pi-claude-bridge)
(MIT) for the pi coding agent.

> **Is this allowed?** Anthropic's [help article on the Agent SDK with Claude plans](https://support.claude.com/en/articles/15036540-use-the-claude-agent-sdk-with-your-claude-plan)
> says Agent SDK and third-party app usage draws from your subscription limits. Anthropic has
> changed this more than once in 2026 and may again; check the current terms before relying
> on it. The bridge does not touch Claude Code's credentials or rewrite its requests.

## Requirements

- Python 3.10+
- [PatchPal](https://github.com/amaiya/patchpal) 1.1.0+
- [claude-agent-sdk](https://pypi.org/project/claude-agent-sdk/) 0.2.200+. Its wheels bundle
  Claude Code as a native executable (about 160 MB to download, about 330 MB installed), so
  you need neither a separate Claude Code install nor Node.js.
- `litellm` and `mcp` (already installed with PatchPal and the SDK)
- A Claude subscription (Pro, Max or Team) that Claude Code is logged in to

`pip` installs all the Python packages automatically; they are declared in `pyproject.toml`.

## Install

```sh
pip install patchpal-claude-bridge
patchpal-claude-auth login                 # sign in with your Claude Pro / Max / Team account
patchpal-claude-auth status                # optional: check how Claude Code is logged in
```

`patchpal-claude-auth` runs `claude auth ...` on the Claude Code copy bundled with the SDK,
so you don't need a separate `claude` command. If Claude Code is already installed and
logged in with your subscription, you can skip the login step because the login is shared.

## Usage

Use `patchpal-claude` wherever you would use `patchpal`. It takes the same options, but
`--model` (or `PATCHPAL_MODEL`) is just the Claude model, with no provider prefix:

```sh
patchpal-claude                              # PatchPal's default Claude model
patchpal-claude --model claude-opus-5-5
patchpal-claude --model opus                 # Claude Code's aliases work too
patchpal-claude-autopilot --model sonnet --prompt-file PROMPT.md --completion-promise DONE
```

Any other model is an error. In particular `--model anthropic/claude-opus-5-5` is rejected:
it would make PatchPal call the Anthropic API with your `ANTHROPIC_API_KEY` (billed per
token) instead of going through the bridge and your subscription.

From Python:

```python
import patchpal_claude_bridge
patchpal_claude_bridge.register()          # adds the claude-bridge provider to LiteLLM

from patchpal.agent import create_agent
agent = create_agent(model_id="claude-bridge/claude-sonnet-5-5")
print(agent.run("Summarize this repo"))
```

`claude-bridge/<id>` works for every Claude model in LiteLLM's model table (context windows
come from there too), plus the aliases `opus`, `sonnet`, `haiku`, `fable` and `mythos`.
Plain `patchpal --model claude-bridge/...` does not work, because nothing registers the provider.

## How it works

```
PatchPal ──litellm.completion()──▶ claude-bridge provider ──Agent SDK──▶ Claude Code ──▶ Anthropic
   ▲  runs tools, permissions,            │  in-process MCP server
   │  audit log                           │  (PatchPal's tools, parked handlers)
   └──────── tool calls / results ────────┘
```

1. PatchPal calls the model. The bridge sends the user message to a live Claude Code
   session and streams the reply back as normal LiteLLM chunks.
2. When Claude asks for tools, the call returns them to PatchPal as ordinary tool calls.
   Claude Code meanwhile calls the bridge's MCP handlers, which wait.
3. PatchPal runs the tools and calls the model again with the results. The bridge pairs
   each result with its waiting handler by tool_use id, and Claude continues.
4. The next user message goes to the same Claude Code process, so its prompt cache and
   thinking carry over between turns.

Before each call the bridge checks that PatchPal's history extends the history the session
has seen. If it doesn't (compaction rewrote the history, the model or tools changed,
PatchPal restarted), a fresh session starts and receives the history flattened into its
first prompt. PatchPal's history is always the source of truth. Ctrl-C stops Claude Code's
turn but keeps the session, so the next message still hits the prompt cache. Calls without
tools (PatchPal's compaction summaries) run as isolated one-shot sessions, so they never
disturb a live conversation.

## Safety and billing

- **Subscription only, by default.** Before the first session the bridge runs
  `claude auth status`. It refuses to start if Claude Code is logged in with an API key or
  a Console account (per-token billing), or through Bedrock or Vertex. Set
  `PATCHPAL_CLAUDE_BRIDGE_ALLOW_API_BILLING=true` to allow that. `patchpal-claude-auth status`
  shows the same result.
- **Your exported keys stay out.** `ANTHROPIC_API_KEY`, `ANTHROPIC_AUTH_TOKEN`,
  `ANTHROPIC_BASE_URL` and the Bedrock/Vertex/Foundry switches are removed from Claude
  Code's environment. Claude Code prefers an exported API key over its login, so without
  this PatchPal users with `ANTHROPIC_API_KEY` set would silently be billed per token.
- **Extra-usage guard.** If Claude Code reports that a request was billed as extra usage
  (outside plan limits), the turn fails and the bridge stops sending requests until
  PatchPal restarts. Set `PATCHPAL_CLAUDE_BRIDGE_ALLOW_EXTRA_USAGE=true` to continue anyway.
- **PatchPal stays in charge of tools.** Claude Code runs with `tools=[]`, `strict_mcp_config`
  (your `~/.claude.json` / `.mcp.json` MCP servers and claude.ai connectors are ignored) and
  no filesystem settings: no hooks, plugins or project `.claude/settings*.json`. Its own
  `CLAUDE.md`/`AGENTS.md` loading, auto-memory and auto-compaction are off, because PatchPal
  does those itself.
- **Costs shown are estimates.** PatchPal prices each turn at Anthropic API rates, which is
  what the subscription is covering, not what you are charged.

## Configuration

All optional, read from the environment:

| Variable | Default | Meaning |
|---|---|---|
| `PATCHPAL_CLAUDE_BRIDGE_SYSTEM_PROMPT` | `claude_code` | `claude_code`: Claude Code's system prompt first, PatchPal's appended (as pi-claude-bridge does). `patchpal`: PatchPal's prompt only. |
| `PATCHPAL_CLAUDE_BRIDGE_EFFORT` | Claude Code's default | `low`, `medium`, `high`, `xhigh` or `max` |
| `PATCHPAL_CLAUDE_BRIDGE_USER_SETTINGS` | `false` | Load `~/.claude/settings.json`; its hooks and plugins then run inside bridge turns |
| `PATCHPAL_CLAUDE_BRIDGE_CLI` | bundled | Path to the `claude` executable |
| `PATCHPAL_CLAUDE_BRIDGE_ALLOW_API_BILLING` | `false` | Run on an API-key / Console / Bedrock / Vertex login |
| `PATCHPAL_CLAUDE_BRIDGE_ALLOW_EXTRA_USAGE` | `false` | Keep going when turns are billed as extra usage |
| `PATCHPAL_CLAUDE_BRIDGE_INHERIT_AUTH_ENV` | `false` | Pass `ANTHROPIC_*` / Bedrock / Vertex variables through to Claude Code |
| `PATCHPAL_CLAUDE_BRIDGE_MAX_SESSIONS` | `3` | Claude Code processes kept alive (one per active conversation) |
| `PATCHPAL_CLAUDE_BRIDGE_TIMEOUT` | `600` | Seconds to wait for Claude Code's next event |
| `PATCHPAL_CLAUDE_BRIDGE_DEBUG` | `false` | Log session decisions and Claude Code's stderr to `~/.patchpal/claude-bridge.log` (`PATCHPAL_CLAUDE_BRIDGE_DEBUG_PATH` overrides) |

## Known limitations

- **Some events still rebuild the session**: PatchPal compaction, a model or tool-set
  change, Claude Code crashing or timing out, and a PatchPal restart. The fresh session gets
  the earlier conversation as one flattened prompt: tool calls and results appear as text,
  and earlier thinking is gone. That turn is a prompt-cache miss. After compaction the
  cache would be lost anyway (the history is new), and that is also true with PatchPal's
  normal `anthropic/` provider. Not rebuilt: pruned tool output, a new day, Ctrl-C (Claude
  Code's turn is stopped and the session continues), or PatchPal retrying a failed call.
  Forking Claude Code's session at the last matching message (the SDK's `fork_session` /
  `resume_session_at`) would keep the cache in the crash and edit cases; that isn't done yet.
- **After Ctrl-C, Claude Code remembers the cut-off reply** as an interrupted turn (as when you
  press Esc in Claude Code), while PatchPal drops it from its own history. If Claude Code
  doesn't confirm the interrupt within 15 seconds, the next message starts a fresh session.
- **One Claude Code process per conversation**, started on first use, which takes a few
  seconds. The `claude auth status` check also takes a few seconds, once per process.
- Not shown: thinking text. Claude Code keeps thinking in its own session.

## Why not just use Claude Code?

- **One agent for every model.** Keep PatchPal's tools, permissions and audit log whether
  you run Claude on your subscription, other API models or local ones.
- **Scriptable.** `create_agent(...)` / `agent.run(...)` give you a coding agent in plain Python
  you can read and extend, billed to your subscription.
- **Open and easy to extend.** The agent loop, tools, prompts and permissions are PatchPal's
  open Python code, and Claude Code is only the model backend. A custom tool is a plain Python
  function with type hints and a docstring dropped into `.patchpal/tools/`; Claude can call it
  the next time you start `patchpal-claude`.

## Development

```sh
python -m venv --system-site-packages .venv && .venv/bin/pip install -e ".[dev]"
.venv/bin/python -m pytest              # offline: a scripted fake Claude Code over a real MCP connection
.venv/bin/python -m pytest -m live      # real Claude Code + your subscription (uses quota)
ruff format patchpal_claude_bridge tests && ruff check --fix patchpal_claude_bridge tests
```

`tests/test_patchpal_agent.py` runs the real PatchPal agent end to end against the fake
Claude Code. The fake (`tests/fake_sdk.py`) emits the SDK's real message types and calls
tools through the bridge's MCP server the way Claude Code does.

## License

Apache-2.0. Design adapted from pi-claude-bridge by Eli Dickinson (MIT).
