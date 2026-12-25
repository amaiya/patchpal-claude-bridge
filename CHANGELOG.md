# Changelog

## 0.1.0 (unreleased)

new:
- First release. Use Claude models in PatchPal through Claude Code and your Claude subscription:
  `patchpal-claude`, `patchpal-claude-autopilot`, or `patchpal_claude_bridge.register()` plus
  `claude-bridge/<model>` from Python.
- `patchpal-claude --model` / `PATCHPAL_MODEL` take a bare Claude model id or alias
  (`claude-opus-5-5`, `opus`); other models, including `anthropic/...` (which would bill the
  API key), are rejected with an error.
- `patchpal-claude-auth login` / `status` / `logout` runs `claude auth` on the Claude Code
  bundled with the SDK, so no separate `claude` command is needed.
- PatchPal runs every tool, permission prompt and audit log entry; Claude Code runs with no
  built-in tools and only PatchPal's tools served over an in-process MCP server.
- One live Claude Code session per conversation, continued across tool calls and turns;
  rebuilt from PatchPal's history when the history was rewritten.
- Pressing Ctrl-C stops Claude Code's reply but keeps the session, a new day doesn't
  restart it, and PatchPal retrying a failed call continues it, so none of these re-send
  the whole conversation without the prompt cache.
- Refuses to run on per-token logins (API key, Console, Bedrock, Vertex) and keeps exported
  `ANTHROPIC_*` variables away from Claude Code; stops when a turn is billed as extra usage.
