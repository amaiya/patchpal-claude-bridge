"""Live smoke test against the real Claude Code CLI and your Claude account.

Deselected by default (uses plan quota). Run with: pytest -m live
Needs `claude auth login` with a Claude subscription.
"""

import pytest

pytestmark = pytest.mark.live


def test_real_tool_loop():
    import litellm

    import patchpal_claude_bridge
    from patchpal_claude_bridge import auth
    from patchpal_claude_bridge.config import child_env

    try:
        auth.ensure_subscription_login(child_env())
    except auth.BridgeAuthError as e:
        pytest.skip(str(e))
    patchpal_claude_bridge.register()

    tools = [
        {
            "type": "function",
            "function": {
                "name": "get_secret_word",
                "description": "Returns the secret word. Call it when asked for the secret word.",
                "parameters": {"type": "object", "properties": {}},
            },
        }
    ]
    messages = [
        {"role": "system", "content": "You are a terse test assistant. Use tools when asked."},
        {"role": "user", "content": "Call get_secret_word, then reply with only the word."},
    ]
    model = "claude-bridge/haiku"
    first = litellm.completion(model=model, messages=messages, tools=tools, tool_choice="auto")
    call = first.choices[0].message.tool_calls[0]
    assert call.function.name == "get_secret_word"
    messages += [
        {
            "role": "assistant",
            "content": first.choices[0].message.content or "",
            "tool_calls": [
                {
                    "id": call.id,
                    "type": "function",
                    "function": {"name": call.function.name, "arguments": call.function.arguments},
                }
            ],
        },
        {"role": "tool", "tool_call_id": call.id, "name": call.function.name, "content": "pelican"},
    ]
    second = litellm.completion(model=model, messages=messages, tools=tools, tool_choice="auto")
    assert "pelican" in (second.choices[0].message.content or "").lower()
