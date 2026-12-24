from patchpal_claude_bridge import convert
from patchpal_claude_bridge.auth import is_api_billed
from patchpal_claude_bridge.config import child_env

PNG = "iVBORw0KGgo="


def test_content_blocks_handles_strings_parts_images_and_cache_markers():
    assert convert.content_blocks("hi") == [{"type": "text", "text": "hi"}]
    assert convert.content_blocks(None) == []
    blocks = convert.content_blocks(
        [
            {"type": "text", "text": "look", "cache_control": {"type": "ephemeral"}},
            {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{PNG}"}},
            {"type": "image_url", "image_url": {"url": "https://example.com/a.png"}},
        ]
    )
    assert blocks == [
        {"type": "text", "text": "look"},
        {"type": "image", "media_type": "image/png", "data": PNG},
        {"type": "text", "text": "[image: https://example.com/a.png]"},
    ]
    assert convert.content_text(blocks and [{"type": "text", "text": "a"}]) == "a"


def test_claude_and_mcp_content():
    blocks = [
        {"type": "text", "text": "t"},
        {"type": "image", "media_type": "image/png", "data": PNG},
    ]
    assert convert.to_claude_content(blocks)[1] == {
        "type": "image",
        "source": {"type": "base64", "media_type": "image/png", "data": PNG},
    }
    assert convert.to_mcp_content(blocks)[1] == {
        "type": "image",
        "data": PNG,
        "mimeType": "image/png",
    }


def test_fingerprint_ignores_pruned_tool_output_and_cache_markers():
    a = {"role": "tool", "tool_call_id": "c1", "content": "full output"}
    b = {"role": "tool", "tool_call_id": "c1", "content": "[pruned]"}
    assert convert.fingerprint(a) == convert.fingerprint(b)
    plain = {"role": "user", "content": "hello"}
    marked = {"role": "user", "content": [{"type": "text", "text": "hello", "cache_control": {}}]}
    assert convert.fingerprint(plain) == convert.fingerprint(marked)
    assert convert.fingerprint(plain) != convert.fingerprint({"role": "user", "content": "bye"})


def test_fingerprint_assistant_by_tool_ids_and_object_tool_calls():
    from litellm.types.utils import ChatCompletionMessageToolCall, Function

    call = ChatCompletionMessageToolCall(
        id="t1", type="function", function=Function(name="x", arguments="{}")
    )
    as_object = {"role": "assistant", "content": "", "tool_calls": [call]}
    as_dict = {
        "role": "assistant",
        "content": "different text",
        "tool_calls": [
            {"id": "t1", "type": "function", "function": {"name": "x", "arguments": "{}"}}
        ],
    }
    assert (
        convert.fingerprint(as_object)
        == convert.fingerprint(as_dict)
        == ("assistant_tools", ("t1",))
    )


def test_mcp_tool_defs_flattens_root_combinators():
    tools = [
        {
            "type": "function",
            "function": {
                "name": "edit",
                "description": "Edit a file",
                "parameters": {
                    "type": "object",
                    "properties": {"path": {"type": "string"}},
                    "required": ["path"],
                    "oneOf": [
                        {"properties": {"old": {"type": "string"}}, "required": ["old"]},
                        {"properties": {"line": {"type": "integer"}}, "required": ["line"]},
                    ],
                },
            },
        },
        {"type": "function", "function": {"name": "ping"}},
    ]
    edit, ping = convert.mcp_tool_defs(tools)
    assert "oneOf" not in edit["inputSchema"]
    assert set(edit["inputSchema"]["properties"]) == {"path", "old", "line"}
    assert edit["inputSchema"]["required"] == ["path"]
    assert edit["description"].startswith("Input constraint: provide parameters for exactly one")
    assert ping["inputSchema"] == {"type": "object", "properties": {}}


def test_split_system_and_rebuild_prompt():
    system, conversation = convert.split_system(
        [{"role": "system", "content": "sys"}, {"role": "user", "content": "only"}]
    )
    assert system == "sys"
    assert convert.rebuild_prompt(conversation) == [{"type": "text", "text": "only"}]

    history = [
        {"role": "user", "content": "read a"},
        {
            "role": "assistant",
            "content": "ok",
            "tool_calls": [
                {
                    "id": "c1",
                    "type": "function",
                    "function": {"name": "read_file", "arguments": '{"path": "a"}'},
                }
            ],
        },
        {"role": "tool", "tool_call_id": "c1", "content": "AAA"},
        {"role": "assistant", "content": "a says AAA"},
        {"role": "user", "content": "now b"},
    ]
    blocks = convert.rebuild_prompt(history)
    text = "".join(b["text"] for b in blocks)
    assert "<conversation_history>" in text
    assert 'read_file({"path": "a"})' in text and "[tool result: read_file]\nAAA" in text
    assert text.endswith("now b")

    ends_with_tool = history[:3]
    assert "Continue the task" in "".join(b["text"] for b in convert.rebuild_prompt(ends_with_tool))


def test_is_api_billed():
    # What `claude auth status` printed for a Console "/login managed key" login.
    console = {
        "loggedIn": True,
        "authMethod": "api_key",
        "apiProvider": "firstParty",
        "apiKeySource": "/login managed key",
    }
    assert is_api_billed(console)
    assert is_api_billed(
        {"loggedIn": True, "authMethod": "api_key", "apiKeySource": "ANTHROPIC_API_KEY"}
    )
    assert is_api_billed({"loggedIn": True, "authMethod": "oauth", "apiProvider": "bedrock"})
    assert not is_api_billed(
        {"loggedIn": True, "authMethod": "claude.ai", "apiProvider": "firstParty"}
    )


def test_child_env_strips_auth_overrides(monkeypatch):
    env = child_env()
    assert env["ANTHROPIC_API_KEY"] == "" and env["ANTHROPIC_BASE_URL"] == ""
    assert env["DISABLE_AUTO_COMPACT"] == "1"
    monkeypatch.setenv("PATCHPAL_CLAUDE_BRIDGE_INHERIT_AUTH_ENV", "true")
    assert "ANTHROPIC_API_KEY" not in child_env()
