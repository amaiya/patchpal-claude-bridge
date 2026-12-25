import json

import litellm
import pytest
from fake_sdk import Step, Tool, prompt_text

MODEL = "claude-bridge/claude-sonnet-5-5"
TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read a file",
            "parameters": {
                "type": "object",
                "properties": {"path": {"type": "string"}},
                "required": ["path"],
            },
        },
    }
]
SYSTEM = {"role": "system", "content": "You are PatchPal."}


def call(messages, stream=True, tools=TOOLS):
    """Call the model like PatchPal does; return (text, tool_calls, finish_reason, usage)."""
    kwargs = dict(model=MODEL, messages=messages, max_tokens=1000, stream=stream)
    if stream:
        kwargs["stream_options"] = {"include_usage": True}  # PatchPal always asks for usage
    if tools:
        kwargs.update(tools=tools, tool_choice="auto")
    response = litellm.completion(**kwargs)
    if not stream:
        message = response.choices[0].message
        calls = [
            {"id": c.id, "name": c.function.name, "arguments": c.function.arguments}
            for c in message.tool_calls or []
        ]
        return message.content or "", calls, response.choices[0].finish_reason, response.usage
    text, calls, finish, usage = "", {}, None, None
    for chunk in response:
        if getattr(chunk, "usage", None):
            usage = chunk.usage
        if not chunk.choices:
            continue
        delta = chunk.choices[0].delta
        text += delta.content or ""
        for tc in delta.tool_calls or []:
            slot = calls.setdefault(tc.index, {"id": None, "name": "", "arguments": ""})
            slot["id"] = tc.id or slot["id"]
            slot["name"] = tc.function.name or slot["name"]
            slot["arguments"] += tc.function.arguments or ""
        finish = chunk.choices[0].finish_reason or finish
    return text, list(calls.values()), finish, usage


def assistant(text, calls=()):
    message = {"role": "assistant", "content": text}
    if calls:
        message["tool_calls"] = [
            {
                "id": c["id"],
                "type": "function",
                "function": {"name": c["name"], "arguments": c["arguments"]},
            }
            for c in calls
        ]
    return message


def tool_result(call_, content):
    return {"role": "tool", "tool_call_id": call_["id"], "name": call_["name"], "content": content}


def test_text_turn_streams_with_usage(bridge):
    handler, registry = bridge
    registry.script = lambda blocks, turn: [Step(text="Hello there")]
    text, calls, finish, usage = call([SYSTEM, {"role": "user", "content": "hi"}])
    assert (text, calls, finish) == ("Hello there", [], "stop")
    assert usage.prompt_tokens == 100 and usage.completion_tokens == 7  # cached tokens count
    assert prompt_text(registry.clients[0].prompts[0]) == "hi"


def test_options_given_to_claude_code(bridge):
    handler, registry = bridge
    registry.script = lambda blocks, turn: [Step(text="ok")]
    call([SYSTEM, {"role": "user", "content": "hi"}])
    options = registry.clients[0].options
    assert options.tools == []
    assert options.permission_mode == "bypassPermissions"
    assert options.strict_mcp_config is True
    assert options.setting_sources == []
    assert options.model == "claude-sonnet-5-5"
    assert options.system_prompt == {
        "type": "preset",
        "preset": "claude_code",
        "append": "You are PatchPal.",
    }
    assert options.env["ANTHROPIC_API_KEY"] == ""
    settings = json.loads(options.settings)
    assert settings["autoMemoryEnabled"] is False and settings["includeGitInstructions"] is False


@pytest.mark.parametrize("stream", [True, False])
def test_tool_loop_continues_one_live_session(bridge, stream):
    handler, registry = bridge
    read = Tool("read_file", {"path": "a.txt"})

    def script(blocks, turn):
        if turn == 0:
            return [Step(text="Let me read it.", tools=[read]), Step(text="It says hello.")]
        return [Step(text=f"Second answer to {prompt_text(blocks)}")]

    registry.script = script
    messages = [SYSTEM, {"role": "user", "content": "what is in a.txt?"}]
    text, calls, finish, _ = call(messages, stream=stream)
    assert finish == "tool_calls" and text == "Let me read it."
    assert calls == [{"id": read.id, "name": "read_file", "arguments": '{"path": "a.txt"}'}]

    messages += [assistant(text, calls), tool_result(calls[0], "hello")]
    text, calls2, finish, _ = call(messages, stream=stream)
    assert (text, calls2, finish) == ("It says hello.", [], "stop")
    client = registry.clients[0]
    assert client.tool_results[read.id].content[0].text == "hello"

    # Next user message goes to the same Claude Code process, as just that message.
    messages += [assistant(text), {"role": "user", "content": "and?"}]
    text, _, finish, _ = call(messages, stream=stream)
    assert text == "Second answer to and?"
    assert len(registry.clients) == 1 and prompt_text(client.prompts[1]) == "and?"


def test_parallel_tool_calls_pair_by_id(bridge):
    handler, registry = bridge
    a, b = Tool("read_file", {"path": "a"}), Tool("read_file", {"path": "b"})
    registry.script = lambda blocks, turn: [Step(tools=[a, b]), Step(text="done")]
    messages = [SYSTEM, {"role": "user", "content": "read both"}]
    _, calls, finish, _ = call(messages)
    assert finish == "tool_calls" and [c["id"] for c in calls] == [a.id, b.id]
    # PatchPal may finish them in any order; pairing is by id.
    messages += [assistant("", calls), tool_result(calls[1], "BBB"), tool_result(calls[0], "AAA")]
    text, _, _, _ = call(messages)
    assert text == "done"
    results = registry.clients[0].tool_results
    assert results[a.id].content[0].text == "AAA" and results[b.id].content[0].text == "BBB"


@pytest.mark.parametrize("stream", [True, False])
def test_tools_started_mid_message_return_every_call_with_arguments(bridge, stream):
    # Claude Code runs a tool as soon as its block stops, while later blocks still stream;
    # the turn must not end before all of them (and their arguments) have arrived.
    handler, registry = bridge
    a, b, c = (Tool("read_file", {"path": p}) for p in "abc")
    registry.script = lambda blocks, turn: [
        Step(text="Reading.", tools=[a, b, c], eager_tools=True),
        Step(text="done"),
    ]
    messages = [SYSTEM, {"role": "user", "content": "read all"}]
    _, calls, finish, _ = call(messages, stream=stream)
    assert finish == "tool_calls"
    assert [(x["id"], json.loads(x["arguments"])) for x in calls] == [
        (a.id, {"path": "a"}),
        (b.id, {"path": "b"}),
        (c.id, {"path": "c"}),
    ]
    messages += [assistant("Reading.", calls)] + [tool_result(x, x["id"]) for x in calls]
    text, _, _, _ = call(messages, stream=stream)
    assert text == "done"
    assert len(registry.clients) == 1


def test_image_result_and_trailing_user_message_reach_claude(bridge):
    handler, registry = bridge
    shot = Tool("read_file", {"path": "shot.png"})
    registry.script = lambda blocks, turn: [Step(tools=[shot]), Step(text="I see it")]
    messages = [SYSTEM, {"role": "user", "content": "look"}]
    _, calls, _, _ = call(messages)
    messages += [
        assistant("", calls),
        tool_result(calls[0], "Image attached"),
        {
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": "data:image/png;base64,iVBORw0KGgo="}}
            ],
        },
    ]
    assert call(messages)[0] == "I see it"
    content = registry.clients[0].tool_results[shot.id].content
    assert [c.type for c in content] == ["text", "text", "image"]


def test_rewritten_history_starts_a_fresh_session_with_the_history(bridge):
    handler, registry = bridge
    registry.script = lambda blocks, turn: [Step(text="reply")]
    messages = [SYSTEM, {"role": "user", "content": "first"}]
    call(messages)
    # PatchPal compacted: the history now opens with a summary instead.
    compacted = [
        SYSTEM,
        {"role": "user", "content": "[Summary] we discussed things"},
        assistant("Understood."),
        {"role": "user", "content": "continue"},
    ]
    assert call(compacted)[0] == "reply"
    assert len(registry.clients) == 2
    prompt = prompt_text(registry.clients[1].prompts[0])
    assert "<conversation_history>" in prompt and "[Summary] we discussed things" in prompt
    assert prompt.endswith("continue")


def test_system_prompt_change_starts_a_fresh_session(bridge):
    handler, registry = bridge
    registry.script = lambda blocks, turn: [Step(text="r")]
    messages = [SYSTEM, {"role": "user", "content": "q"}]
    call(messages)
    call(
        [{"role": "system", "content": "Other prompt"}]
        + messages[1:]
        + [assistant("r"), {"role": "user", "content": "q2"}]
    )
    assert len(registry.clients) == 2


def test_calls_without_tools_are_isolated(bridge):
    handler, registry = bridge
    registry.script = lambda blocks, turn: [Step(text="live" if turn == 0 else "never")]
    messages = [SYSTEM, {"role": "user", "content": "task"}]
    call(messages)
    live = registry.clients[0]

    registry.script = lambda blocks, turn: [Step(text="SUMMARY")]
    assert (
        call(
            messages + [assistant("live"), {"role": "user", "content": "Summarize."}],
            stream=False,
            tools=None,
        )[0]
        == "SUMMARY"
    )
    isolated = registry.clients[1]
    assert not isolated.options.mcp_servers and isolated.closed
    assert not live.closed and handler.pool.sessions[0].usable


def interrupt_after_first_chunk(messages):
    """Start a streamed call, read one chunk, then stop reading (Ctrl-C in PatchPal)."""
    response = litellm.completion(model=MODEL, messages=messages, tools=TOOLS, stream=True)
    next(iter(response))
    response.completion_stream.close()


def test_interrupt_mid_reply_keeps_the_session(bridge):
    handler, registry = bridge
    registry.script = lambda blocks, turn: (
        [Step(text="a long answer that gets", hang=True)] if turn == 0 else [Step(text="fresh")]
    )
    messages = [SYSTEM, {"role": "user", "content": "go"}]
    interrupt_after_first_chunk(messages)
    # PatchPal drops the partial reply; the user's next message follows directly.
    assert call(messages + [{"role": "user", "content": "again"}])[0] == "fresh"
    assert registry.interrupts == 1
    assert len(registry.clients) == 1  # same Claude Code process, prompt cache kept
    assert prompt_text(registry.clients[0].prompts[1]) == "again"


def test_interrupt_mid_tool_loop_keeps_the_session(bridge):
    handler, registry = bridge
    read = Tool("read_file", {"path": "a"})
    registry.script = lambda blocks, turn: (
        [Step(tools=[read]), Step(text="summarizing", hang=True)]
        if turn == 0
        else [Step(text="ok, stopped")]
    )
    messages = [SYSTEM, {"role": "user", "content": "read a"}]
    _, calls, _, _ = call(messages)
    messages += [assistant("", calls), tool_result(calls[0], "AAA")]
    interrupt_after_first_chunk(messages)
    assert call(messages + [{"role": "user", "content": "never mind"}])[0] == "ok, stopped"
    assert len(registry.clients) == 1


def test_interrupt_after_claude_code_finished_keeps_the_session(bridge):
    handler, registry = bridge
    registry.script = lambda blocks, turn: [Step(text=f"answer {turn}")]
    messages = [SYSTEM, {"role": "user", "content": "go"}]
    interrupt_after_first_chunk(messages)  # the fake already finished the whole turn
    assert call(messages + [{"role": "user", "content": "again"}])[0] == "answer 1"
    assert len(registry.clients) == 1


def test_interrupt_that_never_settles_rebuilds(bridge, monkeypatch):
    from patchpal_claude_bridge import session as session_module

    handler, registry = bridge
    registry.settle_on_interrupt = False
    monkeypatch.setattr(session_module, "SETTLE_TIMEOUT", 0.3)
    registry.script = lambda blocks, turn: (
        [Step(text="stuck", hang=True)] if len(registry.clients) == 1 else [Step(text="fresh")]
    )
    messages = [SYSTEM, {"role": "user", "content": "go"}]
    interrupt_after_first_chunk(messages)
    assert call(messages + [{"role": "user", "content": "again"}])[0] == "fresh"
    assert len(registry.clients) == 2


def test_new_day_keeps_the_session(bridge):
    handler, registry = bridge
    registry.script = lambda blocks, turn: [Step(text=f"r{turn}")]

    def system(day):
        return {
            "role": "system",
            "content": f"You are PatchPal.\n\n## Current Date\nToday is {day}.",
        }

    messages = [system("Thursday, December 24, 2026"), {"role": "user", "content": "q"}]
    call(messages)
    later = (
        [system("Friday, December 25, 2026")]
        + messages[1:]
        + [assistant("r0"), {"role": "user", "content": "q2"}]
    )
    assert call(later)[0] == "r1"
    assert len(registry.clients) == 1


def test_extra_usage_stops_and_stays_stopped(bridge):
    handler, registry = bridge
    registry.script = lambda blocks, turn: [Step(text="pricey", overage=True)]
    with pytest.raises(Exception, match="extra usage"):
        call([SYSTEM, {"role": "user", "content": "hi"}])
    # PatchPal retries a failed stream as a blocking call; that must not spend again.
    with pytest.raises(Exception, match="extra usage"):
        call([SYSTEM, {"role": "user", "content": "hi"}], stream=False)
    assert len(registry.clients) == 1


def test_error_result_is_raised_and_session_stays_usable(bridge):
    handler, registry = bridge
    registry.script = (
        lambda blocks, turn: [Step(result_error="API Error: overloaded")]
        if turn == 0
        else [Step(text="better")]
    )
    messages = [SYSTEM, {"role": "user", "content": "hi"}]
    with pytest.raises(Exception, match="overloaded"):
        call(messages)
    assert call(messages + [{"role": "user", "content": "retry"}])[0] == "better"
    assert len(registry.clients) == 1


def test_tool_schemas_are_served_over_mcp(bridge):
    import asyncio

    from fake_sdk import McpConnection

    from patchpal_claude_bridge import loop

    handler, registry = bridge
    registry.script = lambda blocks, turn: [Step(text="ok")]
    call([SYSTEM, {"role": "user", "content": "hi"}])
    server = registry.clients[0].options.mcp_servers["patchpal"]["instance"]

    async def list_tools():
        async with McpConnection(server) as connection:
            return await connection.list_tools()

    tools = loop.run(asyncio.wait_for(list_tools(), 10))
    assert [t.name for t in tools] == ["read_file"]
    schema = getattr(tools[0], "input_schema", None) or tools[0].inputSchema  # mcp 2.x / 1.x
    assert schema["required"] == ["path"]


def test_identical_retry_after_an_error_continues_the_session(bridge):
    """PatchPal's streaming fallback retries a failed call with the very same messages."""
    handler, registry = bridge
    registry.script = lambda blocks, turn: (
        [Step(result_error="API Error: overloaded")] if turn == 0 else [Step(text="better")]
    )
    messages = [SYSTEM, {"role": "user", "content": "hi"}]
    with pytest.raises(Exception, match="overloaded"):
        call(messages)
    assert call(messages, stream=False)[0] == "better"
    assert len(registry.clients) == 1
    assert "previous request failed" in prompt_text(registry.clients[0].prompts[1])
