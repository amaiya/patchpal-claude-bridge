"""End to end: the real PatchPal agent driving a (fake) Claude Code through the bridge.

Runs in a subprocess with its own HOME and working directory, because PatchPal fixes its
repo root and ~/.patchpal paths at import time.
"""

import json
import os
import subprocess
import sys
from pathlib import Path

TESTS_DIR = Path(__file__).parent

AGENT_SCRIPT = r"""
import json, sys
sys.path.insert(0, sys.argv[1])
from fake_sdk import FakeRegistry, Step, Tool, prompt_text

import patchpal_claude_bridge

read = Tool("read_file", {"path": "a.txt"})

def script(blocks, turn):
    if turn == 0:
        return [Step(text="Let me look.", tools=[read]), Step(text="a.txt says: hello from a")]
    return [Step(text="Second turn: " + prompt_text(blocks))]

registry = FakeRegistry(script)
patchpal_claude_bridge.register(client_factory=registry, check_auth=False)

from patchpal.agent import create_agent

agent = create_agent(model_id="claude-bridge/claude-sonnet-5-5")
first = agent.run("What does a.txt say?")
second = agent.run("Thanks!")
client = registry.clients[0]
print("RESULT " + json.dumps({
    "first": first,
    "second": second,
    "clients": len(registry.clients),
    "tool_result": client.tool_results[read.id].content[0].text,
    "second_prompt": prompt_text(client.prompts[1]),
    "system_prompt_appended": len(client.options.system_prompt["append"]) > 500,
    "agent_class": type(agent).__name__,
    "context_limit": agent.context_manager.context_limit,
}))
"""


def test_patchpal_agent_runs_a_tool_loop_through_the_bridge(tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "a.txt").write_text("hello from a\n")
    env = {
        **os.environ,
        "HOME": str(tmp_path / "home"),
        "USERPROFILE": str(tmp_path / "home"),
        "PATCHPAL_REQUIRE_PERMISSION": "false",
        "PATCHPAL_STREAM_OUTPUT": "true",
        "PATCHPAL_ENABLE_MCP": "false",
    }
    env.pop("PATCHPAL_MODEL", None)
    done = subprocess.run(
        [sys.executable, "-c", AGENT_SCRIPT, str(TESTS_DIR)],
        cwd=repo,
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
    )
    # The spinner leaves terminal escapes in front of the line, so look for the marker.
    lines = [
        line[line.index("RESULT ") :] for line in done.stdout.splitlines() if "RESULT {" in line
    ]
    assert lines, f"agent failed:\nstdout:\n{done.stdout[-3000:]}\nstderr:\n{done.stderr[-3000:]}"
    result = json.loads(lines[-1][len("RESULT ") :])
    assert result["first"] == "a.txt says: hello from a"
    assert "hello from a" in result["tool_result"]  # PatchPal really ran read_file
    assert result["second"] == "Second turn: Thanks!"
    assert result["clients"] == 1  # one Claude Code process for the whole conversation
    assert result["second_prompt"] == "Thanks!"
    assert result["system_prompt_appended"]
    assert result["agent_class"] == "PatchPalAgent"  # 1M context, not TinyAgent
    assert result["context_limit"] >= 200_000
