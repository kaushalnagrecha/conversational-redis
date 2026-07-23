"""
Orchestrator loop with a scripted MockBackend. Verifies:
  * multi-step tool chaining
  * tool-call cap enforcement
  * tool errors surface (no fabrication)
  * usage accounting
"""
import asyncio
import socket
from typing import List

import pytest

from mcp_tools import MiniRedisClient, ToolRegistry
from mcp_tools.tools import TOOL_SCHEMAS
from miniredis.server import MiniRedisServer
from orchestrator import Orchestrator, ToolExecutor
from orchestrator.loop import Backend, Message, UsageStats


class ScriptedBackend(Backend):
    """Emits a scripted sequence of assistant Messages."""
    name = "scripted"

    def __init__(self, script: List[Message]):
        self._script = list(script)

    async def step(self, history, tools):
        msg = self._script.pop(0)
        return msg, UsageStats(input_tokens=5, output_tokens=5,
                               tool_calls=len(msg.tool_calls))


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.fixture
async def executor():
    port = _free_port()
    srv = MiniRedisServer(port=port)
    await srv.start()
    client = MiniRedisClient(port=port)
    reg = ToolRegistry(client)
    ex = ToolExecutor(reg, session_id="test")
    try:
        yield ex
    finally:
        await client.close()
        await srv.stop()


@pytest.mark.asyncio
async def test_single_tool_then_reply(executor):
    backend = ScriptedBackend([
        Message(role="assistant", tool_calls=[{
            "id": "1", "name": "cache_set",
            "arguments": {"key": "k", "value": "v", "ttl_seconds": 60},
        }]),
        Message(role="assistant", content="stored k=v for 60s"),
    ])
    orch = Orchestrator(backend, executor)
    reply, usage = await orch.chat("cache k=v for a minute")
    assert reply == "stored k=v for 60s"
    assert usage.tool_calls == 1


@pytest.mark.asyncio
async def test_multi_step_chain(executor):
    backend = ScriptedBackend([
        Message(role="assistant", tool_calls=[{
            "id": "1", "name": "cache_set", "arguments": {"key": "k", "value": "v"},
        }]),
        Message(role="assistant", tool_calls=[{
            "id": "2", "name": "cache_ttl", "arguments": {"key": "k"},
        }]),
        Message(role="assistant", content="done"),
    ])
    orch = Orchestrator(backend, executor)
    reply, usage = await orch.chat("set k and tell me its ttl")
    assert reply == "done"
    assert usage.tool_calls == 2


@pytest.mark.asyncio
async def test_tool_error_surfaces(executor):
    """Bad key → error result flows into history; model can choose to report."""
    script = [
        Message(role="assistant", tool_calls=[{
            "id": "1", "name": "cache_set",
            "arguments": {"key": "bad key!", "value": "v"},
        }]),
        Message(role="assistant", content="the set failed"),
    ]
    orch = Orchestrator(ScriptedBackend(script), executor)
    reply, _ = await orch.chat("set bad key")
    # The tool result in history should contain 'error'.
    tool_msgs = [m for m in orch._history if m.role == "tool"]
    assert tool_msgs and "error" in tool_msgs[-1].content
    assert reply == "the set failed"


@pytest.mark.asyncio
async def test_tool_call_cap(executor):
    from orchestrator.loop import MAX_TOOL_CALLS_PER_TURN
    # Script a message that requests way more calls than the cap in one step.
    over = MAX_TOOL_CALLS_PER_TURN + 1
    backend = ScriptedBackend([
        Message(role="assistant", tool_calls=[
            {"id": str(i), "name": "cache_get", "arguments": {"key": f"k{i}"}}
            for i in range(over)
        ]),
    ])
    orch = Orchestrator(backend, executor)
    reply, _ = await orch.chat("read many keys")
    assert "cap" in reply.lower()
