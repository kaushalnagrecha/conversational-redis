"""MCP tool layer: arg validation, namespacing, audit events."""
import asyncio
import socket

import pytest

from mcp_tools import MiniRedisClient, ToolError, ToolRegistry
from miniredis.server import MiniRedisServer


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.fixture
async def registry():
    port = _free_port()
    srv = MiniRedisServer(port=port)
    await srv.start()
    client = MiniRedisClient(port=port)
    events = []
    reg = ToolRegistry(client, audit_sink=events.append)
    try:
        yield reg, events
    finally:
        await client.close()
        await srv.stop()


@pytest.mark.asyncio
async def test_key_validation(registry):
    reg, _ = registry
    with pytest.raises(ToolError):
        await reg.cache_set("s", "", "v")
    with pytest.raises(ToolError):
        await reg.cache_set("s", "bad key!", "v")
    with pytest.raises(ToolError):
        await reg.cache_set("s", "k", "v", ttl_seconds=-5)
    with pytest.raises(ToolError):
        await reg.cache_set("s", "k", "v", ttl_seconds=10**9)


@pytest.mark.asyncio
async def test_value_size_cap(registry):
    reg, _ = registry
    huge = "x" * (65 * 1024)  # over 64 KiB cap
    with pytest.raises(ToolError):
        await reg.cache_set("s", "k", huge)


@pytest.mark.asyncio
async def test_session_isolation(registry):
    reg, _ = registry
    await reg.cache_set("alice", "shared_key", "alice-value")
    await reg.cache_set("bob", "shared_key", "bob-value")
    assert (await reg.cache_get("alice", "shared_key"))["value"] == "alice-value"
    assert (await reg.cache_get("bob", "shared_key"))["value"] == "bob-value"
    # Flush alice; bob untouched.
    await reg.flush_namespace("alice")
    assert (await reg.cache_get("alice", "shared_key"))["value"] is None
    assert (await reg.cache_get("bob", "shared_key"))["value"] == "bob-value"


@pytest.mark.asyncio
async def test_audit_events_render_cli(registry):
    reg, events = registry
    await reg.cache_set("s", "foo", "bar baz", ttl_seconds=60)
    ev = events[-1]
    assert ev.tool == "cache_set"
    assert ev.ok
    assert ev.rendered_cli == "SET foo 'bar baz' EX 60"
    assert ev.args["key"] == "foo"


@pytest.mark.asyncio
async def test_incr_via_tool_atomic(registry):
    """Concurrent tool-layer INCRs must sum correctly (proves lock ordering)."""
    reg, _ = registry
    async def bump():
        for _ in range(50):
            await reg.cache_incr("s", "n", by=1)
    await asyncio.gather(*[bump() for _ in range(4)])
    res = await reg.cache_get("s", "n")
    assert res["value"] == "200"


@pytest.mark.asyncio
async def test_ttl_validation(registry):
    reg, _ = registry
    # Float TTL should round up to 1
    await reg.cache_set("s", "k", "v", ttl_seconds=0.5)
    res = await reg.cache_ttl("s", "k")
    assert res["ttl_seconds"] > 0
    
    # Boolean TTL should be rejected
    with pytest.raises(ToolError):
        await reg.cache_set("s", "k", "v", ttl_seconds=True)


@pytest.mark.asyncio
async def test_incr_validation(registry):
    reg, _ = registry
    with pytest.raises(ToolError):
        await reg.cache_incr("s", "k", by=True)


@pytest.mark.asyncio
async def test_very_large_keys(registry):
    reg, _ = registry
    huge_key = "k" * 257
    with pytest.raises(ToolError):
        await reg.cache_set("s", huge_key, "v")
