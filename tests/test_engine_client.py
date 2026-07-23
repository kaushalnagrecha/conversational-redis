import asyncio
import socket

import pytest

from mcp_tools.engine_client import ClientError, MiniRedisClient
from miniredis.server import MiniRedisServer


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.fixture
async def server():
    port = _free_port()
    srv = MiniRedisServer(port=port)
    await srv.start()
    try:
        yield port
    finally:
        await srv.stop()


@pytest.mark.asyncio
async def test_client_basic(server):
    client = MiniRedisClient(port=server)
    try:
        res = await client.call("PING")
        assert res == "PONG"
    finally:
        await client.close()


@pytest.mark.asyncio
async def test_client_reconnect(server):
    client = MiniRedisClient(port=server)
    try:
        assert await client.call("PING") == "PONG"
        
        # Close connection to simulate disconnect
        client._disconnect()
        
        # Should auto-reconnect on next call
        assert await client.call("PING") == "PONG"
    finally:
        await client.close()


@pytest.mark.asyncio
async def test_client_concurrent(server):
    client = MiniRedisClient(port=server)
    try:
        async def do_ping():
            return await client.call("PING")
            
        results = await asyncio.gather(*[do_ping() for _ in range(50)])
        assert all(r == "PONG" for r in results)
    finally:
        await client.close()


@pytest.mark.asyncio
async def test_client_parser_clean(server):
    client = MiniRedisClient(port=server)
    try:
        await client.connect()
        # Inject bad data directly to socket
        client._writer.write(b"garbage\r\n")
        await client._writer.drain()
        
        # Should fail with ClientError
        with pytest.raises(ClientError):
            await client.call("PING")
            
        # Reconnects and parser is clean
        assert await client.call("PING") == "PONG"
    finally:
        await client.close()
