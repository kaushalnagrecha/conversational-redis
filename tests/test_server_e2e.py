"""
End-to-end wire test: drive the running server with the *real* redis-py
client. If this passes, real redis-cli talks to the engine too, same protocol.
"""
import asyncio
import socket

import pytest

from miniredis.server import MiniRedisServer


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.fixture
async def server():
    port = _free_port()
    srv = MiniRedisServer(port=port, active_expire_interval=0.05)
    await srv.start()
    try:
        yield port
    finally:
        await srv.stop()


@pytest.mark.asyncio
async def test_real_redis_client_end_to_end(server):
    port = server
    import redis

    def _drive():
        r = redis.Redis(host="127.0.0.1", port=port, decode_responses=False, protocol=2)
        try:
            assert r.ping() is True
            assert r.set("k", "v") is True
            assert r.get("k") == b"v"
            assert r.incr("counter") == 1
            assert r.incr("counter") == 2
            assert r.set("temp", "x", ex=1) is True
            assert r.ttl("temp") in (1, 0)  # very tight race window
            assert set(r.keys("*")) == {b"k", b"counter", b"temp"}
            assert r.delete("k") == 1
            assert r.exists("k") == 0
        finally:
            r.close()

    await asyncio.to_thread(_drive)


@pytest.mark.asyncio
async def test_expiry_via_real_client(server):
    port = server
    import redis

    def _drive():
        r = redis.Redis(host="127.0.0.1", port=port, decode_responses=False, protocol=2)
        try:
            r.set("gone", "soon", px=50)  # 50 ms
            import time
            time.sleep(0.15)
            assert r.get("gone") is None
        finally:
            r.close()

    await asyncio.to_thread(_drive)


@pytest.mark.asyncio
async def test_extended_commands_via_real_client(server):
    port = server
    import redis
    import redis.exceptions

    def _drive():
        r = redis.Redis(host="127.0.0.1", port=port, decode_responses=False, protocol=2)
        try:
            # SCAN cursor iteration
            r.set("k1", "v")
            r.set("k2", "v")
            r.set("k3", "v")
            cursor = 0
            keys = []
            while True:
                cursor, batch = r.scan(cursor)
                keys.extend(batch)
                if cursor == 0:
                    break
            assert len(keys) >= 3
            
            # DECR
            assert r.decr("dec_key") == -1
            assert r.decr("dec_key") == -2
            
            # FLUSHDB
            r.flushdb()
            assert len(r.keys("*")) == 0
            
            # EXPIRE integer validation
            r.set("exp_key", "v")
            assert r.expire("exp_key", 5) is True
            
            # SCAN negative cursor
            with pytest.raises(redis.exceptions.ResponseError):
                r.execute_command("SCAN", "-1")
                
            # SET EX and PX
            with pytest.raises(redis.exceptions.ResponseError):
                r.execute_command("SET", "k", "v", "EX", "10", "PX", "10000")
        finally:
            r.close()

    await asyncio.to_thread(_drive)
