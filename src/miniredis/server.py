"""
Asyncio TCP server for miniredis.

Concurrency model (documented in DESIGN.md):
    * One asyncio event loop, one Store instance shared by all connections.
    * Each accepted connection runs a coroutine that reads bytes, feeds them
      to a per-connection RespParser, and writes replies as it completes
      commands. Multiple connections cooperatively share the loop.
    * Because command dispatch is fully synchronous (no `await` inside
      handlers or Store methods), a single command executes atomically with
      respect to every other coroutine on the loop. This provides INCR
      atomicity for free without locks.
    * A background task runs the active expirer on a fixed interval.

Why not threads: the GIL serializes pure-Python critical sections anyway,
and threads would force real locking around the Store for zero throughput
win at the target scale. Asyncio is the honest answer for
"single-process, mostly-CPU, tons-of-tiny-ops."
"""
from __future__ import annotations

import asyncio
import logging
import signal
import sys
from typing import Optional

from .commands import dispatch
from .resp import ProtocolError, RespParser, encode
from .store import Store

log = logging.getLogger("miniredis.server")


class MiniRedisServer:
    def __init__(
        self,
        host: str = "127.0.0.1",
        port: int = 6380,
        maxmemory_bytes: Optional[int] = None,
        active_expire_interval: float = 0.1,
    ) -> None:
        self.host = host
        self.port = port
        self.store = Store(maxmemory_bytes=maxmemory_bytes)
        self._active_expire_interval = active_expire_interval
        self._server: Optional[asyncio.base_events.Server] = None
        self._expirer_task: Optional[asyncio.Task] = None

    async def start(self) -> None:
        self._server = await asyncio.start_server(
            self._handle_client, self.host, self.port,
        )
        self._expirer_task = asyncio.create_task(self._active_expirer())
        addrs = ", ".join(str(s.getsockname()) for s in self._server.sockets)
        log.info("miniredis listening on %s", addrs)

    async def serve_forever(self) -> None:
        assert self._server is not None, "call start() first"
        async with self._server:
            await self._server.serve_forever()

    async def stop(self) -> None:
        if self._expirer_task is not None:
            self._expirer_task.cancel()
            try:
                await self._expirer_task
            except asyncio.CancelledError:
                pass
        if self._server is not None:
            self._server.close()
            await self._server.wait_closed()

    async def _active_expirer(self) -> None:
        try:
            while True:
                await asyncio.sleep(self._active_expire_interval)
                # Run a few sample sweeps per tick if there's a big backlog.
                for _ in range(4):
                    removed = self.store.active_expire_cycle()
                    if removed == 0:
                        break
        except asyncio.CancelledError:
            raise

    async def _handle_client(
        self,
        reader: asyncio.StreamReader,
        writer: asyncio.StreamWriter,
    ) -> None:
        peer = writer.get_extra_info("peername")
        log.debug("client connected: %s", peer)
        parser = RespParser()
        try:
            while True:
                data = await reader.read(4096)
                if not data:
                    break
                parser.feed(data)
                # Drain all complete commands from the buffer before awaiting again.
                # This provides pipelining "for free".
                while True:
                    try:
                        cmd = parser.try_parse()
                    except ProtocolError as e:
                        writer.write(encode(_protocol_err(e)))
                        await writer.drain()
                        return  # close on protocol error
                    if cmd is None:
                        break
                    try:
                        reply = dispatch(cmd, self.store)
                        writer.write(encode(reply))
                    except Exception as e:
                        from .resp import Error
                        log.exception("Unhandled exception during command dispatch")
                        writer.write(encode(Error("ERR internal error")))
                await writer.drain()
        except (ConnectionResetError, BrokenPipeError):
            pass
        finally:
            log.debug("client disconnected: %s", peer)
            try:
                writer.close()
                await writer.wait_closed()
            except Exception:
                pass


def _protocol_err(e: Exception):
    from .resp import Error
    return Error(f"ERR Protocol error: {e}")


async def _amain(host: str, port: int, maxmemory: Optional[int]) -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
    )
    server = MiniRedisServer(host=host, port=port, maxmemory_bytes=maxmemory)
    await server.start()
    try:
        await server.serve_forever()
    finally:
        await server.stop()


def main() -> None:
    """CLI entrypoint: `python -m miniredis.server [--host H] [--port P] [--maxmemory BYTES]`."""
    import argparse
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))
    p = argparse.ArgumentParser(description="miniredis, a hand-rolled Redis-compatible server")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=6380)
    p.add_argument("--maxmemory", type=int, default=None,
                   help="Soft cap in bytes. Above this, approximate-LRU eviction runs.")
    args = p.parse_args()
    try:
        asyncio.run(_amain(args.host, args.port, args.maxmemory))
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
