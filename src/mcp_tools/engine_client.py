"""
Minimal async RESP client used by the MCP tool layer to talk to the engine.

redis-py is deliberately not used here for two reasons:
    1. It's the same argument as writing the server: to claim "from-scratch
       RESP", the whole loop, including the client, must be part of this
       codebase.
    2. redis-py is thread-oriented; a small asyncio-native client fits
       Gradio's event loop without gymnastics.

Reuses miniredis.resp for parsing.
"""
from __future__ import annotations

import asyncio
from typing import List, Optional, Union

from miniredis.resp import Error, RespParser, SimpleString, encode
from miniredis import resp as _resp_mod


# Sentinel objects for the client-side "need more bytes" state. We import the
# server's _INCOMPLETE to bridge the two.
_NEED_MORE_SERVER_SENTINEL = _resp_mod._INCOMPLETE
_NEED_MORE = object()


class ClientError(Exception):
    """The server returned a RESP error, or the connection died."""


# The RespParser was written for the server side (command arrays only).
# For client-side replies a variant that accepts any RESP type is needed.
class ClientRespParser(RespParser):
    def try_parse_reply(self):
        result, consumed = self._parse(self._buf, 0)
        if result is _NEED_MORE_SERVER_SENTINEL:  # server's _INCOMPLETE
            return _NEED_MORE
        del self._buf[:consumed]
        return result


class MiniRedisClient:
    def __init__(self, host: str = "127.0.0.1", port: int = 6380) -> None:
        self.host = host
        self.port = port
        self._reader: Optional[asyncio.StreamReader] = None
        self._writer: Optional[asyncio.StreamWriter] = None
        self._parser = ClientRespParser()
        # Serialize send/recv so overlapping awaits don't interleave frames.
        # Every tool call takes this lock for the full command+reply.
        self._lock = asyncio.Lock()

    async def connect(self) -> None:
        self._reader, self._writer = await asyncio.open_connection(self.host, self.port)

    async def close(self) -> None:
        if self._writer is not None:
            self._writer.close()
            try:
                await self._writer.wait_closed()
            except Exception:
                pass
        self._disconnect()

    def _disconnect(self) -> None:
        if self._writer is not None:
            self._writer.close()
        self._reader = None
        self._writer = None
        self._parser = ClientRespParser()

    async def call(self, *args: Union[str, bytes, int]) -> object:
        """
        Send one command, return the parsed reply. Bulk strings come back as
        bytes; integers as int; simple strings as str; errors are raised.
        """
        # Encode command as a RESP array of bulk strings.
        parts: List[bytes] = []
        for a in args:
            if isinstance(a, bytes):
                parts.append(a)
            elif isinstance(a, str):
                parts.append(a.encode("utf-8"))
            else:
                parts.append(str(a).encode("ascii"))
        frame = encode(parts)  # encoder handles list-of-bytes as array-of-bulk

        async with self._lock:
            for attempt in range(2):
                if self._writer is None or self._reader is None:
                    try:
                        await self.connect()
                    except Exception as e:
                        self._disconnect()
                        if attempt == 1:
                            raise ClientError(f"connection failed: {e}")
                        continue
                
                assert self._reader is not None and self._writer is not None
                
                try:
                    self._writer.write(frame)
                    await self._writer.drain()

                    # Read until the parser yields one complete top-level reply.
                    while True:
                        reply = self._parser.try_parse_reply()
                        if reply is not _NEED_MORE:
                            break
                        chunk = await self._reader.read(4096)
                        if not chunk:
                            raise ClientError("connection closed by server")
                        self._parser.feed(chunk)
                    break
                except Exception as e:
                    self._disconnect()
                    if attempt == 1:
                        if isinstance(e, ClientError):
                            raise
                        raise ClientError(str(e))

        # Unwrap error / simple string.
        if isinstance(reply, Error):
            raise ClientError(reply.value)
        if isinstance(reply, SimpleString):
            return reply.value
        return reply
