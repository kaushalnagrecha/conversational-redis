"""
RESP (REdis Serialization Protocol), v2.

Why hand-rolled: the whole point of this project is that a real redis-cli can
drive this server. RESP is a small, byte-oriented protocol; owning the parser
end-to-end is the readable core of the engine.

Wire format (RESP2):
    Simple string:   +OK\r\n
    Error:           -ERR msg\r\n
    Integer:         :1000\r\n
    Bulk string:     $6\r\nfoobar\r\n         (length-prefixed, may be nil: $-1\r\n)
    Array:           *2\r\n$3\r\nfoo\r\n$3\r\nbar\r\n   (may be nil: *-1\r\n)

Commands from clients arrive as arrays of bulk strings. We only *emit* the
other types (simple string / integer / error / bulk / array) as replies.

Design choice: the parser is a small streaming state machine driven by a
bytearray buffer. We do NOT block on reads inside the parser, the caller
feeds bytes via feed() and calls try_parse() to pull out one complete
message at a time. This keeps the parser reusable from asyncio and from
sync tests without any I/O coupling.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Union

CRLF = b"\r\n"


class ProtocolError(Exception):
    """Malformed RESP on the wire. Connection should be closed."""


# ---------- Reply value types (what commands return) ---------- #

@dataclass
class SimpleString:
    value: str  # +OK, +PONG, etc.


@dataclass
class Error:
    value: str  # -ERR ...


# Bulk = bytes | None (None -> $-1\r\n)
# Integer = int
# Array = list[Reply] | None
Reply = Union[SimpleString, Error, int, bytes, None, list]


# ---------- Serializer (engine -> client) ---------- #

def encode(value: Reply) -> bytes:
    """Serialize a reply value to RESP bytes."""
    if isinstance(value, SimpleString):
        # Simple strings must not contain CR/LF.
        return b"+" + value.value.encode("utf-8") + CRLF
    if isinstance(value, Error):
        return b"-" + value.value.encode("utf-8") + CRLF
    if isinstance(value, bool):
        # Guard: bool is a subclass of int in Python. Treat as integer 0/1.
        return b":" + (b"1" if value else b"0") + CRLF
    if isinstance(value, int):
        return b":" + str(value).encode("ascii") + CRLF
    if value is None:
        return b"$-1" + CRLF  # nil bulk
    if isinstance(value, (bytes, bytearray)):
        return b"$" + str(len(value)).encode("ascii") + CRLF + bytes(value) + CRLF
    if isinstance(value, str):
        b = value.encode("utf-8")
        return b"$" + str(len(b)).encode("ascii") + CRLF + b + CRLF
    if isinstance(value, list):
        parts = [b"*" + str(len(value)).encode("ascii") + CRLF]
        for item in value:
            parts.append(encode(item))
        return b"".join(parts)
    raise TypeError(f"Cannot RESP-encode value of type {type(value).__name__}")


# ---------- Streaming parser (client -> engine) ---------- #

class RespParser:
    """
    Incremental RESP parser. Feed bytes, then repeatedly call try_parse() to
    consume complete top-level messages. Returns None when more bytes are
    needed; raises ProtocolError on malformed input.

    Clients send commands as arrays of bulk strings (the "inline" command
    variant is deliberately unsupported, redis-cli always uses arrays).
    """

    def __init__(self) -> None:
        self._buf = bytearray()

    def feed(self, data: bytes) -> None:
        self._buf.extend(data)

    def try_parse(self) -> Optional[list]:
        """
        Attempt to parse one complete message. Returns a list of bulk strings
        (the command + args) on success, or None if the buffer is incomplete.
        """
        result, consumed = self._parse(self._buf, 0)
        if result is _INCOMPLETE:
            return None
        # Success: drop the consumed prefix.
        del self._buf[:consumed]
        if not isinstance(result, list):
            # Redis clients only send arrays. Anything else is a protocol error.
            raise ProtocolError(f"expected array command, got {type(result).__name__}")
        # Command arrays are arrays of bulk strings; verify.
        for item in result:
            if not isinstance(item, (bytes, bytearray)):
                raise ProtocolError("command array must contain bulk strings")
        return [bytes(x) for x in result]

    # --- internals --- #

    def _parse(self, buf: bytearray, i: int):
        """
        Parse one RESP value starting at index i.
        Returns (value, new_index) on success, or (_INCOMPLETE, i) if more
        bytes are needed. Raises ProtocolError on malformed input.
        """
        if i >= len(buf):
            return _INCOMPLETE, i
        tag = buf[i:i + 1]
        if tag == b"+":
            line, j = _read_line(buf, i + 1)
            if line is None:
                return _INCOMPLETE, i
            return SimpleString(line.decode("utf-8")), j
        if tag == b"-":
            line, j = _read_line(buf, i + 1)
            if line is None:
                return _INCOMPLETE, i
            return Error(line.decode("utf-8")), j
        if tag == b":":
            line, j = _read_line(buf, i + 1)
            if line is None:
                return _INCOMPLETE, i
            try:
                return int(line), j
            except ValueError as e:
                raise ProtocolError(f"bad integer: {line!r}") from e
        if tag == b"$":
            line, j = _read_line(buf, i + 1)
            if line is None:
                return _INCOMPLETE, i
            try:
                n = int(line)
            except ValueError as e:
                raise ProtocolError(f"bad bulk length: {line!r}") from e
            if n == -1:
                return None, j
            if n < 0:
                raise ProtocolError(f"negative bulk length: {n}")
            # need n bytes + CRLF
            end = j + n
            if end + 2 > len(buf):
                return _INCOMPLETE, i
            if buf[end:end + 2] != CRLF:
                raise ProtocolError("bulk string missing trailing CRLF")
            return bytes(buf[j:end]), end + 2
        if tag == b"*":
            line, j = _read_line(buf, i + 1)
            if line is None:
                return _INCOMPLETE, i
            try:
                n = int(line)
            except ValueError as e:
                raise ProtocolError(f"bad array length: {line!r}") from e
            if n == -1:
                return None, j
            if n < 0:
                raise ProtocolError(f"negative array length: {n}")
            items = []
            cursor = j
            for _ in range(n):
                item, cursor = self._parse(buf, cursor)
                if item is _INCOMPLETE:
                    return _INCOMPLETE, i
                items.append(item)
            return items, cursor
        raise ProtocolError(f"unknown RESP tag: {tag!r}")


# Sentinel for "need more bytes". Using a unique object avoids ambiguity with
# legitimate None values (nil bulk / nil array).
_INCOMPLETE = object()


def _read_line(buf: bytearray, i: int):
    """Find CRLF starting at i. Returns (line_bytes, index_after_crlf) or (None, i)."""
    j = buf.find(CRLF, i)
    if j < 0:
        return None, i
    return bytes(buf[i:j]), j + 2
