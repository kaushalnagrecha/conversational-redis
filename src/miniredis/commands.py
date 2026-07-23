"""
Command dispatch. Each handler takes the parsed args (list of bytes, minus
the command name) and a Store, and returns a Reply value that resp.encode()
can serialize.

Handlers are pure with respect to the wire, no I/O here. The server layer
does the reading/writing; this module is unit-testable without sockets.

Only the subset called out in FR7.A3 is implemented:
    PING, SET (EX/PX), GET, DEL, EXISTS, EXPIRE, TTL, INCR, DECR,
    KEYS, SCAN, FLUSHDB
Plus COMMAND (returns []) so redis-cli doesn't complain at startup, and a
non-standard FLUSHPREFIX used by the MCP namespace-flush tool.
"""
from __future__ import annotations

from typing import Callable, Dict, List

from .resp import Error, Reply, SimpleString
from .store import Store

Handler = Callable[[List[bytes], Store], Reply]

OK = SimpleString("OK")
PONG = SimpleString("PONG")


def _wrong_args(name: str) -> Error:
    return Error(f"ERR wrong number of arguments for '{name.lower()}' command")


def _cmd_ping(args: List[bytes], store: Store) -> Reply:
    if len(args) == 0:
        return PONG
    if len(args) == 1:
        # PING <msg> echoes msg as a bulk string (Redis behavior).
        return args[0]
    return _wrong_args("ping")


def _cmd_set(args: List[bytes], store: Store) -> Reply:
    # SET key value [EX seconds | PX milliseconds]
    if len(args) < 2:
        return _wrong_args("set")
    key, value = args[0], args[1]
    ttl_seconds = None
    has_ex = False
    has_px = False
    i = 2
    while i < len(args):
        opt = args[i].upper()
        if opt == b"EX":
            if has_px:
                return Error("ERR syntax error")
            has_ex = True
            if i + 1 >= len(args):
                return Error("ERR syntax error")
            try:
                ttl_seconds = float(args[i + 1])
            except ValueError:
                return Error("ERR value is not an integer or out of range")
            i += 2
        elif opt == b"PX":
            if has_ex:
                return Error("ERR syntax error")
            has_px = True
            if i + 1 >= len(args):
                return Error("ERR syntax error")
            try:
                ttl_seconds = float(args[i + 1]) / 1000.0
            except ValueError:
                return Error("ERR value is not an integer or out of range")
            i += 2
        else:
            return Error("ERR syntax error")
    store.set(key, value, ttl_seconds=ttl_seconds)
    return OK


def _cmd_get(args: List[bytes], store: Store) -> Reply:
    if len(args) != 1:
        return _wrong_args("get")
    return store.get(args[0])  # bytes or None


def _cmd_del(args: List[bytes], store: Store) -> Reply:
    if len(args) < 1:
        return _wrong_args("del")
    n = 0
    for k in args:
        if store.delete(k):
            n += 1
    return n


def _cmd_exists(args: List[bytes], store: Store) -> Reply:
    if len(args) < 1:
        return _wrong_args("exists")
    n = 0
    for k in args:
        if store.exists(k):
            n += 1
    return n


def _cmd_expire(args: List[bytes], store: Store) -> Reply:
    if len(args) != 2:
        return _wrong_args("expire")
    try:
        ttl = int(args[1])
    except ValueError:
        return Error("ERR value is not an integer or out of range")
    return 1 if store.expire(args[0], ttl) else 0


def _cmd_ttl(args: List[bytes], store: Store) -> Reply:
    if len(args) != 1:
        return _wrong_args("ttl")
    return store.ttl(args[0])


def _cmd_incr(args: List[bytes], store: Store) -> Reply:
    if len(args) != 1:
        return _wrong_args("incr")
    try:
        return store.incr_by(args[0], 1)
    except ValueError as e:
        return Error(f"ERR {e}")


def _cmd_decr(args: List[bytes], store: Store) -> Reply:
    if len(args) != 1:
        return _wrong_args("decr")
    try:
        return store.incr_by(args[0], -1)
    except ValueError as e:
        return Error(f"ERR {e}")


def _cmd_incrby(args: List[bytes], store: Store) -> Reply:
    if len(args) != 2:
        return _wrong_args("incrby")
    try:
        delta = int(args[1])
    except ValueError:
        return Error("ERR value is not an integer or out of range")
    try:
        return store.incr_by(args[0], delta)
    except ValueError as e:
        return Error(f"ERR {e}")


def _cmd_decrby(args: List[bytes], store: Store) -> Reply:
    if len(args) != 2:
        return _wrong_args("decrby")
    try:
        delta = int(args[1])
    except ValueError:
        return Error("ERR value is not an integer or out of range")
    try:
        return store.incr_by(args[0], -delta)
    except ValueError as e:
        return Error(f"ERR {e}")


def _cmd_keys(args: List[bytes], store: Store) -> Reply:
    if len(args) != 1:
        return _wrong_args("keys")
    return store.keys(args[0])


def _cmd_scan(args: List[bytes], store: Store) -> Reply:
    # SCAN cursor [MATCH pattern] [COUNT n]
    if len(args) < 1:
        return _wrong_args("scan")
    try:
        cursor = int(args[0])
        if cursor < 0: return Error("ERR invalid cursor")
    except ValueError:
        return Error("ERR invalid cursor")
    pattern = b"*"
    count = 10
    i = 1
    while i < len(args):
        opt = args[i].upper()
        if opt == b"MATCH" and i + 1 < len(args):
            pattern = args[i + 1]
            i += 2
        elif opt == b"COUNT" and i + 1 < len(args):
            try:
                count = int(args[i + 1])
            except ValueError:
                return Error("ERR value is not an integer or out of range")
            i += 2
        else:
            return Error("ERR syntax error")
    next_cursor, keys = store.scan(cursor, pattern, count)
    # SCAN reply is a 2-element array: [cursor_as_bulk_string, [keys...]]
    return [str(next_cursor).encode("ascii"), keys]


def _cmd_flushdb(args: List[bytes], store: Store) -> Reply:
    store.flushdb()
    return OK


def _cmd_flushprefix(args: List[bytes], store: Store) -> Reply:
    # Non-standard convenience for MCP session isolation. Not exposed to
    # end users via the chat UI, only the MCP tool calls this.
    if len(args) != 1:
        return _wrong_args("flushprefix")
    return store.flush_prefix(args[0])


def _cmd_command(args: List[bytes], store: Store) -> Reply:
    # Minimal COMMAND reply so redis-cli doesn't error on startup.
    return []


def _cmd_dbsize(args: List[bytes], store: Store) -> Reply:
    return store.size()


def _cmd_hello(args: List[bytes], store: Store) -> Reply:
    # redis-py v5+ sends HELLO on connect for RESP3 negotiation.
    # Return a minimal reply indicating we speak RESP2 only.
    # The reply is a list of alternating key-value pairs (RESP2 map
    # emulation): [server, miniredis, version, 0.1.0, proto, 2].
    return [b"server", b"miniredis", b"version", b"0.1.0", b"proto", b"2"]


def _cmd_client(args: List[bytes], store: Store) -> Reply:
    # CLIENT SETNAME, CLIENT GETNAME, etc. Just return OK.
    return OK


HANDLERS: Dict[bytes, Handler] = {
    b"PING": _cmd_ping,
    b"SET": _cmd_set,
    b"GET": _cmd_get,
    b"DEL": _cmd_del,
    b"EXISTS": _cmd_exists,
    b"EXPIRE": _cmd_expire,
    b"TTL": _cmd_ttl,
    b"INCR": _cmd_incr,
    b"DECR": _cmd_decr,
    b"INCRBY": _cmd_incrby,
    b"DECRBY": _cmd_decrby,
    b"KEYS": _cmd_keys,
    b"SCAN": _cmd_scan,
    b"FLUSHDB": _cmd_flushdb,
    b"FLUSHPREFIX": _cmd_flushprefix,
    b"COMMAND": _cmd_command,
    b"DBSIZE": _cmd_dbsize,
    b"HELLO": _cmd_hello,
    b"CLIENT": _cmd_client,
}


def dispatch(command: List[bytes], store: Store) -> Reply:
    """
    Dispatch one parsed command. `command[0]` is the command name.
    Returns a Reply, the caller (server) encodes and writes it.
    """
    if not command:
        return Error("ERR empty command")
    name = command[0].upper()
    handler = HANDLERS.get(name)
    if handler is None:
        return Error(f"ERR unknown command '{name.decode('utf-8', errors='replace')}'")
    return handler(command[1:], store)
