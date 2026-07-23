"""
Typed MCP tools. These are the tools the LLM (and any external MCP client)
sees. Every tool:

    1. Validates its arguments (bounds, charset, size caps).
    2. Prefixes the key with the session namespace so concurrent visitors
       don't collide (FR7.D3).
    3. Sends the corresponding RESP command to the engine.
    4. Emits a structured audit event {tool, args, rendered_cli, result,
       session_id, ts} that the UI turns into the live redis-cli log.

Rendered CLI is *derived from the typed args*, never parsed back into
anything executable. This is the whole point of the design decision in
DESIGN.md, the LLM never touches shell strings.
"""
from __future__ import annotations

import asyncio
import re
import shlex
import time
from dataclasses import asdict, dataclass, field
from typing import Any, Awaitable, Callable, Dict, List, Optional

from .engine_client import ClientError, MiniRedisClient

# --- limits (see NFR7.1, NFR7.3) --- #
MAX_KEY_LEN = 256
MAX_VALUE_BYTES = 64 * 1024      # 64 KiB per value, plenty for a demo
MAX_TTL_SECONDS = 24 * 3600      # 1 day
MAX_KEYS_PER_NAMESPACE = 10_000  # per-session soft cap
# Keys are user-visible strings; keep them printable-ASCII-only to keep the
# CLI log readable and avoid smuggling control chars into logs.
KEY_RE = re.compile(r"^[A-Za-z0-9:_\-./]+$")


class ToolError(Exception):
    """Structured tool failure. Message goes back to the LLM verbatim."""


@dataclass
class AuditEvent:
    ts: float
    session_id: str
    tool: str
    args: Dict[str, Any]
    rendered_cli: str
    ok: bool
    result: Any = None
    error: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


AuditSink = Callable[[AuditEvent], None]


class ToolRegistry:
    """
    Owns the shared engine client + audit sink. Each tool method is bound to
    a session_id at call time (the UI supplies it).

    We keep one long-lived MiniRedisClient, the engine multiplexes many
    "sessions" over a single RESP connection using keyspace prefixes.
    """

    NS_PREFIX = "sess:"

    def __init__(self, client: MiniRedisClient, audit_sink: Optional[AuditSink] = None) -> None:
        self._client = client
        self._audit_sink = audit_sink or (lambda ev: None)

    # --- utilities --- #

    def _ns(self, session_id: str, key: str) -> str:
        return f"{self.NS_PREFIX}{session_id}:{key}"

    def _strip_ns(self, session_id: str, full_key: str) -> str:
        prefix = f"{self.NS_PREFIX}{session_id}:"
        return full_key[len(prefix):] if full_key.startswith(prefix) else full_key

    @staticmethod
    def _validate_key(key: str) -> None:
        if not isinstance(key, str) or not key:
            raise ToolError("key must be a non-empty string")
        if len(key) > MAX_KEY_LEN:
            raise ToolError(f"key too long (max {MAX_KEY_LEN} chars)")
        if not KEY_RE.match(key):
            raise ToolError("key must match [A-Za-z0-9:_-./]+")

    @staticmethod
    def _validate_value(value: str) -> bytes:
        if not isinstance(value, str):
            raise ToolError("value must be a string")
        b = value.encode("utf-8")
        if len(b) > MAX_VALUE_BYTES:
            raise ToolError(f"value too large (max {MAX_VALUE_BYTES} bytes)")
        return b

    @staticmethod
    def _validate_ttl(ttl: Optional[float]) -> Optional[int]:
        if ttl is None:
            return None
        if type(ttl) is bool:
            raise ToolError("ttl_seconds must be a positive integer, not a boolean")
        if not isinstance(ttl, (int, float)) or ttl <= 0:
            raise ToolError("ttl_seconds must be a positive number")
        if ttl > MAX_TTL_SECONDS:
            raise ToolError(f"ttl_seconds too large (max {MAX_TTL_SECONDS})")
        # Redis EX only accepts integer seconds; round up sub-second values
        # so we never send EX 0 (which would immediately evict).
        return max(1, int(ttl))

    async def _enforce_ns_cap(self, session_id: str) -> None:
        # Cheap check: DBSIZE isn't per-namespace, so KEYS with the session
        # prefix is used. Fine at 10k; revisit for larger.
        pattern = f"{self.NS_PREFIX}{session_id}:*"
        keys = await self._client.call("KEYS", pattern)
        if isinstance(keys, list) and len(keys) >= MAX_KEYS_PER_NAMESPACE:
            raise ToolError(
                f"namespace key cap reached ({MAX_KEYS_PER_NAMESPACE}); "
                "use flush_namespace() to clear"
            )

    def _emit(self, event: AuditEvent) -> None:
        try:
            self._audit_sink(event)
        except Exception:
            # Audit sink errors must never take out the tool call.
            pass

    async def _wrap(self, session_id: str, name: str, args: Dict[str, Any],
                    rendered_cli: str, coro: Awaitable) -> Any:
        try:
            result = await coro
            self._emit(AuditEvent(
                ts=time.time(), session_id=session_id, tool=name,
                args=args, rendered_cli=rendered_cli, ok=True, result=_jsonable(result),
            ))
            return result
        except (ToolError, ClientError) as e:
            self._emit(AuditEvent(
                ts=time.time(), session_id=session_id, tool=name,
                args=args, rendered_cli=rendered_cli, ok=False, error=str(e),
            ))
            raise

    # ------------ Tools ------------ #
    # Signatures/docstrings are the LLM-facing schema. Keep them precise.

    async def cache_set(
        self, session_id: str, key: str, value: str,
        ttl_seconds: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Store a string value under `key`. Optional `ttl_seconds` sets expiry."""
        self._validate_key(key)
        vbytes = self._validate_value(value)
        ttl = self._validate_ttl(ttl_seconds)
        await self._enforce_ns_cap(session_id)
        full = self._ns(session_id, key)
        cli = _render_set(key, value, ttl)
        args = {"key": key, "value": value, "ttl_seconds": ttl}

        async def _do():
            if ttl is None:
                await self._client.call("SET", full, vbytes)
            else:
                await self._client.call("SET", full, vbytes, "EX", str(ttl))
            return {"ok": True}

        return await self._wrap(session_id, "cache_set", args, cli, _do())

    async def cache_get(self, session_id: str, key: str) -> Dict[str, Any]:
        """Fetch the value stored under `key`. Returns {value: str|None}."""
        self._validate_key(key)
        cli = f"GET {_quote(key)}"

        async def _do():
            result = await self._client.call("GET", self._ns(session_id, key))
            if result is None:
                return {"value": None}
            return {"value": result.decode("utf-8", errors="replace")}

        return await self._wrap(session_id, "cache_get", {"key": key}, cli, _do())

    async def cache_delete(self, session_id: str, key: str) -> Dict[str, Any]:
        """Delete a single key. Returns {deleted: bool}."""
        self._validate_key(key)
        cli = f"DEL {_quote(key)}"

        async def _do():
            n = await self._client.call("DEL", self._ns(session_id, key))
            return {"deleted": bool(n)}

        return await self._wrap(session_id, "cache_delete", {"key": key}, cli, _do())

    async def cache_exists(self, session_id: str, key: str) -> Dict[str, Any]:
        """Check whether `key` exists. Returns {exists: bool}."""
        self._validate_key(key)
        cli = f"EXISTS {_quote(key)}"

        async def _do():
            n = await self._client.call("EXISTS", self._ns(session_id, key))
            return {"exists": bool(n)}

        return await self._wrap(session_id, "cache_exists", {"key": key}, cli, _do())

    async def cache_expire(self, session_id: str, key: str, ttl_seconds: float) -> Dict[str, Any]:
        """Set expiry on an existing key. Returns {ok: bool} (false if key missing)."""
        self._validate_key(key)
        ttl = self._validate_ttl(ttl_seconds)
        assert ttl is not None
        cli = f"EXPIRE {_quote(key)} {int(ttl)}"

        async def _do():
            n = await self._client.call("EXPIRE", self._ns(session_id, key), str(ttl))
            return {"ok": bool(n)}

        return await self._wrap(session_id, "cache_expire", {"key": key, "ttl_seconds": ttl}, cli, _do())

    async def cache_ttl(self, session_id: str, key: str) -> Dict[str, Any]:
        """Get remaining seconds. -2 = missing key, -1 = no TTL, else seconds."""
        self._validate_key(key)
        cli = f"TTL {_quote(key)}"

        async def _do():
            n = await self._client.call("TTL", self._ns(session_id, key))
            return {"ttl_seconds": int(n)}

        return await self._wrap(session_id, "cache_ttl", {"key": key}, cli, _do())

    async def cache_incr(self, session_id: str, key: str, by: int = 1) -> Dict[str, Any]:
        """Atomically add `by` to an integer counter. Returns {value: int}."""
        self._validate_key(key)
        if type(by) is bool or not isinstance(by, int):
            raise ToolError("by must be an integer")
        cli = f"INCRBY {_quote(key)} {by}" if by != 1 else f"INCR {_quote(key)}"
        args = {"key": key, "by": by}

        async def _do():
            if by == 1:
                n = await self._client.call("INCR", self._ns(session_id, key))
            else:
                n = await self._client.call("INCRBY", self._ns(session_id, key), str(by))
            return {"value": int(n)}

        return await self._wrap(session_id, "cache_incr", args, cli, _do())

    async def list_keys(self, session_id: str, pattern: str = "*") -> Dict[str, Any]:
        """List keys in this session matching a glob pattern. Returns {keys: [str]}."""
        if not isinstance(pattern, str) or len(pattern) > MAX_KEY_LEN:
            raise ToolError("pattern must be a string, max 256 chars")
        full_pattern = f"{self.NS_PREFIX}{session_id}:{pattern}"
        cli = f"KEYS {_quote(pattern)}"

        async def _do():
            keys = await self._client.call("KEYS", full_pattern)
            if not isinstance(keys, list):
                return {"keys": []}
            stripped = [self._strip_ns(session_id, k.decode("utf-8", errors="replace"))
                        for k in keys]
            return {"keys": stripped}

        return await self._wrap(session_id, "list_keys", {"pattern": pattern}, cli, _do())

    async def flush_namespace(self, session_id: str) -> Dict[str, Any]:
        """Delete every key belonging to the current session. Returns {removed: int}."""
        prefix = f"{self.NS_PREFIX}{session_id}:"
        cli = f"FLUSHPREFIX {_quote(prefix)}"

        async def _do():
            n = await self._client.call("FLUSHPREFIX", prefix)
            return {"removed": int(n) if isinstance(n, int) else 0}

        return await self._wrap(session_id, "flush_namespace", {}, cli, _do())


# ------------ Formatting helpers ------------ #

def _quote(s: str) -> str:
    """Shell-safe rendering for the CLI log. Uses shlex; short & unambiguous."""
    return shlex.quote(s)


def _render_set(key: str, value: str, ttl: Optional[float]) -> str:
    base = f"SET {_quote(key)} {_quote(value)}"
    if ttl is not None:
        base += f" EX {int(ttl)}"
    return base


def _jsonable(v: Any) -> Any:
    """Best-effort JSON-safe coercion for audit payloads."""
    if isinstance(v, bytes):
        return v.decode("utf-8", errors="replace")
    if isinstance(v, dict):
        return {k: _jsonable(x) for k, x in v.items()}
    if isinstance(v, list):
        return [_jsonable(x) for x in v]
    return v


# ------------ JSON tool-schema (for the LLM) ------------ #
# Emitted in the shape Anthropic and HF Inference both accept for tool use.
# Session ID is *not* an LLM-visible arg, the orchestrator injects it.

TOOL_SCHEMAS: List[Dict[str, Any]] = [
    {
        "name": "cache_set",
        "description": "Store a string value under a key. Optional ttl_seconds sets expiry.",
        "input_schema": {
            "type": "object",
            "properties": {
                "key": {"type": "string", "description": "Cache key (letters/digits/:_-./)"},
                "value": {"type": "string", "description": "String value to store"},
                "ttl_seconds": {"type": "integer", "description": "Optional expiry in seconds"},
            },
            "required": ["key", "value"],
        },
    },
    {
        "name": "cache_get",
        "description": "Fetch the value stored under a key. Returns null if missing.",
        "input_schema": {
            "type": "object",
            "properties": {"key": {"type": "string"}},
            "required": ["key"],
        },
    },
    {
        "name": "cache_delete",
        "description": "Delete a single key.",
        "input_schema": {
            "type": "object",
            "properties": {"key": {"type": "string"}},
            "required": ["key"],
        },
    },
    {
        "name": "cache_exists",
        "description": "Check whether a key exists.",
        "input_schema": {
            "type": "object",
            "properties": {"key": {"type": "string"}},
            "required": ["key"],
        },
    },
    {
        "name": "cache_expire",
        "description": "Set/refresh expiry on an existing key.",
        "input_schema": {
            "type": "object",
            "properties": {
                "key": {"type": "string"},
                "ttl_seconds": {"type": "integer"},
            },
            "required": ["key", "ttl_seconds"],
        },
    },
    {
        "name": "cache_ttl",
        "description": "Get remaining seconds. -2 = missing, -1 = no TTL, else seconds.",
        "input_schema": {
            "type": "object",
            "properties": {"key": {"type": "string"}},
            "required": ["key"],
        },
    },
    {
        "name": "cache_incr",
        "description": "Atomically increment an integer counter (creates at 0 if missing).",
        "input_schema": {
            "type": "object",
            "properties": {
                "key": {"type": "string"},
                "by": {"type": "integer", "description": "Delta (default 1, may be negative)"},
            },
            "required": ["key"],
        },
    },
    {
        "name": "list_keys",
        "description": "List keys in the current session matching a glob pattern (default '*').",
        "input_schema": {
            "type": "object",
            "properties": {"pattern": {"type": "string"}},
        },
    },
    {
        "name": "flush_namespace",
        "description": "Delete every key belonging to the current session.",
        "input_schema": {"type": "object", "properties": {}},
    },
]
