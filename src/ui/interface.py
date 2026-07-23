"""
Gradio UI: chat + live redis-cli log panel + session keys/TTL view.

Multi-tenancy is handled by giving each browser session a UUID and passing it
through every tool call as the namespace prefix. Sessions never see each
other's audit events or keys.

Gradio's `mcp_server=True` on launch() additionally exposes the tools over
Streamable HTTP so external MCP clients (e.g. Claude Desktop) can connect
(FR7.B4).
"""
from __future__ import annotations

import asyncio
import json
import os
import time
import uuid
from collections import defaultdict, deque
from typing import Any, Deque, Dict, List, Optional, Tuple

import gradio as gr

from mcp_tools import AuditEvent, MiniRedisClient, ToolRegistry
from orchestrator import Orchestrator, ToolExecutor, UsageStats, build_backend

# --- session-scoped audit ring buffers --- #
_AUDIT_RING: Dict[str, Deque[AuditEvent]] = defaultdict(lambda: deque(maxlen=200))
# Track last activity per session for stale cleanup.
_SESSION_LAST_ACTIVE: Dict[str, float] = {}
_STALE_SESSION_SECONDS = 3600  # 1 hour


def _audit_sink(ev: AuditEvent) -> None:
    _AUDIT_RING[ev.session_id].append(ev)
    _SESSION_LAST_ACTIVE[ev.session_id] = time.time()


def _cleanup_stale_sessions() -> None:
    """Remove audit ring buffers for sessions inactive > 1 hour."""
    now = time.time()
    stale = [sid for sid, ts in _SESSION_LAST_ACTIVE.items()
             if now - ts > _STALE_SESSION_SECONDS]
    for sid in stale:
        _AUDIT_RING.pop(sid, None)
        _SESSION_LAST_ACTIVE.pop(sid, None)


# --- global engine client, one per app process --- #
_CLIENT: Optional[MiniRedisClient] = None
_REGISTRY: Optional[ToolRegistry] = None


async def _ensure_client(host: str, port: int) -> ToolRegistry:
    global _CLIENT, _REGISTRY
    if _REGISTRY is None:
        _CLIENT = MiniRedisClient(host=host, port=port)
        await _CLIENT.connect()
        _REGISTRY = ToolRegistry(_CLIENT, audit_sink=_audit_sink)
    return _REGISTRY


# ---------- Gradio callbacks ---------- #

def _format_cli_log(session_id: str) -> str:
    lines = []
    for ev in _AUDIT_RING.get(session_id, []):
        ts = time.strftime("%H:%M:%S", time.localtime(ev.ts))
        marker = "✓" if ev.ok else "✗"
        tail = ev.result if ev.ok else f"ERR {ev.error}"
        # Compact one-liner.
        tail_short = json.dumps(tail, ensure_ascii=False)
        if len(tail_short) > 100:
            tail_short = tail_short[:97] + "..."
        lines.append(f"[{ts}] {marker} {ev.rendered_cli}  →  {tail_short}")
    return "\n".join(lines) if lines else "(no commands yet, say something like 'cache foo=bar for 60s')"


async def _refresh_state(session_id: str) -> str:
    """Read current session keys + TTLs for the sidebar view."""
    if _REGISTRY is None:
        return "(engine not connected)"
    try:
        listing = await _REGISTRY.list_keys(session_id)
        keys = listing["keys"][:50]
        if not keys:
            return "(empty)"

        # Parallelize TTL + GET calls to avoid N+1 sequential roundtrips.
        async def _fetch_key(k: str) -> Tuple[str, str, Optional[str]]:
            ttl_res, val_res = await asyncio.gather(
                _REGISTRY.cache_ttl(session_id, k),
                _REGISTRY.cache_get(session_id, k),
            )
            ttl_s = ttl_res["ttl_seconds"]
            ttl_str = "∞" if ttl_s == -1 else (f"{ttl_s}s" if ttl_s >= 0 else "?")
            v = val_res["value"]
            if v is not None and len(v) > 40:
                v = v[:37] + "..."
            return k, ttl_str, v

        results = await asyncio.gather(*[_fetch_key(k) for k in keys])
        rows = [f"  {k:<24}  ttl={ttl:<6}  value={v!r}" for k, ttl, v in results]
        header = f"  {'key':<24}  {'ttl':<10}  value\n" + "-" * 60
        return header + "\n" + "\n".join(rows)
    except Exception as e:
        return f"(state read failed: {e})"


def _new_session_id() -> str:
    return uuid.uuid4().hex[:12]


def build_ui(
    engine_host: str = "127.0.0.1",
    engine_port: int = 6380,
    backend_pref: str = "auto",
) -> gr.Blocks:

    # Gradio 6.x: theme, css, js moved from gr.Blocks() to launch().
    with gr.Blocks(title="Conversational Redis") as demo:
        gr.Markdown(
            "# Conversational Redis\n"
            "A hand-rolled Redis-compatible engine (`miniredis`), an MCP tool layer, "
            "and an LLM that drives it in plain English. "
            "The right pane is the actual `redis-cli` sequence your words produced."
        )

        # Per-user state.
        sid_state = gr.State(value=None)
        orch_state = gr.State(value=None)
        usage_state = gr.State(value=None)

        with gr.Row():
            with gr.Column(scale=3):
                chatbot = gr.Chatbot(
                    label="Chat",
                    height=460,
                    type="messages",
                    show_copy_button=True,
                )
                with gr.Row():
                    user_in = gr.Textbox(
                        placeholder="e.g. cache my top 3 customers for 5 minutes, or 'raw: set x 1'",
                        show_label=False,
                        scale=8,
                    )
                    send_btn = gr.Button("Send", variant="primary", scale=1)
                    reset_btn = gr.Button("Reset session", scale=1)
                usage_md = gr.Markdown("_tokens in / out / tool calls: , _")

            with gr.Column(scale=2):
                cli_log = gr.Code(
                    label="Live redis-cli log (rendered from typed tool calls)",
                    value="(no commands yet)",
                    language="shell",
                    interactive=False,
                    lines=20,
                )
                state_view = gr.Code(
                    label="Current session keys / TTLs",
                    value="(empty)",
                    language="python",
                    interactive=False,
                    lines=10,
                )
                refresh_btn = gr.Button("Refresh state")

        # --- FR7.B4: Register MCP tools for Gradio SSE/MCP endpoint --- #
        # gr.api() registers functions as API endpoints that Gradio's
        # mcp_server=True exports to external MCP clients. These are
        # hidden from the browser UI but visible to Claude Desktop, etc.

        async def mcp_cache_set(key: str, value: str, ttl_seconds: int = 0,
                                session_id: str = "mcp-default") -> str:
            """Store a string value under a key. Optional ttl_seconds sets expiry.

            Args:
                key: Cache key (letters/digits/:_-./)
                value: String value to store
                ttl_seconds: Optional expiry in seconds (0 = no expiry)
                session_id: Session identifier for namespace isolation
            """
            reg = await _ensure_client(engine_host, engine_port)
            ttl = ttl_seconds if ttl_seconds > 0 else None
            result = await reg.cache_set(session_id, key, value, ttl)
            return json.dumps(result)

        async def mcp_cache_get(key: str, session_id: str = "mcp-default") -> str:
            """Fetch the value stored under a key. Returns null if missing.

            Args:
                key: Cache key to look up
                session_id: Session identifier for namespace isolation
            """
            reg = await _ensure_client(engine_host, engine_port)
            result = await reg.cache_get(session_id, key)
            return json.dumps(result)

        async def mcp_cache_delete(key: str, session_id: str = "mcp-default") -> str:
            """Delete a single key.

            Args:
                key: Cache key to delete
                session_id: Session identifier for namespace isolation
            """
            reg = await _ensure_client(engine_host, engine_port)
            result = await reg.cache_delete(session_id, key)
            return json.dumps(result)

        async def mcp_cache_exists(key: str, session_id: str = "mcp-default") -> str:
            """Check whether a key exists.

            Args:
                key: Cache key to check
                session_id: Session identifier for namespace isolation
            """
            reg = await _ensure_client(engine_host, engine_port)
            result = await reg.cache_exists(session_id, key)
            return json.dumps(result)

        async def mcp_cache_expire(key: str, ttl_seconds: int,
                                    session_id: str = "mcp-default") -> str:
            """Set/refresh expiry on an existing key.

            Args:
                key: Cache key to set expiry on
                ttl_seconds: Expiry time in seconds
                session_id: Session identifier for namespace isolation
            """
            reg = await _ensure_client(engine_host, engine_port)
            result = await reg.cache_expire(session_id, key, ttl_seconds)
            return json.dumps(result)

        async def mcp_cache_ttl(key: str, session_id: str = "mcp-default") -> str:
            """Get remaining seconds. -2 = missing, -1 = no TTL, else seconds.

            Args:
                key: Cache key to check TTL for
                session_id: Session identifier for namespace isolation
            """
            reg = await _ensure_client(engine_host, engine_port)
            result = await reg.cache_ttl(session_id, key)
            return json.dumps(result)

        async def mcp_cache_incr(key: str, by: int = 1,
                                  session_id: str = "mcp-default") -> str:
            """Atomically increment an integer counter (creates at 0 if missing).

            Args:
                key: Cache key for the counter
                by: Delta to add (default 1, may be negative)
                session_id: Session identifier for namespace isolation
            """
            reg = await _ensure_client(engine_host, engine_port)
            result = await reg.cache_incr(session_id, key, by)
            return json.dumps(result)

        async def mcp_list_keys(pattern: str = "*",
                                 session_id: str = "mcp-default") -> str:
            """List keys in the current session matching a glob pattern (default '*').

            Args:
                pattern: Glob pattern to match keys against
                session_id: Session identifier for namespace isolation
            """
            reg = await _ensure_client(engine_host, engine_port)
            result = await reg.list_keys(session_id, pattern)
            return json.dumps(result)

        async def mcp_flush_namespace(session_id: str = "mcp-default") -> str:
            """Delete every key belonging to the current session.

            Args:
                session_id: Session identifier for namespace isolation
            """
            reg = await _ensure_client(engine_host, engine_port)
            result = await reg.flush_namespace(session_id)
            return json.dumps(result)

        # Register as hidden API endpoints — visible to MCP, not the UI.
        gr.api(mcp_cache_set, api_name="cache_set")
        gr.api(mcp_cache_get, api_name="cache_get")
        gr.api(mcp_cache_delete, api_name="cache_delete")
        gr.api(mcp_cache_exists, api_name="cache_exists")
        gr.api(mcp_cache_expire, api_name="cache_expire")
        gr.api(mcp_cache_ttl, api_name="cache_ttl")
        gr.api(mcp_cache_incr, api_name="cache_incr")
        gr.api(mcp_list_keys, api_name="list_keys")
        gr.api(mcp_flush_namespace, api_name="flush_namespace")

        # --- Handlers --- #

        async def on_load():
            sid = _new_session_id()
            reg = await _ensure_client(engine_host, engine_port)
            backend = build_backend(backend_pref)
            executor = ToolExecutor(reg, session_id=sid)
            orch = Orchestrator(backend, executor)
            # Periodically clean up stale sessions.
            _cleanup_stale_sessions()
            return sid, orch, UsageStats(), f"_session id: `{sid}`  ·  backend: `{backend.name}`_"

        async def on_send(user_msg, history, sid, orch: Orchestrator, usage: UsageStats):
            history = history or []
            if not user_msg or not user_msg.strip():
                yield history, "", _format_cli_log(sid), await _refresh_state(sid), _usage_md(usage, orch)
                return

            history.append({"role": "user", "content": user_msg})
            # Show "thinking" state immediately (NFR7.7).
            history.append({"role": "assistant", "content": "…thinking"})
            yield history, "", _format_cli_log(sid), await _refresh_state(sid), _usage_md(usage, orch)

            try:
                reply, turn_usage = await orch.chat(user_msg)
                usage.add(turn_usage)
            except Exception as e:
                reply = f"(backend error) {e}"

            history[-1] = {"role": "assistant", "content": reply or "(no reply)"}
            yield history, "", _format_cli_log(sid), await _refresh_state(sid), _usage_md(usage, orch)

        async def on_reset(sid, orch, usage):
            # Flush this session's keys and reset conversation state.
            if _REGISTRY is not None and sid is not None:
                try:
                    await _REGISTRY.flush_namespace(sid)
                except Exception:
                    pass
            if orch is not None:
                orch.reset()
            _AUDIT_RING.pop(sid, None)
            _SESSION_LAST_ACTIVE.pop(sid, None)
            new_usage = UsageStats()
            return [], _format_cli_log(sid), await _refresh_state(sid), _usage_md(new_usage, orch), new_usage

        async def on_refresh(sid):
            return _format_cli_log(sid), await _refresh_state(sid)

        # --- Wiring --- #

        demo.load(on_load, outputs=[sid_state, orch_state, usage_state, usage_md])

        send_btn.click(
            on_send,
            inputs=[user_in, chatbot, sid_state, orch_state, usage_state],
            outputs=[chatbot, user_in, cli_log, state_view, usage_md],
        )
        user_in.submit(
            on_send,
            inputs=[user_in, chatbot, sid_state, orch_state, usage_state],
            outputs=[chatbot, user_in, cli_log, state_view, usage_md],
        )
        reset_btn.click(
            on_reset,
            inputs=[sid_state, orch_state, usage_state],
            outputs=[chatbot, cli_log, state_view, usage_md, usage_state],
        )
        refresh_btn.click(
            on_refresh,
            inputs=[sid_state],
            outputs=[cli_log, state_view],
        )

    return demo


def _usage_md(usage: UsageStats, orch: Optional[Orchestrator]) -> str:
    backend_name = orch._backend.name if orch is not None else "?"
    return (f"_backend: `{backend_name}`  ·  "
            f"tokens in: **{usage.input_tokens}**  ·  "
            f"out: **{usage.output_tokens}**  ·  "
            f"tool calls: **{usage.tool_calls}**_")
