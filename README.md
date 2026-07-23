---
title: Conversational Redis
emoji: ⚡
colorFrom: blue
colorTo: purple
sdk: static
app_file: index.html
pinned: false
---

# conversational-redis

A from-scratch Redis-compatible in-memory engine, a typed MCP tool layer, and a conversational LLM — in one repo, deployed live.

---

## Engine benchmark

`miniredis`, the RESP server in `src/miniredis/`, single connection, non-pipelined, CPython 3.12 asyncio on a Linux container:

| Metric | Value |
|---|---|
| Throughput (SET+GET, sequential) | **~16.3k ops/s** |
| Latency p50 | **42 µs** |
| Latency p95 | **82 µs** |
| Latency p99 | **144 µs** |
| INCR atomicity under 10× concurrency | ✓ tested (1000 → 1000) |
| Passive + active expiry | ✓ tested |
| RESP wire-compatible with `redis-cli` | ✓ CI-verified via `redis-py` |
| Approximate-LRU eviction under maxmemory | ✓ tested |

Reproduce: `make bench` writes `benchmarks/results/bench.json`. If `redis-benchmark` is on PATH it's invoked too; that number is the industry-standard citation.

Numbers vary with hardware; the shape is the story. Pipelined loaders hit roughly 4–5× higher throughput on the same engine.

---

## Demo

**(gif goes here: 15–30s recording of the chat driving the live redis-cli log)**

**Live demo:** _(HF Space URL goes here after deploy)_

Sample transcript:

> **user:** cache my top 3 customers "acme, globex, initech" for 5 minutes
> **assistant:** stored. expires in ~300s.
> _log →_ `✓ SET top_customers 'acme, globex, initech' EX 300`
>
> **user:** bump the visit counter
> **assistant:** visits is now 1.
> _log →_ `✓ INCR visits  →  {"value": 1}`
>
> **user:** what's about to expire?
> **assistant:** `top_customers` has ~278s left; `visits` has no TTL.
> _log →_ `✓ KEYS '*'` → `TTL top_customers` → `TTL visits`

---

## Architecture

```
┌───────────────── HuggingFace Space (single container) ─────────────────┐
│                                                                         │
│  External MCP clients ──MCP──┐                                          │
│  (Claude Desktop, etc.)      │                                          │
│                              ▼                                          │
│  Gradio chat UI  ─►  LLM orchestrator  ─►  MCP tools  ──RESP──►  miniredis
│  (chat +           (Anthropic or HF     (typed:            (localhost:6380)
│   redis-cli log)    Inference,           set/get/del/…)
│                     tool-calling loop)
└─────────────────────────────────────────────────────────────────────────┘
```

Five layers:

- **A · Engine** (`src/miniredis/`): RESP parser, TCP server, keyspace with passive + active expiry, approximate-LRU eviction. Reachable by real `redis-cli`.
- **B · MCP server** (`src/mcp_tools/`): typed tools with argument validation, executed against the engine over RESP. Exposed in-process and over MCP (Streamable HTTP).
- **C · Orchestrator** (`src/orchestrator/`): reference tool-calling client with two backends (Anthropic Messages API, HF Inference chat.completions) plus a raw-command fallback so the demo never hard-fails when the LLM is down.
- **D · UI** (`src/ui/`): Gradio chat, live redis-cli log rendered from audit events, per-session key namespacing, keys/TTL view.
- **E · Deployment** (`app.py`, `Dockerfile`): boots the engine as a localhost subprocess (with auto-restart watchdog), launches Gradio (with MCP server) on the Space's HTTP port.

See [`DESIGN.md`](./DESIGN.md) for the concurrency model, expiry model, and the design decisions.

---

## The MCP layer

`src/mcp_tools/` implements the MCP server. Nine typed tools, one per logical cache operation:

| Tool | Purpose |
|---|---|
| `cache_set(key, value, ttl_seconds?)` | Store a value, optional expiry |
| `cache_get(key)` | Fetch a value |
| `cache_delete(key)` | Delete a single key |
| `cache_exists(key)` | Existence check |
| `cache_expire(key, ttl_seconds)` | Set/refresh TTL |
| `cache_ttl(key)` | Remaining seconds (`-2` missing, `-1` no TTL) |
| `cache_incr(key, by?)` | Atomic counter |
| `list_keys(pattern?)` | Glob listing within session namespace |
| `flush_namespace()` | Wipe the caller's namespace |

Each tool:

- Has a typed JSON schema (see `TOOL_SCHEMAS` in `src/mcp_tools/tools.py`), consumable directly by Anthropic Messages API tool use and OpenAI-compatible function calling.
- Validates arguments (key charset, value size caps, TTL bounds) before touching the engine.
- Executes by issuing a RESP command to the engine over localhost. No in-process shortcut.
- Emits a structured audit event `{tool, args, rendered_cli, result, session_id, ts}` consumed by the UI log.
- Automatically namespaces keys per session, so concurrent MCP clients cannot see each other's data.

**Exposed two ways:**

- **In-process** to the reference chat client (the `Orchestrator` in `src/orchestrator/`).
- **Over MCP** to external clients via Gradio's `launch(mcp_server=True)`. Endpoint: `<space-url>/gradio_api/mcp/`. Point Claude Desktop or any MCP-compatible host at it and drive the same tools.

**Design decision** (documented in `DESIGN.md`): the LLM never emits raw redis-cli strings. Structured tool calls only. The rendered CLI in the log is derived from typed args via `shlex.quote` and is display-only, never parsed back into anything executable. This is what makes handing an MCP endpoint to a public chat interface safe.

---

## Run it locally

```bash
git clone <this repo>
cd conversational-redis
pip install -r requirements.txt

# Terminal 1: engine only (drive it with redis-cli)
make run-engine
# In another shell:
redis-cli -p 6380 PING           # → PONG
redis-cli -p 6380 SET k v        # → OK
redis-cli -p 6380 GET k          # → "v"

# Terminal 2: full app (engine + Gradio + MCP server) at http://localhost:7860
export ANTHROPIC_API_KEY=...     # or HF_TOKEN=... (or neither, for raw mode)
make run
```

## Connect an external MCP client

The Gradio app boots with `mcp_server=True`, exposing the same nine tools over MCP at `/gradio_api/mcp/`. Point any MCP-compatible host at it; no reference chat client required.

## Test & bench

```bash
make test    # pytest, includes wire-compat via redis-py
make bench   # writes benchmarks/results/bench.json
```

## Deploy to HuggingFace Spaces

1. Create a new Docker Space.
2. Push this repo to it.
3. In Space settings, add secrets: `ANTHROPIC_API_KEY` and/or `HF_TOKEN` (both optional; the app falls back to raw command mode without them).
4. Optionally set `LLM_BACKEND` (`auto` / `anthropic` / `hf` / `raw`).

The `Dockerfile` boots the engine as a subprocess on start (with `tini` as PID 1 for signal forwarding), waits for its port, then launches Gradio bound to `$GRADIO_SERVER_PORT` (7860). A watchdog thread auto-restarts the engine if it crashes. See `DESIGN.md` for why the engine cannot be exposed on a public TCP port and why that's fine.

## Environment variables

| Variable | Default | Purpose |
|---|---|---|
| `ENGINE_HOST` | `127.0.0.1` | Engine bind address |
| `ENGINE_PORT` | `6380` | Engine TCP port |
| `ENGINE_MAXMEMORY` | `134217728` (128M) | Soft cap; approximate-LRU eviction |
| `LLM_BACKEND` | `auto` | `anthropic` / `hf` / `raw` / `auto` |
| `ANTHROPIC_API_KEY` | (unset) | Enables Anthropic backend |
| `HF_TOKEN` | (unset) | Enables HuggingFace Inference backend |

## Roadmap

Shipped in this repo: ✓ engine · ✓ MCP server (in-process + MCP endpoint) · ✓ reference LLM client · ✓ UI · ✓ deploy config.

Planned:

- Primary/replica replication (`REPLICAOF`, initial sync, command propagation).
- Key-space sharding across ≥ 2 engine processes (CRC16 slots or consistent hashing).
- Comparative benchmark (single vs replicated-read vs sharded).
- Additional MCP tools for the distributed operations (cluster topology, slot inspection).
