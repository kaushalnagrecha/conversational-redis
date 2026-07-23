# DESIGN

The design decisions behind `conversational-redis`. Seven topics: the MCP layer (why typed tools, not raw CLI), concurrency, expiry, the HF Spaces TCP constraint, session isolation, resource limits, and LLM cost tracking.

## 1. Typed MCP tools, not raw redis-cli strings

The LLM does **not** emit strings that go through a shell. It calls structured, typed MCP tools; the human-readable `SET foo bar EX 60` line in the UI is *rendered* from the tool's typed arguments and never parsed back into anything executable. Two reasons:

- **Safety.** LLMs happily emit `SET foo bar; FLUSHALL`, or worse, embedded in a value that would confuse a naive parser. Typed args plus per-tool validation (`_validate_key`, `_validate_value`, `_validate_ttl`) close the door on injection.
- **Correctness.** Reconstructing intent from a shell-style string is fragile: escaping, quoting, argument-order edge cases. A typed schema is a precise contract for the LLM and for any external MCP client, and a precise validator for the server.

The rendered CLI in the log is a display artifact. It's created from typed args via `shlex.quote` for humans to read. No code path takes a rendered CLI line as input.

**Same tools, two transports.** The MCP registry (`ToolRegistry` in `src/mcp_tools/tools.py`) is imported directly by the reference chat client (in-process), and simultaneously exported via Gradio's `launch(mcp_server=True)` through Streamable HTTP at `/gradio_api/mcp/`. External MCP clients such as Claude Desktop connect to this endpoint and drive the same nine tools with identical validation, identical audit events, and identical session namespacing. There is no "internal" vs "external" split, one registry, one contract.

**Session namespacing is a server-side concern, not a tool argument.** The `session_id` is injected by the transport layer (Gradio session UUID for the chat client, MCP session identity for external clients). Tool callers, human or LLM, cannot see or forge another session's namespace.

## 2. Concurrency model

**One asyncio event loop, one `Store` instance, shared across every accepted connection.** Each connection runs a coroutine that reads bytes from its `StreamReader`, feeds a per-connection `RespParser`, dispatches complete commands to the store, and writes replies. A separate background task runs the active expirer on a fixed interval.

Why not threads:

- The GIL serializes any pure-Python critical section (parse → dispatch → mutate dict → serialize). Threads buy nothing.
- Threads *would* force real locking around the `Store`, a `threading.Lock` around every read and write, for zero throughput win at the target scale.
- Asyncio's cooperative scheduling provides atomicity for free between `await` points. `Store.incr_by`, `Store.set`, `Store.get` contain no `await`, so from the loop's perspective they are single, uninterruptible operations. Concurrent INCRs cannot lose an update.

Why not multi-process (per-CPU workers): this is a single-process, single-node demo. Distributed mode (roadmap) puts each shard in a full process, that's where multi-core becomes interesting.

**Accepted failure mode:** a single slow synchronous handler blocks every other coroutine on the loop. All current handlers are dict operations, so this is fine. Any future CPU-heavy operation (compression, hashing over big values) must go through `asyncio.to_thread`.

## 3. Expiry model

Two tracks, matching real Redis's semantics:

- **Passive.** Every `get`, `exists`, `ttl`, `keys`, and `scan` checks the target key's `expires_at` and evicts on access. O(1) per operation, cheapest way to keep the read path honest.
- **Active.** A background task (`Store.active_expire_cycle`) samples up to 20 random keys from the `_volatile` set (keys with a TTL) every 100 ms and evicts expired ones. Redis's default sample size is also 20. If the first sweep in a tick evicts anything, a few more sweeps run before yielding. This catches sudden expiry storms without pathologically long ticks.

The `_volatile` set is what makes active expiry cheap: only keys with a plausible expiry get sampled, not the whole keyspace. It stays in sync with `Entry.expires_at` on every set/expire/delete.

**Approximate-LRU eviction** layers on top via `Store._maybe_evict`: when `used_bytes > maxmemory`, five keys are sampled and the one with the oldest `last_access` counter is evicted. This is Redis's `allkeys-lru`-ish policy. Exact LRU would require maintaining a doubly linked list on every access; real Redis skips it too, for the same reason: negligible hit-rate difference, real write cost.

## 4. HF Spaces TCP constraint

HuggingFace Spaces exposes exactly one HTTP port to the public internet. There is no way to open a second TCP port for `redis-cli`. Therefore:

- The engine runs as a **subprocess inside the container**, bound to `127.0.0.1:6380`. Nothing outside the container reaches it directly.
- External access flows through the HTTP port via two paths: the Gradio chat UI, and the MCP endpoint that Gradio exposes when `launch(mcp_server=True)` is set (Streamable HTTP at `/gradio_api/mcp/`).
- `redis-cli` compatibility is proven **locally and in CI** (via `redis-py`) and demonstrated in the README and the demo gif. Real `redis-cli` connects to the engine when running locally with `make run-engine`.

This is not a limitation to work around; it is the correct isolation model for a shared demo host. The engine has no auth (scope kept tight on purpose), giving strangers on the internet a raw RESP socket would be a security mistake independent of the Spaces constraint. The MCP endpoint is the correct public surface: authenticated (via session identity), rate-limited by the LLM host, and validated per-tool.

## 5. Session isolation

Every browser session that opens the UI receives a UUID. Every tool call transparently prefixes keys with `sess:<uuid>:` before hitting the engine and strips the prefix before returning results to the LLM. `list_keys` scopes to the caller's prefix via `KEYS sess:<uuid>:*`; `flush_namespace` uses a (non-standard) `FLUSHPREFIX` command. Two visitors cannot see or evict each other's keys.

A per-namespace soft cap (10 000 keys) plus the global `maxmemory` cap plus approximate-LRU eviction keeps one visitor from OOM-ing the Space for everyone. Values are additionally capped to 64 KiB each.

## 6. Resource limits and maxmemory

The engine enforces a configurable `maxmemory` cap (default 128 MiB, set via `ENGINE_MAXMEMORY` env var). When `used_bytes` exceeds this cap, `_maybe_evict` samples 5 random keys and evicts the one with the oldest `last_access` timestamp (approximate-LRU). This happens synchronously during `SET`, blocking the caller until enough memory is freed.

Per-tool limits enforced in the MCP layer:
- **Key length**: max 256 characters, printable ASCII only (`[A-Za-z0-9:_\-./]+`)
- **Value size**: max 64 KiB per value
- **TTL range**: 1 second to 24 hours (integer only, matching Redis's `EX` semantics)
- **Keys per namespace**: soft cap of 10,000 per session
- **History window**: max 50 messages per conversation (sliding window, prevents context-window exhaustion)

These caps prevent a single visitor from exhausting the Space's limited free-tier RAM (typically 16 GiB shared). The engine process restarts automatically if it crashes (watchdog in `app.py`), and `tini` serves as PID 1 for proper signal forwarding and zombie reaping.

## 7. LLM token usage and cost tracking

Every LLM interaction logs `input_tokens`, `output_tokens`, and `tool_calls` in a per-conversation `UsageStats` counter. This is displayed in real time in the Gradio UI footer. The orchestrator caps tool calls at 8 per turn to prevent runaway usage.

Cost model for the default backends:
- **Anthropic (claude-sonnet-4-6)**: ~$3/$15 per MTok in/out. A typical 3-tool-call turn uses ~1.5k input + 300 output tokens ≈ $0.009.
- **HF Inference (Qwen2.5-7B-Instruct)**: Free serverless tier, rate-limited, no cost. Pro account ($9/month) for higher rate limits.
- **Raw fallback**: Zero LLM cost; direct command parsing.

The default deploy uses HF Inference for zero-cost operation. The `LLM_BACKEND` env var allows switching to Anthropic for higher-quality tool calling when API keys are available.

## 8. Explicitly out of scope

- Persistence (RDB/AOF). In-memory only; documented as ephemeral.
- Replication / sharding. Roadmap item.
- Auth. Localhost-only for the engine; Gradio's optional password protection for the UI. External MCP clients authenticate via their host's session model.
- Full Redis command surface. Only what the MCP tools need.
- Fine-tuned models. Off-the-shelf tool-calling LLMs are enough for the reference client.

None of these are load-bearing for the thesis (from-scratch engine + MCP server + LLM reference client, shipped as a live demo). Adding them shifts launch date without changing the story.
