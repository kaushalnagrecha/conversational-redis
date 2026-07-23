"""
LLM tool-calling loop.

Two backends, one interface: `Orchestrator.chat(user_msg, history) -> reply`.

    * AnthropicBackend , Anthropic Messages API tool use (best-in-class today)
    * HFBackend        , HuggingFace Inference API, chat.completions-style
                          function calling for models that support it
    * RawFallback      , no LLM. Parses `raw: <cmd>` or a `/set foo bar`-style
                          syntax so the demo never hard-fails (FR7.C5).

We keep both real backends behind lightweight adapters that speak a common
internal format:  {role, content, tool_calls?, tool_call_id?}. The loop then
looks the same regardless of backend, which is what makes the toggle honest
instead of forked code paths.

Backends are constructed lazily; missing SDKs are only fatal if you actually
try to use that backend.
"""
from __future__ import annotations

import asyncio
import json
import logging
import os
import time
from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable, Dict, List, Optional, Tuple

from mcp_tools import TOOL_SCHEMAS, ToolError, ToolRegistry
from mcp_tools.engine_client import ClientError

from .prompts import SYSTEM_PROMPT

log = logging.getLogger("orchestrator")

MAX_TOOL_CALLS_PER_TURN = 8  # guardrail (FR7.C4)
MAX_HISTORY = 50


# ---------- Common message shape ---------- #

@dataclass
class Message:
    role: str  # 'user' | 'assistant' | 'tool'
    content: str = ""
    # Tool use bookkeeping, populated by backends as needed.
    tool_calls: List[Dict[str, Any]] = field(default_factory=list)
    tool_call_id: Optional[str] = None
    tool_name: Optional[str] = None


@dataclass
class UsageStats:
    input_tokens: int = 0
    output_tokens: int = 0
    tool_calls: int = 0

    def add(self, other: "UsageStats") -> None:
        self.input_tokens += other.input_tokens
        self.output_tokens += other.output_tokens
        self.tool_calls += other.tool_calls


# ---------- Tool-call executor ---------- #

class ToolExecutor:
    """Dispatches structured tool calls from the LLM to the ToolRegistry."""

    def __init__(self, registry: ToolRegistry, session_id: str) -> None:
        self._registry = registry
        self._session_id = session_id
        self._methods: Dict[str, Callable[..., Awaitable[Dict[str, Any]]]] = {
            "cache_set": self._registry.cache_set,
            "cache_get": self._registry.cache_get,
            "cache_delete": self._registry.cache_delete,
            "cache_exists": self._registry.cache_exists,
            "cache_expire": self._registry.cache_expire,
            "cache_ttl": self._registry.cache_ttl,
            "cache_incr": self._registry.cache_incr,
            "list_keys": self._registry.list_keys,
            "flush_namespace": self._registry.flush_namespace,
        }

    async def call(self, name: str, args: Dict[str, Any]) -> Dict[str, Any]:
        fn = self._methods.get(name)
        if fn is None:
            return {"error": f"unknown tool '{name}'"}
        try:
            return await fn(self._session_id, **args)
        except (ToolError, ClientError) as e:
            return {"error": str(e)}
        except TypeError as e:
            # Bad args shape from the LLM.
            return {"error": f"bad arguments: {e}"}


# ---------- Backend interface ---------- #

class Backend:
    name: str = "abstract"

    async def step(
        self,
        history: List[Message],
        tools: List[Dict[str, Any]],
    ) -> Tuple[Message, UsageStats]:
        """
        Send `history` + tool schemas, get back an assistant Message. The
        message may contain either a `content` reply, one or more `tool_calls`,
        or both.
        """
        raise NotImplementedError


# ---------- Anthropic backend ---------- #

class AnthropicBackend(Backend):
    name = "anthropic"

    def __init__(self, model: str = "claude-sonnet-4-6", api_key: Optional[str] = None) -> None:
        try:
            import anthropic  # type: ignore
        except ImportError as e:
            raise RuntimeError("pip install anthropic") from e
        self._anthropic = anthropic
        self._client = anthropic.AsyncAnthropic(
            api_key=api_key or os.environ.get("ANTHROPIC_API_KEY"),
        )
        self._model = model

    async def step(self, history, tools):
        # Anthropic wants system as a top-level arg, and messages without it.
        api_msgs = _to_anthropic_messages(history)
        api_tools = [
            {
                "name": t["name"],
                "description": t["description"],
                "input_schema": t["input_schema"],
            }
            for t in tools
        ]
        resp = await self._client.messages.create(
            model=self._model,
            max_tokens=1024,
            system=SYSTEM_PROMPT,
            tools=api_tools,
            messages=api_msgs,
        )
        text_parts: List[str] = []
        tool_calls: List[Dict[str, Any]] = []
        for block in resp.content:
            if block.type == "text":
                text_parts.append(block.text)
            elif block.type == "tool_use":
                tool_calls.append({
                    "id": block.id,
                    "name": block.name,
                    "arguments": block.input or {},
                })
        msg = Message(
            role="assistant",
            content="".join(text_parts),
            tool_calls=tool_calls,
        )
        usage = UsageStats(
            input_tokens=getattr(resp.usage, "input_tokens", 0) or 0,
            output_tokens=getattr(resp.usage, "output_tokens", 0) or 0,
            tool_calls=len(tool_calls),
        )
        return msg, usage


def _to_anthropic_messages(history: List[Message]) -> List[Dict[str, Any]]:
    """Convert the internal message log into Anthropic's block-oriented format."""
    out: List[Dict[str, Any]] = []
    for m in history:
        if m.role == "user":
            out.append({"role": "user", "content": m.content})
        elif m.role == "assistant":
            blocks: List[Dict[str, Any]] = []
            if m.content:
                blocks.append({"type": "text", "text": m.content})
            for tc in m.tool_calls:
                blocks.append({
                    "type": "tool_use",
                    "id": tc["id"],
                    "name": tc["name"],
                    "input": tc["arguments"],
                })
            out.append({"role": "assistant", "content": blocks or [{"type": "text", "text": ""}]})
        elif m.role == "tool":
            # Tool results are packaged as user-role messages containing tool_result blocks.
            if out and out[-1]["role"] == "user" and isinstance(out[-1]["content"], list) and out[-1]["content"] and out[-1]["content"][0].get("type") == "tool_result":
                out[-1]["content"].append({
                    "type": "tool_result",
                    "tool_use_id": m.tool_call_id,
                    "content": m.content,
                })
            else:
                out.append({
                    "role": "user",
                    "content": [{
                        "type": "tool_result",
                        "tool_use_id": m.tool_call_id,
                        "content": m.content,
                    }],
                })
    return out


# ---------- HuggingFace Inference backend ---------- #

class HFBackend(Backend):
    """
    HuggingFace Inference API via the OpenAI-compatible chat.completions
    endpoint (huggingface_hub >= 0.23 exposes AsyncInferenceClient.chat.completions).
    We target models that support OpenAI-style function calling
    (Llama-3.x-Instruct, Mistral-Small-Instruct, Qwen2.5-Instruct, etc.).
    """
    name = "hf"

    def __init__(
        self,
        model: str = "Qwen/Qwen2.5-7B-Instruct",
        token: Optional[str] = None,
    ) -> None:
        try:
            from huggingface_hub import AsyncInferenceClient  # type: ignore
        except ImportError as e:
            raise RuntimeError("pip install huggingface_hub") from e
        self._client = AsyncInferenceClient(
            model=model,
            token=token or os.environ.get("HF_TOKEN"),
        )
        self._model = model

    async def step(self, history, tools):
        api_tools = [
            {
                "type": "function",
                "function": {
                    "name": t["name"],
                    "description": t["description"],
                    "parameters": t["input_schema"],
                },
            }
            for t in tools
        ]
        api_msgs = _to_openai_messages(history)
        resp = await self._client.chat.completions.create(
            model=self._model,
            messages=[{"role": "system", "content": SYSTEM_PROMPT}, *api_msgs],
            tools=api_tools,
            max_tokens=1024,
        )
        choice = resp.choices[0]
        m = choice.message
        content = m.content or ""
        tool_calls: List[Dict[str, Any]] = []
        for tc in (getattr(m, "tool_calls", None) or []):
            raw_args = tc.function.arguments
            try:
                args = json.loads(raw_args) if isinstance(raw_args, str) else (raw_args or {})
            except json.JSONDecodeError:
                args = {}
            tool_calls.append({
                "id": tc.id,
                "name": tc.function.name,
                "arguments": args,
            })
        usage = UsageStats(
            input_tokens=getattr(resp.usage, "prompt_tokens", 0) or 0,
            output_tokens=getattr(resp.usage, "completion_tokens", 0) or 0,
            tool_calls=len(tool_calls),
        )
        return Message(role="assistant", content=content, tool_calls=tool_calls), usage


def _to_openai_messages(history: List[Message]) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    for m in history:
        if m.role == "user":
            out.append({"role": "user", "content": m.content})
        elif m.role == "assistant":
            entry: Dict[str, Any] = {"role": "assistant", "content": m.content or ""}
            if m.tool_calls:
                entry["tool_calls"] = [
                    {
                        "id": tc["id"],
                        "type": "function",
                        "function": {
                            "name": tc["name"],
                            "arguments": json.dumps(tc["arguments"]),
                        },
                    }
                    for tc in m.tool_calls
                ]
            out.append(entry)
        elif m.role == "tool":
            out.append({
                "role": "tool",
                "tool_call_id": m.tool_call_id,
                "content": m.content,
            })
    return out


# ---------- Raw / fallback backend ---------- #

class RawFallback(Backend):
    """
    No-LLM mode. Parses commands directly. Used when both real backends are
    unreachable (FR7.C5).

    Supported syntax:
        set <key> <value> [<ttl>]
        get <key>
        del <key>
        ttl <key>
        incr <key> [<by>]
        keys [<pattern>]
        flush
    """
    name = "raw"

    async def step(self, history, tools):
        # If the most recent message is a tool result, a command has just
        # completed and the loop should terminate with a plain summary.
        if history and history[-1].role == "tool":
            try:
                payload = json.loads(history[-1].content)
            except json.JSONDecodeError:
                payload = {"raw": history[-1].content}
            return Message(role="assistant", content=json.dumps(payload)), UsageStats()

        last = next((m for m in reversed(history) if m.role == "user"), None)
        if last is None:
            return Message(role="assistant", content="(raw mode) type: set/get/del/ttl/incr/keys/flush"), UsageStats()
        text = last.content.strip()
        if text.lower().startswith('raw:'):
            text = text[4:].strip()
        parts = text.split()
        if not parts:
            return Message(role="assistant", content=""), UsageStats()
        cmd = parts[0].lower()
        args = parts[1:]
        tc = _raw_to_tool_call(cmd, args)
        if tc is None:
            return Message(
                role="assistant",
                content="(raw mode) commands: set K V [TTL] | get K | del K | ttl K | incr K [BY] | keys [PAT] | flush",
            ), UsageStats()
        return Message(role="assistant", content="", tool_calls=[tc]), UsageStats(tool_calls=1)


def _raw_to_tool_call(cmd: str, args: List[str]) -> Optional[Dict[str, Any]]:
    tid = f"raw-{int(time.time() * 1000)}"
    if cmd == "set" and len(args) >= 2:
        payload: Dict[str, Any] = {"key": args[0], "value": args[1]}
        if len(args) >= 3:
            try:
                payload["ttl_seconds"] = float(args[2])
            except ValueError:
                return None
        return {"id": tid, "name": "cache_set", "arguments": payload}
    if cmd == "get" and len(args) == 1:
        return {"id": tid, "name": "cache_get", "arguments": {"key": args[0]}}
    if cmd == "del" and len(args) == 1:
        return {"id": tid, "name": "cache_delete", "arguments": {"key": args[0]}}
    if cmd == "ttl" and len(args) == 1:
        return {"id": tid, "name": "cache_ttl", "arguments": {"key": args[0]}}
    if cmd == "incr" and 1 <= len(args) <= 2:
        payload = {"key": args[0]}
        if len(args) == 2:
            try:
                payload["by"] = int(args[1])
            except ValueError:
                return None
        return {"id": tid, "name": "cache_incr", "arguments": payload}
    if cmd == "keys":
        return {"id": tid, "name": "list_keys",
                "arguments": {"pattern": args[0] if args else "*"}}
    if cmd == "flush":
        return {"id": tid, "name": "flush_namespace", "arguments": {}}
    return None


# ---------- Orchestrator ---------- #

class Orchestrator:
    def __init__(self, backend: Backend, executor: ToolExecutor) -> None:
        self._backend = backend
        self._executor = executor
        self._history: List[Message] = []
        self.usage = UsageStats()

    async def chat(self, user_msg: str) -> Tuple[str, UsageStats]:
        """
        Run one turn: append user msg, loop tool calls until the model produces
        a text-only reply (or the cap is hit). Returns (reply_text, turn_usage).
        """
        self._history.append(Message(role="user", content=user_msg))
        
        while len(self._history) > MAX_HISTORY:
            self._history.pop(0)
            while self._history and self._history[0].role == "tool":
                self._history.pop(0)

        turn_usage = UsageStats()
        tool_calls_used = 0

        while True:
            msg, step_usage = await self._backend.step(self._history, TOOL_SCHEMAS)
            turn_usage.add(step_usage)
            self._history.append(msg)

            if not msg.tool_calls:
                # Model produced a final text reply. Done.
                return msg.content, turn_usage

            if tool_calls_used + len(msg.tool_calls) > MAX_TOOL_CALLS_PER_TURN:
                # Cap, tell the model & the user.
                cap_note = f"tool-call cap ({MAX_TOOL_CALLS_PER_TURN}) reached this turn"
                for tc in msg.tool_calls:
                    self._history.append(Message(
                        role="tool",
                        tool_call_id=tc["id"],
                        tool_name=tc["name"],
                        content=json.dumps({"error": cap_note}),
                    ))
                return f"[{cap_note}]", turn_usage

            # Execute each proposed tool call, feed results back.
            for tc in msg.tool_calls:
                result = await self._executor.call(tc["name"], tc["arguments"])
                self._history.append(Message(
                    role="tool",
                    tool_call_id=tc["id"],
                    tool_name=tc["name"],
                    content=json.dumps(result),
                ))
                tool_calls_used += 1
            # Loop: give the model the tool results and let it either call more
            # or produce the final reply.

    def reset(self) -> None:
        self._history.clear()


# ---------- Factory ---------- #

def build_backend(preference: str = "auto") -> Backend:
    """
    preference: 'anthropic' | 'hf' | 'raw' | 'auto'
    'auto' picks Anthropic if ANTHROPIC_API_KEY is set, else HF if HF_TOKEN,
    else raw.
    """
    pref = preference.lower()
    if pref == "raw":
        return RawFallback()
    if pref == "anthropic":
        return AnthropicBackend()
    if pref == "hf":
        return HFBackend()
    if pref == "auto":
        if os.environ.get("ANTHROPIC_API_KEY"):
            try:
                return AnthropicBackend()
            except RuntimeError:
                pass
        if os.environ.get("HF_TOKEN"):
            try:
                return HFBackend()
            except RuntimeError:
                pass
        log.warning("no LLM credentials found; using RawFallback")
        return RawFallback()
    raise ValueError(f"unknown backend preference: {preference}")
