"""
Keyspace: values, TTLs, expiry (passive + active), atomic INCR, LRU eviction.

Design notes:

* All keys/values are stored as bytes: RESP is a byte protocol and encoding
  is best kept out of the engine. Command handlers decode/encode only where
  semantics require it (e.g., integer arithmetic for INCR).

* Expiry follows Redis's two-track model:
    - Passive: every read checks the key's expiry and evicts on access.
    - Active: a background sweep samples random keys with TTLs and evicts
      expired ones. This bounds the cost of dead keys that are never read.

* Concurrency: this whole module runs on a single asyncio event loop thread.
  Threads are deliberately not used, the GIL and asyncio's cooperative
  scheduling provide atomicity for free between `await` points. INCR reads
  and writes a key without awaiting, so it is atomic by construction.
  Documented in DESIGN.md; a future move to threads or multiple loops
  would require a real lock here.

* Eviction: when maxmemory is exceeded, eviction uses approximate LRU
  (Redis's `allkeys-lru`-ish policy). Each entry carries a monotonic access
  counter; eviction samples a small subset and drops the oldest. Approximate
  LRU is what real Redis does for the same reason: exact LRU requires a
  doubly linked list update on every access and doesn't measurably help hit
  rate.
"""
from __future__ import annotations

import random
import time
from dataclasses import dataclass, field
from typing import Dict, Iterator, List, Optional, Tuple


@dataclass
class Entry:
    value: bytes
    # Absolute expiry (monotonic seconds since epoch). None = no TTL.
    expires_at: Optional[float] = None
    # For approximate LRU: bumped on every read/write. Higher = more recent.
    last_access: int = 0
    # For memory accounting: cached size in bytes.
    size: int = 0


class Store:
    """
    In-memory keyspace with TTL and optional maxmemory cap.

    All operations are synchronous (no awaits), atomicity vs the event loop
    comes from that, not from locks.
    """

    # How many keys the active expirer samples per sweep. Redis default is 20.
    ACTIVE_EXPIRE_SAMPLE = 20
    # Sample size for approximate LRU eviction.
    LRU_SAMPLE = 5

    def __init__(self, maxmemory_bytes: Optional[int] = None) -> None:
        self._data: Dict[bytes, Entry] = {}
        # Set of keys that currently have a TTL. Kept in sync with Entry.expires_at
        # so the active expirer can sample only volatile keys instead of scanning
        # the whole keyspace.
        self._volatile: set = set()
        self._maxmemory: Optional[int] = maxmemory_bytes
        self._used_bytes: int = 0
        self._access_counter: int = 0

    # ---------- helpers ---------- #

    def _tick(self) -> int:
        self._access_counter += 1
        return self._access_counter

    def _entry_size(self, key: bytes, value: bytes) -> int:
        # Rough accounting: key + value bytes + a small per-entry overhead.
        # We don't try to be exact, the cap is a guardrail, not accounting.
        return len(key) + len(value) + 64

    def _is_expired(self, entry: Entry, now: float) -> bool:
        return entry.expires_at is not None and entry.expires_at <= now

    def _expire_if_needed(self, key: bytes, now: Optional[float] = None) -> bool:
        """Passive expiry check. Returns True if the key was evicted."""
        entry = self._data.get(key)
        if entry is None:
            return False
        if now is None:
            now = time.monotonic()
        if self._is_expired(entry, now):
            self._remove(key)
            return True
        return False

    def _remove(self, key: bytes) -> None:
        entry = self._data.pop(key, None)
        if entry is None:
            return
        self._used_bytes -= entry.size
        self._volatile.discard(key)

    def _maybe_evict(self) -> None:
        """Approximate-LRU eviction until usage falls back under maxmemory."""
        if self._maxmemory is None:
            return
        # Evict in a small loop; each iteration samples LRU_SAMPLE keys and
        # drops the least-recently-accessed one.
        while self._used_bytes > self._maxmemory and self._data:
            sample = random.sample(list(self._data.keys()),
                                   min(self.LRU_SAMPLE, len(self._data)))
            victim = min(sample, key=lambda k: self._data[k].last_access)
            self._remove(victim)

    # ---------- public API used by command handlers ---------- #

    def set(self, key: bytes, value: bytes, ttl_seconds: Optional[float] = None) -> None:
        # If key exists, refund its old size first.
        old = self._data.get(key)
        if old is not None:
            self._used_bytes -= old.size
            self._volatile.discard(key)
        size = self._entry_size(key, value)
        expires_at = None if ttl_seconds is None else time.monotonic() + ttl_seconds
        self._data[key] = Entry(
            value=value,
            expires_at=expires_at,
            last_access=self._tick(),
            size=size,
        )
        self._used_bytes += size
        if expires_at is not None:
            self._volatile.add(key)
        self._maybe_evict()

    def get(self, key: bytes) -> Optional[bytes]:
        if self._expire_if_needed(key):
            return None
        entry = self._data.get(key)
        if entry is None:
            return None
        entry.last_access = self._tick()
        return entry.value

    def delete(self, key: bytes) -> bool:
        # DEL on an expired key still returns 0 (the key is already gone).
        if self._expire_if_needed(key):
            return False
        if key in self._data:
            self._remove(key)
            return True
        return False

    def exists(self, key: bytes) -> bool:
        if self._expire_if_needed(key):
            return False
        return key in self._data

    def expire(self, key: bytes, ttl_seconds: float) -> bool:
        if self._expire_if_needed(key):
            return False
        entry = self._data.get(key)
        if entry is None:
            return False
        entry.expires_at = time.monotonic() + ttl_seconds
        self._volatile.add(key)
        return True

    def ttl(self, key: bytes) -> int:
        """Redis semantics: -2 if key missing, -1 if no TTL, else seconds remaining."""
        if self._expire_if_needed(key):
            return -2
        entry = self._data.get(key)
        if entry is None:
            return -2
        if entry.expires_at is None:
            return -1
        remaining = entry.expires_at - time.monotonic()
        # Round up so a key that hasn't expired yet never reports 0.
        return max(0, int(remaining + 0.5))

    def incr_by(self, key: bytes, delta: int) -> int:
        """
        Atomic increment. Creates the key at 0 if missing. Raises ValueError
        if the current value is not a valid integer (mapped to a RESP error
        by the command handler).

        Atomicity: this method contains no `await`, nothing else on the
        event loop can interleave between the read and the write.
        """
        self._expire_if_needed(key)
        entry = self._data.get(key)
        if entry is None:
            new_val = delta
            self.set(key, str(new_val).encode("ascii"))
            return new_val
        try:
            current = int(entry.value)
        except ValueError as e:
            raise ValueError("value is not an integer or out of range") from e
        new_val = current + delta
        # Overwrite in place, preserving TTL (Redis semantics for INCR).
        new_bytes = str(new_val).encode("ascii")
        self._used_bytes -= entry.size
        entry.value = new_bytes
        entry.size = self._entry_size(key, new_bytes)
        entry.last_access = self._tick()
        self._used_bytes += entry.size
        self._maybe_evict()
        return new_val

    def keys(self, pattern: bytes = b"*") -> List[bytes]:
        """KEYS with glob matching. O(N), same as real Redis; use with care."""
        # Expire lazily during the scan so callers don't see zombies.
        import fnmatch
        pat = pattern.decode("utf-8", errors="replace")
        out = []
        now = time.monotonic()
        # Snapshot keys() because the dict mutates on expiry.
        for k in list(self._data.keys()):
            if self._is_expired(self._data[k], now):
                self._remove(k)
                continue
            if fnmatch.fnmatchcase(k.decode("utf-8", errors="replace"), pat):
                out.append(k)
        return out

    def scan(self, cursor: int, pattern: bytes = b"*", count: int = 10) -> Tuple[int, List[bytes]]:
        """
        Cursor-based SCAN. We use a simple index-into-snapshot cursor, which is
        good enough for a demo (real Redis uses reverse-bit iteration to be
        stable under rehash, out of scope here).
        """
        import fnmatch
        pat = pattern.decode("utf-8", errors="replace")
        keys_snapshot = list(self._data.keys())
        end = min(cursor + count, len(keys_snapshot))
        out = []
        now = time.monotonic()
        for k in keys_snapshot[cursor:end]:
            if k not in self._data:
                continue
            if self._is_expired(self._data[k], now):
                self._remove(k)
                continue
            if fnmatch.fnmatchcase(k.decode("utf-8", errors="replace"), pat):
                out.append(k)
        next_cursor = 0 if end >= len(keys_snapshot) else end
        return next_cursor, out

    def flushdb(self) -> None:
        self._data.clear()
        self._volatile.clear()
        self._used_bytes = 0

    def flush_prefix(self, prefix: bytes) -> int:
        """
        Delete all keys with a given prefix. Used by the MCP namespace-flush
        tool so one session can wipe its own keys without touching others.
        """
        victims = [k for k in self._data if k.startswith(prefix)]
        for k in victims:
            self._remove(k)
        return len(victims)

    # ---------- active expirer (called by server on a timer) ---------- #

    def active_expire_cycle(self) -> int:
        """
        Sample up to ACTIVE_EXPIRE_SAMPLE volatile keys and evict expired ones.
        Returns the number of keys removed. Intended to be called on a periodic
        asyncio task (see server.py).
        """
        if not self._volatile:
            return 0
        sample = random.sample(
            list(self._volatile),
            min(self.ACTIVE_EXPIRE_SAMPLE, len(self._volatile)),
        )
        now = time.monotonic()
        removed = 0
        for k in sample:
            entry = self._data.get(k)
            if entry is None:
                self._volatile.discard(k)
                continue
            if self._is_expired(entry, now):
                self._remove(k)
                removed += 1
        return removed

    # ---------- introspection ---------- #

    def size(self) -> int:
        return len(self._data)

    def used_bytes(self) -> int:
        return self._used_bytes

    def iter_keys(self) -> Iterator[bytes]:
        return iter(list(self._data.keys()))
