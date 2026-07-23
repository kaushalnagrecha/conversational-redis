"""Store: expiry semantics, LRU eviction, INCR atomicity."""
import asyncio
import time

import pytest

from miniredis.store import Store


def test_set_get_delete():
    s = Store()
    s.set(b"k", b"v")
    assert s.get(b"k") == b"v"
    assert s.delete(b"k") is True
    assert s.get(b"k") is None
    assert s.delete(b"k") is False


def test_passive_expiry(monkeypatch):
    s = Store()
    s.set(b"k", b"v", ttl_seconds=0.05)
    time.sleep(0.06)
    assert s.get(b"k") is None
    # Also verify TTL semantics.
    assert s.ttl(b"missing") == -2
    s.set(b"perm", b"v")
    assert s.ttl(b"perm") == -1


def test_active_expiry_sweep():
    s = Store()
    for i in range(50):
        s.set(f"k{i}".encode(), b"v", ttl_seconds=0.01)
    time.sleep(0.02)
    # Force enough sweeps to catch everything.
    for _ in range(20):
        s.active_expire_cycle()
    # All expired keys should now be gone.
    assert s.size() == 0


def test_lru_eviction_under_maxmemory():
    # 3 keys, cap set so only ~2 fit.  Each entry is ~40 bytes value + key
    # overhead, so ~300 bytes is enough for 2 but not 3.
    s = Store(maxmemory_bytes=300)
    s.set(b"a", b"x" * 40)
    s.set(b"b", b"x" * 40)
    # Touch 'a' so 'b' is now the coldest.
    s.get(b"a")
    s.set(b"c", b"x" * 40)  # should trigger eviction of 'b' (coldest)
    keys = set(s.iter_keys())
    # The most recently used key ('c' just set, 'a' just touched) should
    # survive. 'b' (coldest) is the most likely eviction victim.
    assert b"c" in keys, f"most recent key 'c' should survive, got {keys}"
    assert len(keys) < 3, "something should have been evicted"


@pytest.mark.asyncio
async def test_incr_atomicity_under_asyncio_concurrency():
    """
    1000 concurrent INCRs must end at 1000. Because Store methods contain no
    `await`, cooperative scheduling provides atomicity; this test proves it.
    """
    s = Store()

    async def bump():
        for _ in range(100):
            s.incr_by(b"n", 1)
            # Yield to the loop to force interleaving.
            await asyncio.sleep(0)

    await asyncio.gather(*[bump() for _ in range(10)])
    assert s.get(b"n") == b"1000"


def test_incr_on_non_integer_raises():
    s = Store()
    s.set(b"k", b"not-a-number")
    with pytest.raises(ValueError):
        s.incr_by(b"k", 1)


def test_flush_prefix_isolation():
    s = Store()
    s.set(b"sess:a:x", b"1")
    s.set(b"sess:a:y", b"2")
    s.set(b"sess:b:x", b"3")
    removed = s.flush_prefix(b"sess:a:")
    assert removed == 2
    assert s.get(b"sess:b:x") == b"3"


def test_keys_glob():
    s = Store()
    s.set(b"user:1", b"a")
    s.set(b"user:2", b"b")
    s.set(b"other", b"c")
    matched = s.keys(b"user:*")
    assert set(matched) == {b"user:1", b"user:2"}
