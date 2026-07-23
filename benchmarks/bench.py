"""
Benchmark harness for miniredis.

Usage:
    python benchmarks/bench.py                 # runs the built-in async loader
    make bench                                  # same, into benchmarks/results/

If `redis-benchmark` is on PATH it is invoked too for the industry-standard
number. That's the one to put in the README.
"""
from __future__ import annotations

import asyncio
import json
import os
import platform
import shutil
import statistics
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from miniredis.server import MiniRedisServer
from mcp_tools.engine_client import MiniRedisClient

RESULTS = Path(__file__).parent / "results"
RESULTS.mkdir(exist_ok=True)


async def _load(client: MiniRedisClient, n: int) -> float:
    start = time.perf_counter()
    for i in range(n):
        await client.call("SET", f"k{i}", f"v{i}")
    for i in range(n):
        await client.call("GET", f"k{i}")
    return time.perf_counter() - start


async def _latency_sample(client: MiniRedisClient, n: int = 2000) -> list:
    lats = []
    for i in range(n):
        t0 = time.perf_counter()
        await client.call("GET", f"k{i % 100}")
        lats.append((time.perf_counter() - t0) * 1e6)  # microseconds
    return lats


async def _run_custom(port: int) -> dict:
    client = MiniRedisClient(port=port)
    await client.connect()
    n = 20_000
    dur = await _load(client, n)
    total_ops = n * 2  # SET+GET
    lats = await _latency_sample(client)
    await client.close()
    return {
        "harness": "custom-async",
        "ops": total_ops,
        "seconds": round(dur, 3),
        "ops_per_sec": round(total_ops / dur),
        "latency_us": {
            "p50": round(statistics.median(lats), 1),
            "p95": round(statistics.quantiles(lats, n=20)[18], 1),
            "p99": round(statistics.quantiles(lats, n=100)[98], 1),
        },
    }


def _run_redis_benchmark(port: int) -> dict | None:
    if not shutil.which("redis-benchmark"):
        return None
    out = subprocess.run(
        ["redis-benchmark", "-p", str(port), "-q", "-n", "50000",
         "-t", "ping,set,get,incr", "-c", "50"],
        capture_output=True, text=True, timeout=120,
    )
    lines = [ln.strip() for ln in out.stdout.splitlines() if ln.strip()]
    return {"harness": "redis-benchmark", "raw": lines}


async def _main():
    port = 16400
    server = MiniRedisServer(port=port, maxmemory_bytes=128 * 1024 * 1024)
    await server.start()
    try:
        custom = await _run_custom(port)
        rb = _run_redis_benchmark(port)
    finally:
        await server.stop()

    report = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "cpu": platform.processor() or "unknown",
        "custom": custom,
        "redis_benchmark": rb,
    }
    out_path = RESULTS / "bench.json"
    out_path.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    print(f"\nwrote {out_path}")


if __name__ == "__main__":
    asyncio.run(_main())
