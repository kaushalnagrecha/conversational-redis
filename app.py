"""
HuggingFace Spaces entrypoint.

Because HF Spaces exposes exactly one HTTP port to the internet, the RESP
engine cannot be reachable from outside the container. The engine therefore
runs as a child process bound to localhost; the launcher waits for its TCP
port to be ready, then starts Gradio on the Space's HTTP port. External
access flows through the chat UI and (optionally) the SSE MCP endpoint that
`mcp_server=True` exposes on the same HTTP port. See DESIGN.md
§"HF Spaces TCP constraint".

Env vars:
    ENGINE_HOST, ENGINE_PORT      - defaults 127.0.0.1 : 6380
    ENGINE_MAXMEMORY              - bytes, defaults 128 MiB
    LLM_BACKEND                   - 'auto' | 'anthropic' | 'hf' | 'raw'
    ANTHROPIC_API_KEY, HF_TOKEN   - credentials for the LLM backends
    GRADIO_SERVER_PORT            - HF sets this to 7860
"""
from __future__ import annotations

import asyncio
import atexit
import logging
import os
import signal
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path

# Make src/ importable both locally and inside the Space.
ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT / "src"))

from ui import build_ui  # noqa: E402

log = logging.getLogger("app")

ENGINE_HOST = os.environ.get("ENGINE_HOST", "127.0.0.1")
ENGINE_PORT = int(os.environ.get("ENGINE_PORT", "6380"))
ENGINE_MAXMEMORY = int(os.environ.get("ENGINE_MAXMEMORY", str(128 * 1024 * 1024)))
LLM_BACKEND = os.environ.get("LLM_BACKEND", "auto")
GRADIO_PORT = int(os.environ.get("GRADIO_SERVER_PORT", "7860"))


def _wait_for_port(host: str, port: int, timeout: float = 10.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            with socket.create_connection((host, port), timeout=0.5):
                return
        except OSError:
            time.sleep(0.1)
    raise RuntimeError(f"engine did not come up on {host}:{port} within {timeout}s")


def _engine_cmd() -> list[str]:
    return [
        sys.executable, "-m", "miniredis.server",
        "--host", ENGINE_HOST,
        "--port", str(ENGINE_PORT),
        "--maxmemory", str(ENGINE_MAXMEMORY),
    ]


def _engine_env() -> dict[str, str]:
    env = dict(os.environ)
    env["PYTHONPATH"] = str(ROOT / "src") + os.pathsep + env.get("PYTHONPATH", "")
    return env


def _launch_engine() -> subprocess.Popen:
    cmd = _engine_cmd()
    env = _engine_env()
    log.info("starting engine: %s", " ".join(cmd))
    proc = subprocess.Popen(cmd, env=env)
    _wait_for_port(ENGINE_HOST, ENGINE_PORT)
    log.info("engine ready on %s:%s", ENGINE_HOST, ENGINE_PORT)
    return proc


_engine_proc: subprocess.Popen | None = None
_shutdown = threading.Event()


def _engine_watchdog() -> None:
    """Background thread that restarts the engine if it crashes."""
    global _engine_proc
    while not _shutdown.is_set():
        if _engine_proc is not None and _engine_proc.poll() is not None:
            rc = _engine_proc.returncode
            log.error("engine process exited with code %s; restarting...", rc)
            try:
                _engine_proc = _launch_engine()
            except Exception as e:
                log.error("engine restart failed: %s; retrying in 5s", e)
                _shutdown.wait(5.0)
                continue
        _shutdown.wait(2.0)


def _cleanup() -> None:
    """Shutdown hook: stop the watchdog and reap the engine subprocess."""
    _shutdown.set()
    if _engine_proc is not None:
        _engine_proc.terminate()
        try:
            _engine_proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            _engine_proc.kill()
            _engine_proc.wait()


def main() -> None:
    global _engine_proc

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
    )

    # Graceful shutdown on SIGTERM (container stop).
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))

    _engine_proc = _launch_engine()
    atexit.register(_cleanup)

    # Start a watchdog thread to restart the engine if it crashes.
    watchdog = threading.Thread(target=_engine_watchdog, daemon=True)
    watchdog.start()

    demo = build_ui(
        engine_host=ENGINE_HOST,
        engine_port=ENGINE_PORT,
        backend_pref=LLM_BACKEND,
    )
    # Gradio 6.x: theme moves from gr.Blocks() to launch().
    # `mcp_server=True` exposes the tools over Streamable HTTP
    # at /gradio_api/mcp/ (FR7.B4).
    demo.queue().launch(
        server_name="0.0.0.0",
        server_port=GRADIO_PORT,
        mcp_server=True,
    )


if __name__ == "__main__":
    main()
