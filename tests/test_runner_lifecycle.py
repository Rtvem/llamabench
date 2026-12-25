"""Tests [CRITIC] de la boucle 10 : anti-zombies, pipe drain spam stderr, crash immédiat et timeout /health."""

from __future__ import annotations

import asyncio
import os
import re
import time
from pathlib import Path

import pytest

from llamabench.runner import LlamaServerRunner, RunnerStartupError
from llamabench.types import BackendType, ModelConfig, RuntimeConfig


def _pid_alive_non_zombie(pid: int) -> bool:
    status_file = Path(f"/proc/{pid}/status")
    if not status_file.exists():
        return False
    try:
        text = status_file.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return False
    for line in text.splitlines():
        if line.startswith("State:"):
            return "Z" not in line.split()[1]
    return False


def test_helper_child_is_killed_and_reaped_on_stop() -> None:
    async def run() -> None:
        model = ModelConfig(
            id="helper",
            model_path="mock://h.gguf",
            backend=BackendType.MOCK,
            mock_args=("--spawn-helper-child",),
            runtime=RuntimeConfig(startup_timeout_s=5.0, shutdown_timeout_s=2.0, warmup_requests=0),
        )
        runner = LlamaServerRunner(model, poll_vram=False)
        await runner.start()
        assert runner.pid is not None
        server_pid = runner.pid
        m = re.search(r"HELPER_PID=(\d+)", runner.stderr_tail(50))
        assert m is not None, f"HELPER_PID non trouvé dans stderr: {runner.stderr_tail(50)}"
        helper_pid = int(m.group(1))
        assert _pid_alive_non_zombie(helper_pid)
        await runner.stop()
        # Laisse un bref instant au noyau pour récolter le groupe tué.
        await asyncio.sleep(0.1)
        assert not _pid_alive_non_zombie(server_pid)
        assert not _pid_alive_non_zombie(helper_pid)
        with pytest.raises(ProcessLookupError):
            os.kill(helper_pid, 0)

    asyncio.run(run())


def test_stderr_spam_over_256kb_does_not_deadlock() -> None:
    async def run() -> None:
        model = ModelConfig(
            id="spam",
            model_path="mock://s.gguf",
            backend=BackendType.MOCK,
            mock_args=("--stderr-spam-kb", "320"),
            runtime=RuntimeConfig(startup_timeout_s=5.0, warmup_requests=0),
        )
        async with LlamaServerRunner(model, poll_vram=False) as runner:
            assert runner.is_running
            r = await runner.chat_complete("hi", item_id="math-03")
            assert r.text != ""

    asyncio.run(run())


def test_immediate_crash_fails_fast_and_503_respects_timeout() -> None:
    async def run() -> None:
        crash_model = ModelConfig(
            id="crash_now",
            model_path="mock://c.gguf",
            backend=BackendType.MOCK,
            mock_args=("--exit-immediately", "42"),
            runtime=RuntimeConfig(startup_timeout_s=10.0, warmup_requests=0),
        )
        t0 = time.monotonic()
        with pytest.raises(RunnerStartupError, match="code=42"):
            await LlamaServerRunner(crash_model, poll_vram=False).start()
        assert time.monotonic() - t0 < 2.0

        stuck_model = ModelConfig(
            id="stuck503",
            model_path="mock://st.gguf",
            backend=BackendType.MOCK,
            mock_args=("--health-503-count", "9999"),
            runtime=RuntimeConfig(startup_timeout_s=0.6, health_poll_interval_s=0.05, warmup_requests=0),
        )
        t1 = time.monotonic()
        with pytest.raises(RunnerStartupError, match="Timeout readiness"):
            await LlamaServerRunner(stuck_model, poll_vram=False).start()
        elapsed = time.monotonic() - t1
        assert 0.5 <= elapsed < 2.5

    asyncio.run(run())
