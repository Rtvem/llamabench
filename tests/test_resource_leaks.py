"""Tests [CRITIC] de la boucle 45 : torture-test fuites de FD, /tmp et processus enfants."""

from __future__ import annotations

import asyncio
import contextlib
import glob
import os
from pathlib import Path

from llamabench.metrics import list_live_child_pids_matching
from llamabench.runner import LlamaServerRunner, RunnerStartupError
from llamabench.tasks.code_gen import run_code_in_sandbox
from llamabench.types import BackendType, ModelConfig, RuntimeConfig


def _open_fd_count() -> int:
    return len(os.listdir("/proc/self/fd"))


def test_no_fd_tmp_or_process_leaks_across_cycles(tmp_path: Path) -> None:
    del tmp_path
    fd_before = _open_fd_count()
    tmp_before = set(glob.glob("/tmp/llamabench_sandbox_*"))

    async def cycle() -> None:
        # 1. Start + normal stop avec helper child
        m_ok = ModelConfig(
            id="ok",
            model_path="mock://ok.gguf",
            backend=BackendType.MOCK,
            mock_args=("--spawn-helper-child",),
            runtime=RuntimeConfig(startup_timeout_s=5.0, warmup_requests=0),
        )
        for _ in range(3):
            async with LlamaServerRunner(m_ok, poll_vram=False) as runner:
                await runner.chat_complete("hi", item_id="math-03")

        # 2. Immediate crash au démarrage
        m_bad = ModelConfig(
            id="bad",
            model_path="mock://bad.gguf",
            backend=BackendType.MOCK,
            mock_args=("--exit-immediately", "9"),
            runtime=RuntimeConfig(startup_timeout_s=3.0, warmup_requests=0),
        )
        for _ in range(2):
            with contextlib.suppress(RunnerStartupError):
                await LlamaServerRunner(m_bad, poll_vram=False).start()

        # 3. Cycles sandbox (valide + timeout)
        await run_code_in_sandbox("def f():\n    return 1\n", ["assert f() == 1"], timeout_s=1.0)
        await run_code_in_sandbox("def f():\n    while True:\n        pass\n", ["assert f()"], timeout_s=0.4)

    asyncio.run(cycle())

    fd_after = _open_fd_count()
    tmp_after = set(glob.glob("/tmp/llamabench_sandbox_*"))
    orphans = list_live_child_pids_matching("--spawn-helper-child")
    assert orphans == [], f"Orphelins détectés: {orphans}"
    assert tmp_after == tmp_before, f"Dossiers sandbox résiduels: {tmp_after - tmp_before}"
    # Tolérance légère de +/- 3 FDs (caches internes Python/loop).
    assert fd_after <= fd_before + 3, f"Fuite de FD suspectée: avant={fd_before}, après={fd_after}"
