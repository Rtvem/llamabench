"""Tests [CRITIC] de la boucle 7 : RAM /proc, fallback VRAM nvidia-smi, percentiles et filtres NaN."""

from __future__ import annotations

import asyncio
import math
import os
import subprocess

import pytest

from llamabench.metrics import (
    ResourceMonitor,
    compute_distribution_stats,
    parse_nvidia_smi_output,
    percentile,
    sample_process_ram_mb,
    sample_vram_mb,
)


def test_distribution_stats_edge_cases() -> None:
    empty = compute_distribution_stats([])
    assert empty.count == 0 and empty.mean is None and empty.p50 is None

    single = compute_distribution_stats([42.0])
    assert single.count == 1 and single.mean == 42.0 and single.std == 0.0 and single.p99 == 42.0

    noisy = compute_distribution_stats([10.0, None, math.nan, math.inf, -math.inf, 20.0, 30.0, 40.0])
    assert noisy.count == 4
    assert noisy.mean == pytest.approx(25.0)
    assert noisy.p50 == pytest.approx(25.0)
    assert percentile([1.0, 2.0, 3.0, 4.0], 25.0) == pytest.approx(1.75)


def test_sample_ram_self_and_missing_pid() -> None:
    ram_mb, source = sample_process_ram_mb(os.getpid())
    assert ram_mb is not None and ram_mb > 1.0
    assert source in ("proc", "psutil")

    dead_ram, _ = sample_process_ram_mb(999_999_991)
    assert dead_ram is None

    neg_ram, _ = sample_process_ram_mb(-5)
    assert neg_ram is None


def test_parse_nvidia_smi_and_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    assert parse_nvidia_smi_output("1024\n2048\n") == pytest.approx(3072.0)
    assert parse_nvidia_smi_output("512, MiB\n[N/A]\n") == pytest.approx(512.0)
    assert parse_nvidia_smi_output("[N/A]\nN/A\n") is None
    assert parse_nvidia_smi_output("NaN\n") is None

    monkeypatch.setattr("shutil.which", lambda _cmd: None)
    vram, src = sample_vram_mb()
    assert vram is None and src == "unavailable"

    def _timeout_run(*_args: object, **_kwargs: object) -> subprocess.CompletedProcess[str]:
        raise subprocess.TimeoutExpired(cmd="nvidia-smi", timeout=1.0)

    monkeypatch.setattr("shutil.which", lambda _cmd: "/usr/bin/nvidia-smi")
    monkeypatch.setattr("subprocess.run", _timeout_run)
    vram2, src2 = sample_vram_mb()
    assert vram2 is None and src2 == "nvidia_smi_error"


def test_resource_monitor_lifecycle() -> None:
    async def run() -> None:
        mon = ResourceMonitor(os.getpid(), interval_s=0.05, poll_vram=False)
        mon.start()
        await asyncio.sleep(0.12)
        snap = await mon.stop()
        assert snap.peak_ram_mb is not None and snap.peak_ram_mb > 1.0
        assert snap.samples >= 2

    asyncio.run(run())
