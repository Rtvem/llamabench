"""Collecte de métriques RAM (arbre de processus), VRAM (nvidia-smi) et statistiques de distribution."""

from __future__ import annotations

import asyncio
import contextlib
import math
import shutil
import subprocess
from pathlib import Path
from typing import Any

from llamabench.types import DistributionStats, ResourceSnapshot

try:
    import psutil as _psutil
except ImportError:
    _psutil = None


def percentile(sorted_values: list[float], p: float) -> float:
    """Percentile par interpolation linéaire (tableau déjà trié, non vide, fini)."""
    if not sorted_values:
        raise ValueError("sorted_values ne peut pas être vide")
    if len(sorted_values) == 1:
        return sorted_values[0]
    rank = (p / 100.0) * (len(sorted_values) - 1)
    lo = math.floor(rank)
    hi = min(len(sorted_values) - 1, lo + 1)
    frac = rank - lo
    return sorted_values[lo] + (sorted_values[hi] - sorted_values[lo]) * frac


def compute_distribution_stats(values: list[float | None]) -> DistributionStats:
    """Calcule mean, std, min, max et percentiles en filtrant None, bool, NaN et Inf."""
    clean = sorted(
        float(v)
        for v in values
        if v is not None and not isinstance(v, bool) and math.isfinite(float(v))
    )
    if not clean:
        return DistributionStats(count=0)
    n = len(clean)
    mean = sum(clean) / n
    if n > 1:
        variance = sum((x - mean) ** 2 for x in clean) / (n - 1)
        std = math.sqrt(variance)
    else:
        std = 0.0
    return DistributionStats(
        count=n,
        mean=mean,
        std=std,
        min=clean[0],
        max=clean[-1],
        p10=percentile(clean, 10.0),
        p25=percentile(clean, 25.0),
        p50=percentile(clean, 50.0),
        p75=percentile(clean, 75.0),
        p90=percentile(clean, 90.0),
        p95=percentile(clean, 95.0),
        p99=percentile(clean, 99.0),
    )


def _read_proc_rss_and_ppid(pid: int) -> tuple[float, int, str] | None:
    """Lit RSS (Mo), PPid et State dans ``/proc/<pid>/status``."""
    status_path = Path(f"/proc/{pid}/status")
    try:
        content = status_path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None
    rss_kb = 0.0
    ppid = -1
    state = "?"
    for line in content.splitlines():
        if line.startswith("State:"):
            parts = line.split()
            if len(parts) >= 2:
                state = parts[1]
        elif line.startswith("PPid:"):
            parts = line.split()
            if len(parts) >= 2:
                try:
                    ppid = int(parts[1])
                except ValueError:
                    ppid = -1
        elif line.startswith("VmRSS:"):
            parts = line.split()
            if len(parts) >= 2:
                try:
                    rss_kb = float(parts[1])
                except ValueError:
                    rss_kb = 0.0
    if state == "Z":
        return 0.0, ppid, state
    return rss_kb / 1024.0, ppid, state


def get_process_tree_pids(root_pid: int) -> list[int]:
    """Retourne ``root_pid`` et tous ses descendants vivants (via /proc)."""
    proc_dir = Path("/proc")
    if not proc_dir.is_dir():
        return [root_pid]
    children: dict[int, list[int]] = {}
    alive: set[int] = set()
    for entry in proc_dir.iterdir():
        if not entry.name.isdigit():
            continue
        pid = int(entry.name)
        info = _read_proc_rss_and_ppid(pid)
        if info is None:
            continue
        _, ppid, _ = info
        alive.add(pid)
        children.setdefault(ppid, []).append(pid)
    if root_pid not in alive:
        return []
    result: list[int] = []
    stack = [root_pid]
    seen: set[int] = set()
    while stack:
        cur = stack.pop()
        if cur in seen:
            continue
        seen.add(cur)
        result.append(cur)
        stack.extend(children.get(cur, ()))
    return result


def sample_process_ram_mb(root_pid: int) -> tuple[float | None, str]:
    """Échantillonne la RAM RSS cumulée de l'arbre de processus (psutil ou fallback /proc)."""
    if root_pid <= 0:
        return None, "unavailable"
    if _psutil is not None:
        try:
            proc = _psutil.Process(root_pid)
            total = float(proc.memory_info().rss)
            for child in proc.children(recursive=True):
                try:
                    total += float(child.memory_info().rss)
                except _psutil.Error:
                    continue
            return total / (1024.0 * 1024.0), "psutil"
        except _psutil.Error:
            return None, "psutil"
    pids = get_process_tree_pids(root_pid)
    if not pids:
        return None, "proc"
    total_mb = 0.0
    found = False
    for pid in pids:
        info = _read_proc_rss_and_ppid(pid)
        if info is not None and info[2] != "Z":
            total_mb += info[0]
            found = True
    return (total_mb if found else None), "proc"


def parse_nvidia_smi_output(output: str) -> float | None:
    """Parse ``nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits``."""
    values: list[float] = []
    for raw_line in output.splitlines():
        line = raw_line.strip()
        if not line or line.upper() in ("[N/A]", "N/A", "[NOT SUPPORTED]"):
            continue
        token = line.split(",", 1)[0].strip()
        try:
            val = float(token)
        except ValueError:
            continue
        if math.isfinite(val) and val >= 0.0:
            values.append(val)
    if not values:
        return None
    return sum(values)


def sample_vram_mb(*, timeout_s: float = 1.5) -> tuple[float | None, str]:
    """Interroge ``nvidia-smi`` si disponible, avec fallback propre ``None``."""
    exe = shutil.which("nvidia-smi")
    if exe is None:
        return None, "unavailable"
    try:
        proc = subprocess.run(
            [exe, "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None, "nvidia_smi_error"
    if proc.returncode != 0:
        return None, "nvidia_smi_error"
    parsed = parse_nvidia_smi_output(proc.stdout)
    return parsed, ("nvidia_smi" if parsed is not None else "unavailable")


def list_live_child_pids_matching(substring: str) -> list[tuple[int, str]]:
    """Retourne les PIDs actifs (non-zombies) dont ``/proc/<pid>/cmdline`` contient ``substring``."""
    matches: list[tuple[int, str]] = []
    proc_dir = Path("/proc")
    if not proc_dir.is_dir():
        return matches
    for entry in proc_dir.iterdir():
        if not entry.name.isdigit():
            continue
        pid = int(entry.name)
        info = _read_proc_rss_and_ppid(pid)
        if info is None or info[2] == "Z":
            continue
        try:
            raw_cmd = (entry / "cmdline").read_bytes()
        except OSError:
            continue
        cmd = raw_cmd.replace(b"\x00", b" ").decode("utf-8", errors="replace").strip()
        if substring in cmd:
            matches.append((pid, cmd))
    return matches


def list_live_mock_server_pids() -> list[tuple[int, str]]:
    """Retourne les vrais processus ``python -m llamabench.mock_server`` vivants (non-zombies)."""
    matches: list[tuple[int, str]] = []
    proc_dir = Path("/proc")
    if not proc_dir.is_dir():
        return matches
    for entry in proc_dir.iterdir():
        if not entry.name.isdigit():
            continue
        pid = int(entry.name)
        info = _read_proc_rss_and_ppid(pid)
        if info is None or info[2] == "Z":
            continue
        try:
            raw_cmd = (entry / "cmdline").read_bytes()
        except OSError:
            continue
        argv = [p.decode("utf-8", errors="replace") for p in raw_cmd.split(b"\x00") if p]
        if not argv:
            continue
        exe_name = Path(argv[0]).name.lower()
        if not exe_name.startswith("python"):
            continue
        for i in range(len(argv) - 1):
            if argv[i] == "-m" and argv[i + 1] == "llamabench.mock_server":
                matches.append((pid, " ".join(argv)))
                break
    return matches


class ResourceMonitor:
    """Moniteur asynchrone échantillonnant le pic RAM/VRAM pendant l'exécution d'un modèle."""

    def __init__(self, pid: int, *, interval_s: float = 0.25, poll_vram: bool = True) -> None:
        self._pid = pid
        self._interval_s = max(0.05, interval_s)
        self._poll_vram = poll_vram
        self._peak_ram_mb: float | None = None
        self._peak_vram_mb: float | None = None
        self._ram_source = "unavailable"
        self._vram_source = "unavailable"
        self._samples = 0
        self._stop_event = asyncio.Event()
        self._task: asyncio.Task[None] | None = None
        self._vram_available: bool | None = None

    def sample_once(self) -> None:
        ram_mb, ram_src = sample_process_ram_mb(self._pid)
        self._ram_source = ram_src
        if ram_mb is not None and (self._peak_ram_mb is None or ram_mb > self._peak_ram_mb):
            self._peak_ram_mb = ram_mb
        if self._poll_vram and self._vram_available is not False:
            vram_mb, vram_src = sample_vram_mb(timeout_s=1.0)
            self._vram_source = vram_src
            if vram_src == "unavailable" and self._vram_available is None:
                self._vram_available = False
            elif vram_mb is not None:
                self._vram_available = True
                if self._peak_vram_mb is None or vram_mb > self._peak_vram_mb:
                    self._peak_vram_mb = vram_mb
        self._samples += 1

    async def _loop(self) -> None:
        while not self._stop_event.is_set():
            self.sample_once()
            try:
                await asyncio.wait_for(self._stop_event.wait(), timeout=self._interval_s)
            except TimeoutError:
                continue

    def start(self) -> None:
        if self._task is None:
            self.sample_once()
            self._task = asyncio.create_task(self._loop())

    async def stop(self) -> ResourceSnapshot:
        self._stop_event.set()
        if self._task is not None:
            try:
                await asyncio.wait_for(self._task, timeout=2.0)
            except TimeoutError:
                self._task.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await self._task
            self._task = None
        return self.snapshot()

    def snapshot(self) -> ResourceSnapshot:
        return ResourceSnapshot(
            peak_ram_mb=self._peak_ram_mb,
            peak_vram_mb=self._peak_vram_mb,
            ram_source=self._ram_source,
            vram_source=self._vram_source,
            samples=self._samples,
        )


def describe_env() -> dict[str, Any]:
    """Renvoie un dict minimal de métadonnées système pour reproductibilité."""
    import os
    import platform
    import sys

    return {
        "python_version": sys.version.split()[0],
        "platform": platform.platform(),
        "cpu_count": os.cpu_count() or 1,
        "psutil_available": _psutil is not None,
        "nvidia_smi_available": shutil.which("nvidia-smi") is not None,
    }
