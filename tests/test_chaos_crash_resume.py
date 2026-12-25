"""Tests [CRITIC] de la boucle 35 : crash serveur mid-run, SIGTERM réel et reprise exacte sans relancer les items OK."""

from __future__ import annotations

import asyncio
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

from llamabench.config import parse_manifest_dict
from llamabench.metrics import list_live_child_pids_matching
from llamabench.orchestrator import run_benchmark
from llamabench.storage import BenchmarkStorage
from llamabench.types import ItemStatus, RunStatus


def test_crash_mid_run_and_resume_retry_errors(tmp_path: Path) -> None:
    db = tmp_path / "crash_resume.sqlite"
    manifest_crash = parse_manifest_dict(
        {
            "name": "cr",
            "models": [
                {
                    "id": "flaky",
                    "model_path": "mock://flaky.gguf",
                    "backend": "mock",
                    "mock_profile": "q8_accurate",
                    "mock_args": ["--fail-after-n", "3", "--token-delay-scale", "0.1"],
                    "runtime": {
                        "startup_timeout_s": 5.0,
                        "warmup_requests": 0,
                        "max_retries": 0,
                        "max_server_restarts": 0,
                    },
                }
            ],
            "tasks": [{"name": "math_reasoning", "max_items": 5}],
        }
    )
    with BenchmarkStorage(db) as store:
        o1 = asyncio.run(run_benchmark(manifest_crash, store, poll_vram=False))
        assert o1.items_executed == 5
        rows1 = {r["item_id"]: r for r in store.get_item_rows(o1.run_id, model_id="flaky")}
        completed_before = {k: v for k, v in rows1.items() if v["status"] == ItemStatus.COMPLETED.value}
        errored_before = {k: v for k, v in rows1.items() if v["status"] != ItemStatus.COMPLETED.value}
        assert len(completed_before) == 2
        assert len(errored_before) == 3

        # Reprise sans --fail-after-n en forçant la tolérance de drift pour tester retry_errors uniquement.
        manifest_fixed = parse_manifest_dict(
            {
                "name": "cr",
                "models": [
                    {
                        "id": "flaky",
                        "model_path": "mock://flaky.gguf",
                        "backend": "mock",
                        "mock_profile": "q8_accurate",
                        "mock_args": ["--token-delay-scale", "0.1"],
                        "runtime": {
                            "startup_timeout_s": 5.0,
                            "warmup_requests": 0,
                            "max_retries": 0,
                            "max_server_restarts": 0,
                        },
                    }
                ],
                "tasks": [{"name": "math_reasoning", "max_items": 5}],
            }
        )
        o2 = asyncio.run(
            run_benchmark(
                manifest_fixed,
                store,
                resume=True,
                run_id=o1.run_id,
                retry_errors=True,
                force_resume=True,
                poll_vram=False,
            )
        )
        assert o2.items_skipped == 2
        assert o2.items_executed == 3
        rows2 = {r["item_id"]: r for r in store.get_item_rows(o1.run_id, model_id="flaky")}
        assert all(r["status"] == ItemStatus.COMPLETED.value and r["passed"] for r in rows2.values())
        for k, prev in completed_before.items():
            assert rows2[k]["attempt"] == 1
            assert rows2[k]["created_at"] == prev["created_at"]
        for k in errored_before:
            assert rows2[k]["attempt"] == 2


def test_real_sigterm_interrupts_cleanly_zero_orphan_and_resumes(tmp_path: Path) -> None:
    db = tmp_path / "sigterm.sqlite"
    manifest_file = tmp_path / "sigterm.yaml"
    manifest_file.write_text(
        """name: "sigterm-chaos"
models:
  - id: "slow_sig"
    model_path: "mock://slow.gguf"
    backend: "mock"
    mock_profile: "q8_accurate"
    mock_args: ["--token-delay-scale", "1.4", "--spawn-helper-child"]
    runtime:
      startup_timeout_s: 10.0
      request_timeout_s: 15.0
      warmup_requests: 0
tasks:
  - name: "math_reasoning"
    max_items: 8
""",
        encoding="utf-8",
    )
    root = str(Path(__file__).resolve().parent.parent)
    env = dict(os.environ)
    env["PYTHONPATH"] = root

    proc = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "llamabench",
            "run",
            str(manifest_file),
            "--db",
            str(db),
            "--run-id",
            "sigrun1",
            "--no-report",
            "--no-vram",
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=env,
    )

    # Attend que le mock server ait écrit au moins 1 item dans SQLite avant d'envoyer SIGTERM.
    deadline = time.monotonic() + 10.0
    saved_before = 0
    while time.monotonic() < deadline:
        if db.exists():
            with BenchmarkStorage(db) as st:
                saved_before = st.count_items("sigrun1")
            if saved_before >= 1:
                break
        time.sleep(0.1)
    assert saved_before >= 1, "Aucun item persisté avant SIGTERM"

    proc.send_signal(signal.SIGTERM)
    _out, _err = proc.communicate(timeout=8.0)
    assert proc.returncode == 130

    time.sleep(0.2)
    orphans = list_live_child_pids_matching("--spawn-helper-child")
    assert orphans == [], f"Processus mock orphelins détectés après SIGTERM: {orphans}"

    with BenchmarkStorage(db) as store:
        assert store.integrity_check() == "ok"
        run_row = store.get_run("sigrun1")
        assert run_row is not None and run_row["status"] == RunStatus.INTERRUPTED.value
        before_rows = {r["item_id"]: r for r in store.get_item_rows("sigrun1", model_id="slow_sig")}
        assert len(before_rows) >= 1

    # Reprise complète via CLI --resume.
    res = subprocess.run(
        [
            sys.executable,
            "-m",
            "llamabench",
            "run",
            str(manifest_file),
            "--db",
            str(db),
            "--resume",
            "--run-id",
            "sigrun1",
            "--no-report",
            "--no-vram",
        ],
        capture_output=True,
        text=True,
        timeout=30.0,
        env=env,
        check=False,
    )
    assert res.returncode == 0, res.stderr

    with BenchmarkStorage(db) as store:
        after_rows = {r["item_id"]: r for r in store.get_item_rows("sigrun1", model_id="slow_sig")}
        assert len(after_rows) == 8
        for k, prev in before_rows.items():
            assert after_rows[k]["attempt"] == 1
            assert after_rows[k]["created_at"] == prev["created_at"]
        assert store.get_run("sigrun1")["status"] == RunStatus.COMPLETED.value  # type: ignore[index]
