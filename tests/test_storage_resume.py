"""Tests [CRITIC] des boucles 31 et 33 : drift de reprise, --retry-errors et crash brutal os._exit(1)."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

from llamabench.config import parse_manifest_dict
from llamabench.storage import BenchmarkStorage, ResumeDriftError
from llamabench.types import EvaluationResult, ItemStatus, RunStatus


def test_resume_drift_detection_and_retry_errors(tmp_path: Path) -> None:
    db = tmp_path / "resume.sqlite"
    m1 = parse_manifest_dict(
        {
            "name": "res",
            "models": [{"id": "m1", "model_path": "mock://m1.gguf", "backend": "mock", "sampling": {"temperature": 0.0}}],
            "tasks": ["math_reasoning"],
        }
    )
    m1_drift = parse_manifest_dict(
        {
            "name": "res",
            "models": [{"id": "m1", "model_path": "mock://m1.gguf", "backend": "mock", "sampling": {"temperature": 0.7}}],
            "tasks": ["math_reasoning"],
        }
    )
    with BenchmarkStorage(db) as store:
        rid = store.create_run(m1)
        store.start_model_run(rid, m1.models[0], dataset_hashes={"math_reasoning": "hashA"})
        store.upsert_item_result(
            rid,
            "m1",
            EvaluationResult(
                item_id="ok1",
                task_name="math_reasoning",
                prompt="p",
                expected="1",
                output="1",
                passed=True,
                score=1.0,
                status=ItemStatus.COMPLETED,
            ),
        )
        store.upsert_item_result(
            rid,
            "m1",
            EvaluationResult(
                item_id="err1",
                task_name="math_reasoning",
                prompt="p",
                expected="1",
                output="",
                passed=False,
                score=0.0,
                status=ItemStatus.TIMEOUT,
            ),
        )

        # Sans --retry-errors, les 2 items sont considérés déjà exécutés.
        assert store.get_completed_item_keys(rid, "m1", retry_errors=False) == {
            ("math_reasoning", "ok1"),
            ("math_reasoning", "err1"),
        }
        # Avec --retry-errors, seul ok1 est ignoré.
        assert store.get_completed_item_keys(rid, "m1", retry_errors=True) == {("math_reasoning", "ok1")}

        # Drift bloqué par défaut.
        with pytest.raises(ResumeDriftError, match="Drift"):
            store.verify_resume_compatibility(rid, m1_drift, dataset_hashes={"math_reasoning": "hashA"}, force=False)
        # Autorisé avec force=True et avertissements consignés.
        warns = store.verify_resume_compatibility(rid, m1_drift, dataset_hashes={"math_reasoning": "hashB"}, force=True)
        assert len(warns) >= 2

        # Récupération d'un model_run bloqué en running.
        assert store.recover_stale_model_runs(rid) == 1
        assert store.get_model_runs(rid)[0]["status"] == RunStatus.INTERRUPTED.value


def test_hard_crash_os_exit_leaves_integrity_ok_and_exact_resume(tmp_path: Path) -> None:
    db = tmp_path / "crash.sqlite"
    script = f"""
import os
from llamabench.config import parse_manifest_dict
from llamabench.storage import BenchmarkStorage
from llamabench.types import EvaluationResult
m = parse_manifest_dict({{"name": "c", "models": [{{"id": "m1", "model_path": "mock://a.gguf", "backend": "mock"}}], "tasks": ["math_reasoning"]}})
store = BenchmarkStorage({str(db)!r})
rid = store.create_run(m, run_id="crashrun1")
store.start_model_run(rid, m.models[0], dataset_hashes={{"math_reasoning": "h1"}})
for i in range(5):
    store.upsert_item_result(rid, "m1", EvaluationResult(item_id=f"k{{i}}", task_name="math_reasoning", prompt="p", expected="1", output="1", passed=True, score=1.0))
# Simulation crash brutal sans close() ni checkpoint.
os._exit(1)
"""
    env = dict(os.environ)
    env["PYTHONPATH"] = str(Path(__file__).resolve().parent.parent)
    proc = subprocess.run([sys.executable, "-c", script], env=env, check=False)
    assert proc.returncode == 1

    with BenchmarkStorage(db) as store:
        assert store.integrity_check() == "ok"
        assert store.count_items("crashrun1") == 5
        assert store.recover_stale_model_runs("crashrun1") == 1
        done = store.get_completed_item_keys("crashrun1", "m1")
        assert done == {("math_reasoning", f"k{i}") for i in range(5)}
