"""Tests [CRITIC] de la boucle 34 : isolation des pannes entre modèles, warmups exclus et exécution séquentielle."""

from __future__ import annotations

import asyncio
from pathlib import Path

from llamabench.config import parse_manifest_dict
from llamabench.orchestrator import run_benchmark
from llamabench.storage import BenchmarkStorage
from llamabench.types import RunStatus


def test_orchestrator_isolates_startup_failure_and_excludes_warmups(tmp_path: Path) -> None:
    db = tmp_path / "orch.sqlite"
    manifest = parse_manifest_dict(
        {
            "name": "orch-test",
            "models": [
                {
                    "id": "bad_boot",
                    "model_path": "mock://bad.gguf",
                    "backend": "mock",
                    "mock_args": ["--exit-immediately", "7"],
                    "runtime": {"startup_timeout_s": 5.0, "warmup_requests": 1},
                },
                {
                    "id": "healthy_cold",
                    "model_path": "mock://ok.gguf",
                    "backend": "mock",
                    "mock_profile": "q8_accurate",
                    "mock_args": ["--cold-start-extra-ms", "450", "--token-delay-scale", "0.1"],
                    "runtime": {"startup_timeout_s": 5.0, "warmup_requests": 1},
                },
            ],
            "tasks": [{"name": "math_reasoning", "max_items": 3}],
        }
    )
    with BenchmarkStorage(db) as store:
        outcome = asyncio.run(run_benchmark(manifest, store, poll_vram=False))
        assert outcome.status == RunStatus.COMPLETED
        assert outcome.models_failed == 1
        assert outcome.models_completed == 1
        assert outcome.items_executed == 3

        rows = store.get_item_rows(outcome.run_id)
        assert len(rows) == 3
        assert all(r["model_id"] == "healthy_cold" for r in rows)
        assert all(r["item_id"] != "__warmup__" for r in rows)
        assert all(r["ttft_ms"] is not None and r["ttft_ms"] < 250.0 for r in rows)

        mruns = {m["model_id"]: m for m in store.get_model_runs(outcome.run_id)}
        assert mruns["bad_boot"]["status"] == RunStatus.FAILED.value
        assert mruns["healthy_cold"]["status"] == RunStatus.COMPLETED.value
        assert len(mruns["healthy_cold"]["warmup_ms"]) == 1
        assert mruns["healthy_cold"]["warmup_ms"][0] >= 400.0
        assert mruns["healthy_cold"]["peak_ram_mb"] is not None
        assert mruns["healthy_cold"]["peak_ram_mb"] > 0.0
