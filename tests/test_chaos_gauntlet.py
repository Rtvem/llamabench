"""Tests [CRITIC] de la boucle 46 : gauntlet chaos 5 modèles simultanés + reprise + rapport HTML."""

from __future__ import annotations

import asyncio
from pathlib import Path

from llamabench.config import parse_manifest_dict
from llamabench.metrics import list_live_mock_server_pids
from llamabench.orchestrator import run_benchmark
from llamabench.report import verify_report_html, write_html_report
from llamabench.storage import BenchmarkStorage
from llamabench.types import RunStatus


def test_5_model_chaos_gauntlet_resume_and_report(tmp_path: Path) -> None:
    db = tmp_path / "gauntlet.sqlite"
    html_out = tmp_path / "gauntlet.html"
    manifest = parse_manifest_dict(
        {
            "name": "chaos-gauntlet",
            "models": [
                {
                    "id": "m_healthy",
                    "model_path": "mock://healthy.gguf",
                    "backend": "mock",
                    "mock_profile": "q8_accurate",
                    "mock_args": ["--token-delay-scale", "0.1"],
                    "runtime": {"startup_timeout_s": 5.0, "warmup_requests": 0},
                },
                {
                    "id": "m_boot_crash",
                    "model_path": "mock://bootcrash.gguf",
                    "backend": "mock",
                    "mock_args": ["--exit-immediately", "13"],
                    "runtime": {"startup_timeout_s": 5.0, "warmup_requests": 0},
                },
                {
                    "id": "m_mid_crash",
                    "model_path": "mock://midcrash.gguf",
                    "backend": "mock",
                    "mock_profile": "q6_balanced",
                    "mock_args": ["--fail-after-n", "2", "--token-delay-scale", "0.1"],
                    "runtime": {
                        "startup_timeout_s": 5.0,
                        "warmup_requests": 0,
                        "max_retries": 0,
                        "max_server_restarts": 2,
                    },
                },
                {
                    "id": "m_trunc_timeout",
                    "model_path": "mock://trunc.gguf",
                    "backend": "mock",
                    "mock_args": ["--truncate-sse", "--token-delay-scale", "0.1"],
                    "runtime": {
                        "startup_timeout_s": 5.0,
                        "request_timeout_s": 2.0,
                        "stream_idle_timeout_s": 0.4,
                        "warmup_requests": 0,
                        "max_retries": 0,
                    },
                },
                {
                    "id": "m_cold_start",
                    "model_path": "mock://cold.gguf",
                    "backend": "mock",
                    "mock_profile": "q4_fast",
                    "mock_args": ["--cold-start-extra-ms", "400", "--token-delay-scale", "0.1"],
                    "runtime": {"startup_timeout_s": 5.0, "warmup_requests": 1},
                },
            ],
            "tasks": [
                {"name": "math_reasoning", "max_items": 3},
                {"name": "format_compliance", "max_items": 2},
            ],
        }
    )

    with BenchmarkStorage(db) as store:
        outcome = asyncio.run(run_benchmark(manifest, store, poll_vram=False))
        assert outcome.status == RunStatus.COMPLETED
        assert outcome.models_failed == 1
        assert outcome.models_completed == 4

        mruns = {m["model_id"]: m for m in store.get_model_runs(outcome.run_id)}
        assert mruns["m_boot_crash"]["status"] == RunStatus.FAILED.value
        assert mruns["m_mid_crash"]["restart_count"] >= 1
        assert len(mruns["m_cold_start"]["warmup_ms"]) == 1
        assert mruns["m_cold_start"]["warmup_ms"][0] >= 350.0

        # Reprise sans retry_errors : aucun item supplémentaire ne doit être relancé sur les modèles sains.
        o_res = asyncio.run(run_benchmark(manifest, store, resume=True, run_id=outcome.run_id, poll_vram=False))
        assert o_res.items_skipped >= 15

        write_html_report(store, outcome.run_id, html_out)
        assert store.integrity_check() == "ok"

    html_text = html_out.read_text(encoding="utf-8")
    assert verify_report_html(html_text) == []
    assert list_live_mock_server_pids() == []
