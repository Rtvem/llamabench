"""Tests [CRITIC] de la boucle 36 : injection de pannes complète et auto-restart borné du serveur."""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest

from llamabench.config import parse_manifest_dict
from llamabench.orchestrator import run_benchmark
from llamabench.storage import BenchmarkStorage
from llamabench.types import ErrorCategory, ItemStatus, RunStatus


@pytest.mark.parametrize(
    ("fault_name", "mock_args", "expected_status", "expected_cat"),
    [
        ("truncated_sse", ["--truncate-sse"], ItemStatus.TRUNCATED, ErrorCategory.STREAM_TRUNCATED),
        ("stall_timeout", ["--stall-after-tokens", "1", "--stall-ms", "1500"], ItemStatus.TIMEOUT, ErrorCategory.TIMEOUT),
        ("http_500", ["--http-error-code", "500"], ItemStatus.ERROR, ErrorCategory.HTTP_ERROR),
        ("http_503", ["--http-error-code", "503"], ItemStatus.ERROR, ErrorCategory.HTTP_ERROR),
        ("malformed_json", ["--malformed-json"], ItemStatus.ERROR, ErrorCategory.MALFORMED_RESPONSE),
    ],
)
def test_fault_injection_classification(
    tmp_path: Path,
    fault_name: str,
    mock_args: list[str],
    expected_status: ItemStatus,
    expected_cat: ErrorCategory,
) -> None:
    db = tmp_path / f"{fault_name}.sqlite"
    manifest = parse_manifest_dict(
        {
            "name": fault_name,
            "models": [
                {
                    "id": "m",
                    "model_path": "mock://m.gguf",
                    "backend": "mock",
                    "mock_args": mock_args,
                    "runtime": {
                        "startup_timeout_s": 5.0,
                        "request_timeout_s": 2.0,
                        "stream_idle_timeout_s": 0.25,
                        "warmup_requests": 0,
                        "max_retries": 1,
                        "max_server_restarts": 0,
                    },
                }
            ],
            "tasks": [{"name": "math_reasoning", "max_items": 1}],
        }
    )
    with BenchmarkStorage(db) as store:
        outcome = asyncio.run(run_benchmark(manifest, store, poll_vram=False))
        assert outcome.status == RunStatus.COMPLETED
        rows = store.get_item_rows(outcome.run_id)
        assert len(rows) == 1
        assert rows[0]["status"] == expected_status.value
        assert rows[0]["error_category"] == expected_cat.value
        assert rows[0]["passed"] is False


def test_auto_restart_recovers_from_mid_run_os_exit_137(tmp_path: Path) -> None:
    db = tmp_path / "restart.sqlite"
    manifest = parse_manifest_dict(
        {
            "name": "restart-test",
            "models": [
                {
                    "id": "crasher",
                    "model_path": "mock://c.gguf",
                    "backend": "mock",
                    "mock_profile": "q8_accurate",
                    "mock_args": ["--fail-after-n", "2", "--token-delay-scale", "0.1"],
                    "runtime": {
                        "startup_timeout_s": 5.0,
                        "warmup_requests": 0,
                        "max_retries": 0,
                        "max_server_restarts": 2,
                    },
                }
            ],
            "tasks": [{"name": "math_reasoning", "max_items": 3}],
        }
    )
    with BenchmarkStorage(db) as store:
        outcome = asyncio.run(run_benchmark(manifest, store, poll_vram=False))
        assert outcome.status == RunStatus.COMPLETED
        mrun = store.get_model_runs(outcome.run_id)[0]
        assert mrun["restart_count"] >= 1
        rows = store.get_item_rows(outcome.run_id)
        assert len(rows) == 3
        assert all(r["status"] == ItemStatus.COMPLETED.value for r in rows)
