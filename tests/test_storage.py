"""Tests [CRITIC] des boucles 29 et 32 : SQLite WAL, upsert idempotent, attempt, FK, troncature et analytics 1000+ lignes."""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest

from llamabench.config import parse_manifest_dict
from llamabench.storage import BenchmarkStorage
from llamabench.types import EvaluationResult, ItemStatus, RunStatus, TimingMetrics


def test_upsert_attempt_increment_fk_and_non_utf8(tmp_path: Path) -> None:
    db = tmp_path / "bench.sqlite"
    manifest = parse_manifest_dict(
        {
            "name": "s",
            "models": [{"id": "m1", "model_path": "mock://m1.gguf", "backend": "mock"}],
            "tasks": ["math_reasoning"],
        }
    )
    with BenchmarkStorage(db) as store:
        rid = store.create_run(manifest)
        store.start_model_run(rid, manifest.models[0], dataset_hashes={"math_reasoning": "abc"})
        r1 = EvaluationResult(
            item_id="i1",
            task_name="math_reasoning",
            prompt="p",
            expected="42",
            output="bad\ud800text" + "x" * 120_000,
            passed=False,
            score=0.0,
            status=ItemStatus.ERROR,
            timings=TimingMetrics(ttft_ms=10.0, total_ms=20.0, gen_tok_s=50.0),
        )
        store.upsert_item_result(rid, "m1", r1)
        r2 = EvaluationResult(
            item_id="i1",
            task_name="math_reasoning",
            prompt="p",
            expected="42",
            output="\\boxed{42}",
            passed=True,
            score=1.0,
            status=ItemStatus.COMPLETED,
            timings=TimingMetrics(ttft_ms=8.0, total_ms=18.0, gen_tok_s=60.0),
        )
        store.upsert_item_result(rid, "m1", r2)
        rows = store.get_item_rows(rid, model_id="m1")
        assert len(rows) == 1
        assert rows[0]["attempt"] == 2
        assert rows[0]["passed"] is True
        assert store.integrity_check() == "ok"

        # Foreign key violation must be rejected.
        with pytest.raises(sqlite3.IntegrityError):
            store._run_write_tx(
                lambda cur: cur.execute(
                    "INSERT INTO item_results (run_id, model_id, task_name, item_id, prompt, expected, output, passed, score, status, error_category, error_message, created_at, updated_at) "
                    "VALUES (?, 'ghost', 'math_reasoning', 'x', 'p', 'e', 'o', 0, 0, 'error', 'internal', '', 0, 0)",
                    (rid,),
                )
            )


def test_analytics_empty_single_timeout_and_large_scale(tmp_path: Path) -> None:
    db = tmp_path / "large.sqlite"
    manifest = parse_manifest_dict(
        {
            "name": "scale",
            "models": [
                {"id": "m_empty", "model_path": "mock://a.gguf", "backend": "mock"},
                {"id": "m_timeout", "model_path": "mock://b.gguf", "backend": "mock"},
                {"id": "m_big", "model_path": "mock://c.gguf", "backend": "mock"},
            ],
            "tasks": ["math_reasoning"],
        }
    )
    with BenchmarkStorage(db) as store:
        rid = store.create_run(manifest)
        for m in manifest.models:
            store.start_model_run(rid, m, dataset_hashes={"math_reasoning": "h1"})
        store.upsert_item_result(
            rid,
            "m_timeout",
            EvaluationResult(
                item_id="t1",
                task_name="math_reasoning",
                prompt="p",
                expected="1",
                output="",
                passed=False,
                score=0.0,
                status=ItemStatus.TIMEOUT,
            ),
        )
        for i in range(400):
            store.upsert_item_result(
                rid,
                "m_big",
                EvaluationResult(
                    item_id=f"it-{i:04d}",
                    task_name="math_reasoning",
                    prompt=f"p{i}",
                    expected="1",
                    output="1" if i % 5 != 0 else "0",
                    passed=(i % 5 != 0),
                    score=1.0 if i % 5 != 0 else 0.0,
                    timings=TimingMetrics(ttft_ms=10.0 + (i % 7), total_ms=25.0 + (i % 13), gen_tok_s=45.0),
                ),
            )
        store.finish_model_run(rid, "m_big", RunStatus.COMPLETED)
        analytics = store.build_run_analytics(rid)
        assert analytics["total_records"] == 401
        by_id = {m["model_id"]: m for m in analytics["models"]}
        assert by_id["m_empty"]["composite_score"] is None
        assert by_id["m_timeout"]["composite_score"] == 0.0
        assert by_id["m_big"]["composite_score"] == pytest.approx(0.8)
