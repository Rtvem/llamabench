"""Tests [CRITIC] de la boucle 30 : stress concurrence multi-threads (8) et multi-processus (4) sur SQLite WAL."""

from __future__ import annotations

import multiprocessing
import threading
from pathlib import Path

from llamabench.config import parse_manifest_dict
from llamabench.storage import BenchmarkStorage
from llamabench.types import EvaluationResult, TimingMetrics


def _proc_writer(db_path: str, run_id: str, proc_idx: int, count: int) -> None:
    store = BenchmarkStorage(db_path)
    try:
        for i in range(count):
            store.upsert_item_result(
                run_id,
                f"p{proc_idx}",
                EvaluationResult(
                    item_id=f"item-{i:03d}",
                    task_name="math_reasoning",
                    prompt="p",
                    expected="1",
                    output="1",
                    passed=True,
                    score=1.0,
                    timings=TimingMetrics(ttft_ms=5.0, total_ms=10.0, gen_tok_s=100.0),
                ),
            )
    finally:
        store.close()


def test_multithread_8_writers_no_lock_errors(tmp_path: Path) -> None:
    db = tmp_path / "mt.sqlite"
    manifest = parse_manifest_dict(
        {
            "name": "mt",
            "models": [{"id": f"t{i}", "model_path": "mock://m.gguf", "backend": "mock"} for i in range(8)],
            "tasks": ["math_reasoning"],
        }
    )
    with BenchmarkStorage(db) as store:
        rid = store.create_run(manifest)
        for m in manifest.models:
            store.start_model_run(rid, m, dataset_hashes={"math_reasoning": "h"})
        errors: list[Exception] = []

        def worker(idx: int) -> None:
            try:
                for i in range(30):
                    store.upsert_item_result(
                        rid,
                        f"t{idx}",
                        EvaluationResult(
                            item_id=f"it-{i:03d}",
                            task_name="math_reasoning",
                            prompt="p",
                            expected="1",
                            output="1",
                            passed=True,
                            score=1.0,
                        ),
                    )
            except Exception as exc:
                errors.append(exc)

        threads = [threading.Thread(target=worker, args=(i,)) for i in range(8)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        assert errors == []
        assert store.count_items(rid) == 8 * 30
        assert store.integrity_check() == "ok"


def test_multiprocess_4_writers_no_lock_errors(tmp_path: Path) -> None:
    db = tmp_path / "mp.sqlite"
    manifest = parse_manifest_dict(
        {
            "name": "mp",
            "models": [{"id": f"p{i}", "model_path": "mock://m.gguf", "backend": "mock"} for i in range(4)],
            "tasks": ["math_reasoning"],
        }
    )
    with BenchmarkStorage(db) as store:
        rid = store.create_run(manifest)
        for m in manifest.models:
            store.start_model_run(rid, m, dataset_hashes={"math_reasoning": "h"})

    ctx = multiprocessing.get_context("spawn")
    procs = [ctx.Process(target=_proc_writer, args=(str(db), rid, i, 25)) for i in range(4)]
    for p in procs:
        p.start()
    for p in procs:
        p.join(timeout=20.0)
        assert p.exitcode == 0

    with BenchmarkStorage(db) as store:
        assert store.count_items(rid) == 4 * 25
        assert store.integrity_check() == "ok"
