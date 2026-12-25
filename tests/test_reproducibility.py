"""Tests [CRITIC] de la boucle 38 : reproductibilité déterministe et invariants temporels/RAM."""

from __future__ import annotations

import asyncio
from pathlib import Path

from llamabench.config import parse_manifest_dict
from llamabench.orchestrator import run_benchmark
from llamabench.storage import BenchmarkStorage


def test_double_run_reproducibility_and_timing_invariants(tmp_path: Path) -> None:
    manifest = parse_manifest_dict(
        {
            "name": "repro",
            "models": [
                {
                    "id": "q8",
                    "model_path": "mock://q8.gguf",
                    "backend": "mock",
                    "mock_profile": "q8_accurate",
                    "mock_args": ["--token-delay-scale", "0.1"],
                    "runtime": {"startup_timeout_s": 5.0, "warmup_requests": 1},
                }
            ],
            "tasks": [
                {"name": "math_reasoning", "max_items": 4},
                {"name": "perplexity", "max_items": 2},
                {"name": "format_compliance", "max_items": 3},
            ],
        }
    )

    with BenchmarkStorage(tmp_path / "r1.sqlite") as s1, BenchmarkStorage(tmp_path / "r2.sqlite") as s2:
        o1 = asyncio.run(run_benchmark(manifest, s1, poll_vram=False))
        o2 = asyncio.run(run_benchmark(manifest, s2, poll_vram=False))
        rows1 = s1.get_item_rows(o1.run_id)
        rows2 = s2.get_item_rows(o2.run_id)
        assert len(rows1) == len(rows2) == 9

        for a, b in zip(rows1, rows2, strict=True):
            assert a["task_name"] == b["task_name"]
            assert a["item_id"] == b["item_id"]
            assert a["passed"] == b["passed"]
            assert a["score"] == b["score"]
            assert a["output"] == b["output"]
            assert a["diagnostics"].get("perplexity") == b["diagnostics"].get("perplexity")
            assert a["ttft_ms"] is not None and a["total_ms"] is not None
            assert 0.0 < a["ttft_ms"] <= a["total_ms"]
            if a["task_name"] != "perplexity":
                assert a["gen_tok_s"] is not None and a["gen_tok_s"] > 0.0

        mr1 = s1.get_model_runs(o1.run_id)[0]
        assert mr1["peak_ram_mb"] is not None and mr1["peak_ram_mb"] > 0.0
