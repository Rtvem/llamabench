"""Tests [CRITIC] des boucles 41 et 43 : zéro CDN, XSS global, DOM-XSS JS et stress 8 modèles x 50 items."""

from __future__ import annotations

import time
from typing import Any

from llamabench.report import generate_html_report, verify_report_html


def _xss_analytics() -> dict[str, Any]:
    evil = '<script>alert("xss")</script><img src=x onerror="evil()">'
    return {
        "run": {
            "run_id": "xss-run",
            "name": f"Bench {evil}",
            "status": "completed",
            "config_fingerprint": "a" * 64,
            "created_at": 1735000000.0,
        },
        "env": {"python_version": "3.12", "platform": "linux", "cpu_count": 4, "psutil_available": False, "nvidia_smi_available": False},
        "tasks": ["math_reasoning"],
        "total_records": 2,
        "models": [
            {
                "model_id": f"m-{evil}",
                "quantization": "Q4",
                "model_path": f"mock://{evil}.gguf",
                "status": "completed",
                "composite_score": 0.5,
                "peak_ram_mb": 420.0,
                "peak_vram_mb": None,
                "error_items": 0,
                "restart_count": 0,
                "ttft_stats": {"count": 1, "min": 10.0, "p25": 10.0, "p50": 10.0, "p75": 10.0, "p95": 10.0, "max": 10.0},
                "latency_stats": {"count": 1, "min": 20.0, "p25": 20.0, "p50": 20.0, "p75": 20.0, "p95": 20.0, "max": 20.0},
                "gen_tok_s_stats": {"count": 1, "p50": 55.0},
                "prompt_tok_s_stats": {"count": 1, "p50": 200.0},
                "ttft_samples": [10.0],
                "latency_samples": [20.0],
                "tasks": {"math_reasoning": {"mean_score": 0.5}},
            }
        ],
        "failed_questions": [
            {
                "task_name": "math_reasoning",
                "item_id": "m1",
                "prompt": f"Solve {evil}",
                "expected": "42",
                "models": {
                    f"m-{evil}": {
                        "output": f"ans={evil}",
                        "passed": False,
                        "score": 0.0,
                        "status": "completed",
                        "error_category": "none",
                        "error_message": evil,
                        "ttft_ms": 10.0,
                        "total_ms": 20.0,
                        "diagnostics": {"mismatch_reason": evil},
                    }
                },
            }
        ],
    }


def test_report_blocks_xss_zero_cdn_and_no_innerhtml() -> None:
    html_text = generate_html_report(_xss_analytics())
    issues = verify_report_html(html_text)
    assert issues == [], f"Problèmes rapport HTML: {issues}"
    assert "innerHTML" not in html_text
    assert "<script>alert" not in html_text
    assert "N/A" in html_text  # VRAM absente proprement affichée N/A


def test_report_stress_8_models_50_items_under_1s() -> None:
    models = []
    failed = []
    for m in range(8):
        models.append(
            {
                "model_id": f"model-{m}",
                "quantization": f"Q{m}",
                "model_path": f"mock://m{m}.gguf",
                "status": "completed",
                "composite_score": 0.4 + m * 0.07,
                "peak_ram_mb": 400.0 + m * 50.0,
                "peak_vram_mb": None,
                "error_items": 0,
                "restart_count": 0,
                "ttft_stats": {"count": 50, "min": 8.0, "p25": 15.0, "p50": 22.0 + m, "p75": 35.0, "p95": 55.0, "max": 80.0},
                "latency_stats": {"count": 50, "min": 20.0, "p25": 40.0, "p50": 60.0 + m * 3, "p75": 90.0, "p95": 130.0, "max": 180.0},
                "gen_tok_s_stats": {"count": 50, "p50": 120.0 - m * 8.0},
                "prompt_tok_s_stats": {"count": 50, "p50": 400.0},
                "ttft_samples": [15.0 + (i % 30) for i in range(50)],
                "latency_samples": [50.0 + (i % 60) for i in range(50)],
                "tasks": {"math_reasoning": {"mean_score": 0.4 + m * 0.07}},
            }
        )
    for q in range(50):
        failed.append(
            {
                "task_name": "math_reasoning",
                "item_id": f"q-{q:02d}",
                "prompt": f"Question {q}",
                "expected": "42",
                "models": {
                    "model-0": {
                        "output": "41",
                        "passed": False,
                        "score": 0.0,
                        "status": "completed",
                        "error_category": "none",
                        "error_message": "",
                        "ttft_ms": 15.0,
                        "total_ms": 30.0,
                        "diagnostics": {"mismatch_reason": "exact_value_mismatch"},
                    }
                },
            }
        )
    analytics: dict[str, Any] = {
        "run": {"run_id": "stress", "name": "stress", "status": "completed", "config_fingerprint": "b" * 64, "created_at": 1735000000.0},
        "env": {"python_version": "3.12", "platform": "linux", "cpu_count": 4},
        "tasks": ["math_reasoning"],
        "models": models,
        "failed_questions": failed,
        "total_records": 400,
    }
    t0 = time.monotonic()
    html_text = generate_html_report(analytics)
    elapsed = time.monotonic() - t0
    assert elapsed < 1.0, f"Génération trop lente: {elapsed:.2f}s"
    assert verify_report_html(html_text) == []
