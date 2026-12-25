"""Tests [CRITIC] de la boucle 1 : types stricts, immutabilité, gardes NaN/Inf/bool."""

from __future__ import annotations

import dataclasses
import json
import math

import pytest

from llamabench.types import (
    BackendType,
    CompletionResponse,
    ErrorCategory,
    EvaluationResult,
    ItemStatus,
    LoraAdapter,
    ModelConfig,
    ResourceSnapshot,
    RuntimeConfig,
    SamplingParams,
    TaskSelection,
    TimingMetrics,
    ensure_finite_float,
    ensure_strict_int,
    sanitize_json_value,
)


def test_sampling_params_rejects_bool_and_non_finite() -> None:
    with pytest.raises(ValueError, match="bool"):
        SamplingParams(temperature=True)
    with pytest.raises(ValueError, match="fini"):
        SamplingParams(temperature=math.nan)
    with pytest.raises(ValueError, match="fini"):
        SamplingParams(top_p=math.inf)
    with pytest.raises(ValueError, match="top_p"):
        SamplingParams(top_p=0.0)
    with pytest.raises(ValueError, match="top_p"):
        SamplingParams(top_p=1.01)
    with pytest.raises(ValueError, match="temperature"):
        SamplingParams(temperature=-0.01)
    with pytest.raises(ValueError, match="entier strict"):
        SamplingParams(seed=True)
    with pytest.raises(ValueError, match="entier strict"):
        SamplingParams(max_tokens=16.0)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="max_tokens"):
        SamplingParams(max_tokens=0)


def test_frozen_immutability() -> None:
    sampling = SamplingParams(temperature=0.2, stop=("END",))
    with pytest.raises(dataclasses.FrozenInstanceError):
        sampling.temperature = 0.5  # type: ignore[misc]
    model = ModelConfig(id="m1", model_path="/tmp/m.gguf", backend=BackendType.MOCK)
    with pytest.raises(dataclasses.FrozenInstanceError):
        model.id = "m2"  # type: ignore[misc]


def test_lora_and_runtime_guards() -> None:
    with pytest.raises(ValueError, match="LoRA"):
        LoraAdapter(path="/tmp/bad\n.gguf")
    with pytest.raises(ValueError, match="scale"):
        LoraAdapter(path="/tmp/a.gguf", scale=0.0)
    with pytest.raises(ValueError, match="perplexity_stride"):
        RuntimeConfig(perplexity_window=64, perplexity_stride=128)
    with pytest.raises(ValueError, match="host"):
        RuntimeConfig(host="127.0.0.1 --evil")
    with pytest.raises(ValueError, match="port"):
        RuntimeConfig(port=True)
    with pytest.raises(ValueError, match="TaskSelection"):
        TaskSelection(name="")


def test_timing_metrics_and_json_sanitization() -> None:
    with pytest.raises(ValueError, match="fini"):
        TimingMetrics(ttft_ms=math.nan)
    with pytest.raises(ValueError, match=">= 0"):
        TimingMetrics(gen_tok_s=-1.0)
    tm = TimingMetrics(
        ttft_ms=12.5,
        total_ms=50.0,
        prompt_tokens=10,
        completion_tokens=20,
        inter_token_latencies_ms=(1.0, math.nan, math.inf, -2.0, 3.0),
    )
    assert tm.inter_token_latencies_ms == (1.0, 3.0)

    payload = sanitize_json_value(
        {
            "nan": math.nan,
            "inf": math.inf,
            "enum": ErrorCategory.TIMEOUT,
            "nested": (1, math.nan, {"ok": True}),
        }
    )
    encoded = json.dumps(payload, allow_nan=False)
    decoded = json.loads(encoded)
    assert decoded["nan"] is None
    assert decoded["inf"] is None
    assert decoded["enum"] == "timeout"
    assert decoded["nested"] == [1, None, {"ok": True}]


def test_evaluation_result_and_helpers() -> None:
    with pytest.raises(ValueError, match="score"):
        EvaluationResult(
            item_id="1",
            task_name="math",
            prompt="p",
            expected="2",
            output="2",
            passed=True,
            score=1.2,
        )
    res = EvaluationResult(
        item_id="1",
        task_name="math",
        prompt="p",
        expected="2",
        output="2",
        passed=True,
        score=1.0,
        status=ItemStatus.COMPLETED,
    )
    assert res.to_dict()["status"] == "completed"
    assert ensure_finite_float(None, "x") is None
    assert ensure_strict_int(5, "n", min_value=1, max_value=10) == 5
    snap = ResourceSnapshot(peak_ram_mb=128.0, peak_vram_mb=None, ram_source="proc", vram_source="none", samples=3)
    assert snap.to_dict()["peak_vram_mb"] is None
    resp = CompletionResponse(text="hi", timings=tm_sample())
    assert resp.to_dict()["http_status"] == 200


def tm_sample() -> TimingMetrics:
    return TimingMetrics(ttft_ms=10.0, total_ms=20.0, prompt_tokens=4, completion_tokens=5, gen_tok_s=250.0)
