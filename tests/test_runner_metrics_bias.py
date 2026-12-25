"""Tests [CRITIC] de la boucle 11 : exclusion cold-start, garde division par 0, parsing timings llama-cli."""

from __future__ import annotations

import asyncio

import pytest

from llamabench.runner import (
    LlamaServerRunner,
    parse_llama_cli_stderr_timings,
    parse_llama_timings_dict,
)
from llamabench.types import BackendType, ModelConfig, RuntimeConfig


def test_cold_start_warmup_excluded_from_measured_ttft() -> None:
    async def run() -> None:
        model = ModelConfig(
            id="cold",
            model_path="mock://cold.gguf",
            backend=BackendType.MOCK,
            mock_profile="q4_fast",
            mock_args=("--cold-start-extra-ms", "450"),
            runtime=RuntimeConfig(startup_timeout_s=5.0, request_timeout_s=5.0, warmup_requests=1),
        )
        async with LlamaServerRunner(model, poll_vram=False) as runner:
            warm_durations = await runner.warmup()
            assert len(warm_durations) == 1
            assert warm_durations[0] >= 400.0
            measured = await runner.chat_complete("Compute 3x-7=2x+5", item_id="math-03", stream=True)
            assert measured.timings.ttft_ms is not None
            assert measured.timings.ttft_ms < 250.0
            assert measured.timings.total_ms is not None
            assert measured.timings.ttft_ms <= measured.timings.total_ms

    asyncio.run(run())


def test_timings_zero_ms_division_guard() -> None:
    out = parse_llama_timings_dict(
        {"prompt_n": 10, "prompt_ms": 0.0, "predicted_n": 5, "predicted_ms": 0.0}
    )
    assert out["prompt_tokens"] == 10
    assert out["completion_tokens"] == 5
    assert "prompt_tok_s" not in out
    assert "gen_tok_s" not in out


def test_parse_llama_cli_stderr_old_and_new_formats() -> None:
    old_fmt = """
llama_print_timings:        load time =     312.45 ms
llama_print_timings: prompt eval time =     100.00 ms /    20 tokens (    5.00 ms per token,   200.00 tokens per second)
llama_print_timings:        eval time =     500.00 ms /    25 runs   (   20.00 ms per token,    50.00 tokens per second)
llama_print_timings:       total time =     610.00 ms /    45 tokens
"""
    t1 = parse_llama_cli_stderr_timings(old_fmt)
    assert t1.prompt_tokens == 20
    assert t1.prompt_tok_s == pytest.approx(200.0)
    assert t1.completion_tokens == 25
    assert t1.gen_tok_s == pytest.approx(50.0)
    assert t1.total_ms == pytest.approx(610.0)

    new_fmt = """
common_perf_print: prompt eval time =      50.00 ms /    10 tokens
common_perf_print:        eval time =     250.00 ms /    10 tokens
common_perf_print:       total time =     300.00 ms
"""
    t2 = parse_llama_cli_stderr_timings(new_fmt)
    assert t2.prompt_tok_s == pytest.approx(200.0)
    assert t2.gen_tok_s == pytest.approx(40.0)
    assert t2.total_ms == pytest.approx(300.0)
