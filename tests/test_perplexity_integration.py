"""Tests [CRITIC] de la boucle 24 : intégration Suite C et injection --bad-logprobs."""

from __future__ import annotations

import asyncio

import pytest

from llamabench.runner import LlamaServerRunner
from llamabench.tasks.perplexity import PerplexityTask
from llamabench.types import (
    BackendType,
    ErrorCategory,
    ItemStatus,
    ModelConfig,
    RuntimeConfig,
    SamplingParams,
    TaskSelection,
)


def test_perplexity_ranking_across_profiles() -> None:
    async def run() -> None:
        task = PerplexityTask()
        sel = TaskSelection(name="perplexity", max_items=4)
        items, _ = task.load_items(sel)
        ppls: dict[str, float] = {}
        for profile in ("q4_fast", "q6_balanced", "q8_accurate"):
            model = ModelConfig(
                id=profile,
                model_path=f"mock://{profile}.gguf",
                backend=BackendType.MOCK,
                mock_profile=profile,
                runtime=RuntimeConfig(startup_timeout_s=5.0, warmup_requests=0),
            )
            async with LlamaServerRunner(model, poll_vram=False) as runner:
                vals: list[float] = []
                for item in items:
                    ev = await task.evaluate_item(runner, item, sampling=SamplingParams(), selection=sel)
                    assert ev.passed and ev.status == ItemStatus.COMPLETED
                    vals.append(float(ev.diagnostics["perplexity"]))
                ppls[profile] = sum(vals) / len(vals)
        assert ppls["q8_accurate"] < ppls["q6_balanced"] < ppls["q4_fast"]

    asyncio.run(run())


@pytest.mark.parametrize("bad_mode", ["nan", "positive", "missing", "truncated"])
def test_perplexity_rejects_bad_logprobs_chaos(bad_mode: str) -> None:
    async def run() -> None:
        task = PerplexityTask()
        sel = TaskSelection(name="perplexity", max_items=1)
        items, _ = task.load_items(sel)
        model = ModelConfig(
            id=f"bad-{bad_mode}",
            model_path="mock://bad.gguf",
            backend=BackendType.MOCK,
            mock_args=("--bad-logprobs", bad_mode),
            runtime=RuntimeConfig(startup_timeout_s=5.0, warmup_requests=0),
        )
        async with LlamaServerRunner(model, poll_vram=False) as runner:
            ev = await task.evaluate_item(runner, items[0], sampling=SamplingParams(), selection=sel)
            assert not ev.passed
            assert ev.status == ItemStatus.ERROR
            assert ev.error_category == ErrorCategory.BAD_LOGPROBS

    asyncio.run(run())
