"""Tests [CRITIC] de la boucle 15 : intégration Suite A contre tous les profils mock_server."""

from __future__ import annotations

import asyncio

from llamabench.runner import LlamaServerRunner
from llamabench.tasks.math_reasoning import MathReasoningTask
from llamabench.types import BackendType, ModelConfig, RuntimeConfig, SamplingParams, TaskSelection


def test_math_suite_profile_ranking() -> None:
    async def run() -> None:
        task = MathReasoningTask()
        sel = TaskSelection(name="math_reasoning")
        items, _ = task.load_items(sel)
        scores: dict[str, float] = {}
        for profile in ("q4_fast", "q6_balanced", "q8_accurate", "lora_coder"):
            model = ModelConfig(
                id=profile,
                model_path=f"mock://{profile}.gguf",
                backend=BackendType.MOCK,
                mock_profile=profile,
                mock_args=("--token-delay-scale", "0.2"),
                sampling=SamplingParams(temperature=0.0, seed=42, max_tokens=256),
                runtime=RuntimeConfig(startup_timeout_s=5.0, warmup_requests=0),
            )
            async with LlamaServerRunner(model, poll_vram=False) as runner:
                passed = 0
                for item in items:
                    ev = await task.evaluate_item(runner, item, sampling=model.sampling, selection=sel)
                    if ev.passed:
                        passed += 1
                scores[profile] = passed / len(items)
        assert scores["q8_accurate"] == 1.0
        assert scores["lora_coder"] > scores["q6_balanced"] > scores["q4_fast"]

    asyncio.run(run())
