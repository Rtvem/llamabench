"""Tests [CRITIC] de la boucle 20 : intégration Suite B contre tous les profils mock_server."""

from __future__ import annotations

import asyncio

from llamabench.runner import LlamaServerRunner
from llamabench.tasks.code_gen import CodeGenTask
from llamabench.types import BackendType, ModelConfig, RuntimeConfig, SamplingParams, TaskSelection


def test_code_gen_suite_profile_ranking() -> None:
    async def run() -> None:
        task = CodeGenTask()
        sel = TaskSelection(name="code_gen")
        items, _ = task.load_items(sel)
        scores: dict[str, float] = {}
        for profile in ("q4_fast", "q6_balanced", "q8_accurate", "lora_coder"):
            model = ModelConfig(
                id=profile,
                model_path=f"mock://{profile}.gguf",
                backend=BackendType.MOCK,
                mock_profile=profile,
                mock_args=("--token-delay-scale", "0.1"),
                sampling=SamplingParams(temperature=0.0, seed=42, max_tokens=512),
                runtime=RuntimeConfig(startup_timeout_s=5.0, warmup_requests=0),
            )
            async with LlamaServerRunner(model, poll_vram=False) as runner:
                passed = 0
                for item in items:
                    ev = await task.evaluate_item(runner, item, sampling=model.sampling, selection=sel)
                    if ev.passed:
                        passed += 1
                scores[profile] = passed / len(items)
        assert scores["lora_coder"] == 1.0
        assert scores["lora_coder"] >= scores["q8_accurate"] > scores["q6_balanced"] > scores["q4_fast"]

    asyncio.run(run())
