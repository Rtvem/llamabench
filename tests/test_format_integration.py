"""Tests [CRITIC] de la boucle 27 : intégration Suite D et détection strict vs markdown."""

from __future__ import annotations

import asyncio

from llamabench.runner import LlamaServerRunner
from llamabench.tasks.format_compliance import FormatComplianceTask
from llamabench.types import BackendType, ModelConfig, RuntimeConfig, SamplingParams, TaskSelection


def test_format_suite_strict_mode_detects_markdown_fences() -> None:
    async def run() -> None:
        task = FormatComplianceTask()
        sel_strict = TaskSelection(name="format_compliance", strict_format=True)
        sel_lenient = TaskSelection(name="format_compliance", strict_format=False)
        items, _ = task.load_items(sel_strict)

        scores: dict[str, float] = {}
        for profile in ("q4_fast", "q6_balanced", "q8_accurate", "lora_coder"):
            model = ModelConfig(
                id=profile,
                model_path=f"mock://{profile}.gguf",
                backend=BackendType.MOCK,
                mock_profile=profile,
                mock_args=("--token-delay-scale", "0.1"),
                runtime=RuntimeConfig(startup_timeout_s=5.0, warmup_requests=0),
            )
            async with LlamaServerRunner(model, poll_vram=False) as runner:
                passed = 0
                wrapped_hits = 0
                for item in items:
                    ev = await task.evaluate_item(runner, item, sampling=SamplingParams(), selection=sel_strict)
                    if ev.passed:
                        passed += 1
                    if ev.diagnostics.get("wrapped_in_markdown"):
                        wrapped_hits += 1
                scores[profile] = passed / len(items)
                if profile == "q6_balanced":
                    assert wrapped_hits == 2
                    # Vérifie que le mode non strict accepte les 2 réponses markdown de q6_balanced.
                    ev_len = await task.evaluate_item(runner, items[1], sampling=SamplingParams(), selection=sel_lenient)
                    assert ev_len.passed

        assert scores["q8_accurate"] == 1.0
        assert scores["lora_coder"] > scores["q6_balanced"] > scores["q4_fast"]

    asyncio.run(run())
