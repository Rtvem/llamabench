"""Tests [CRITIC] des boucles 8-9 : mock server OpenAI/llama.cpp et injection de pannes."""

from __future__ import annotations

import asyncio
import json

from llamabench.http_client import http_post_sse, http_request
from llamabench.runner import LlamaServerRunner
from llamabench.types import (
    BackendType,
    ErrorCategory,
    ItemStatus,
    ModelConfig,
    RuntimeConfig,
    SamplingParams,
)


def _mock_model(model_id: str = "m", profile: str = "q6_balanced", *mock_args: str, timeout_s: float = 5.0, idle_s: float = 2.0) -> ModelConfig:
    return ModelConfig(
        id=model_id,
        model_path="mock://test.gguf",
        backend=BackendType.MOCK,
        mock_profile=profile,
        mock_args=mock_args,
        sampling=SamplingParams(temperature=0.0, seed=42, max_tokens=256),
        runtime=RuntimeConfig(
            startup_timeout_s=timeout_s,
            request_timeout_s=timeout_s,
            stream_idle_timeout_s=idle_s,
            shutdown_timeout_s=2.0,
            warmup_requests=0,
            max_retries=0,
        ),
    )


def test_mock_server_endpoints_and_streaming() -> None:
    async def run() -> None:
        async with LlamaServerRunner(_mock_model("m1", "q8_accurate"), poll_vram=False) as runner:
            models = await http_request(runner.host, runner.port, "GET", "/v1/models")
            assert models.status == 200
            data = json.loads(models.body)
            assert data["data"][0]["id"] == "q8_accurate"

            resp = await runner.chat_complete(
                "Compute 17 * 23 + 14. Put your final answer inside \\boxed{}.",
                item_id="math-01",
                stream=True,
            )
            assert resp.status == ItemStatus.COMPLETED
            assert "\\boxed{405}" in resp.text
            assert resp.timings.ttft_ms is not None and resp.timings.ttft_ms > 0
            assert resp.timings.total_ms is not None and resp.timings.total_ms >= resp.timings.ttft_ms
            assert resp.timings.gen_tok_s is not None and resp.timings.gen_tok_s > 0

            # Test max_tokens & stop
            r_stop = await runner.chat_complete(
                "Compute 17 * 23 + 14.",
                item_id="math-01",
                sampling=SamplingParams(max_tokens=4, stop=("then",)),
                stream=False,
            )
            assert "then" not in r_stop.text

            # Concurrent requests
            results = await asyncio.gather(
                runner.chat_complete("p1", item_id="math-03", stream=True),
                runner.chat_complete("p2", item_id="math-04", stream=True),
                runner.chat_complete("p3", item_id="math-05", stream=True),
            )
            assert all(r.status == ItemStatus.COMPLETED for r in results)

            # Logprobs both OpenAI and native
            lp_oa = await runner.completion_logprobs("hello world benchmark test")
            assert lp_oa.status == ItemStatus.COMPLETED
            assert len(lp_oa.tokens) == len(lp_oa.token_logprobs) and len(lp_oa.tokens) >= 2
            lp_nat = await runner.completion_logprobs("hello world benchmark test", use_native_endpoint=True)
            assert lp_nat.status == ItemStatus.COMPLETED
            assert len(lp_nat.tokens) >= 2

    asyncio.run(run())


def test_mock_server_fault_injections() -> None:
    async def run() -> None:
        # 503 x2 puis 200
        async with LlamaServerRunner(_mock_model("h503", "q4_fast", "--health-503-count", "2"), poll_vram=False) as runner:
            assert runner.is_running

        # SSE tronqué sans [DONE]
        async with LlamaServerRunner(_mock_model("trunc", "q6_balanced", "--truncate-sse"), poll_vram=False) as runner:
            r = await runner.chat_complete("Compute 17 * 23 + 14.", item_id="math-01", stream=True)
            assert r.status == ItemStatus.TRUNCATED
            assert r.error_category == ErrorCategory.STREAM_TRUNCATED
            assert r.truncated is True

        # Stall mid-stream -> idle timeout
        async with LlamaServerRunner(
            _mock_model("stall", "q6_balanced", "--stall-after-tokens", "2", "--stall-ms", "1500", idle_s=0.2),
            poll_vram=False,
        ) as runner:
            r = await runner.chat_complete("Compute 17 * 23 + 14.", item_id="math-01", stream=True)
            assert r.status == ItemStatus.TIMEOUT
            assert r.error_category == ErrorCategory.TIMEOUT

        # JSON malformé
        async with LlamaServerRunner(_mock_model("mal", "q6_balanced", "--malformed-json"), poll_vram=False) as runner:
            r = await runner.chat_complete("hi", stream=False)
            assert r.status == ItemStatus.ERROR
            assert r.error_category == ErrorCategory.MALFORMED_RESPONSE

        # Code HTTP 500 injecté
        async with LlamaServerRunner(_mock_model("e500", "q6_balanced", "--http-error-code", "500"), poll_vram=False) as runner:
            sse = await http_post_sse(runner.host, runner.port, "/v1/chat/completions", {"messages": []})
            assert sse.status == 500

        # Crash brutal après 2 requêtes
        async with LlamaServerRunner(_mock_model("crash", "q6_balanced", "--fail-after-n", "2"), poll_vram=False) as runner:
            r1 = await runner.chat_complete("hi", item_id="math-03")
            assert r1.status == ItemStatus.COMPLETED
            r2 = await runner.chat_complete("hi", item_id="math-03")
            assert r2.status == ItemStatus.ERROR
            assert r2.error_category in (ErrorCategory.SERVER_CRASH, ErrorCategory.CONNECTION_ERROR)

    asyncio.run(run())
