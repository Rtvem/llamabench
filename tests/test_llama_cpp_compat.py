"""Tests [CRITIC] de la boucle 48 : compatibilité multi-versions llama.cpp (server, cli, /health, /completion)."""

from __future__ import annotations

import asyncio
import json
from collections.abc import Awaitable, Callable

import pytest

from llamabench.config import build_llama_cli_cmd, build_llama_server_cmd
from llamabench.runner import LlamaServerRunner, parse_llama_cli_stderr_timings
from llamabench.types import BackendType, LoraAdapter, ModelConfig, RuntimeConfig, SamplingParams


async def _serve_custom(
    handler: Callable[[asyncio.StreamReader, asyncio.StreamWriter], Awaitable[None]],
    coro_fn: Callable[[int], Awaitable[None]],
) -> None:
    srv = await asyncio.start_server(handler, "127.0.0.1", 0)
    port = int(srv.sockets[0].getsockname()[1])
    try:
        await coro_fn(port)
    finally:
        srv.close()
        await srv.wait_closed()


def test_command_builders_multi_lora_and_flags() -> None:
    model = ModelConfig(
        id="real",
        model_path="/models/base-Q6_K.gguf",
        backend=BackendType.LLAMA_SERVER,
        binary_path="/opt/llama/llama-server",
        loras=(LoraAdapter("/loras/a.gguf", 1.0), LoraAdapter("/loras/b.gguf", 0.65)),
        llama_flags=("--flash-attn", "--parallel", "2"),
        sampling=SamplingParams(temperature=0.1, top_p=0.9, top_k=40, seed=7, max_tokens=256),
        runtime=RuntimeConfig(ctx_size=8192, n_gpu_layers=-1, threads=12),
    )
    scmd = build_llama_server_cmd(model, host="127.0.0.1", port=9000)
    assert scmd[:7] == ["/opt/llama/llama-server", "--model", "/models/base-Q6_K.gguf", "--host", "127.0.0.1", "--port", "9000"]
    assert scmd[scmd.index("--lora") : scmd.index("--lora") + 2] == ["--lora", "/loras/a.gguf"]
    assert scmd[scmd.index("--lora-scaled") : scmd.index("--lora-scaled") + 3] == ["--lora-scaled", "/loras/b.gguf", "0.65"]

    ccmd = build_llama_cli_cmd(model, "test prompt", binary="llama-cli")
    assert "--top-k" in ccmd and "40" in ccmd
    assert "--no-display-prompt" in ccmd


def test_health_variants_and_404_fallback_to_v1_models() -> None:
    calls = {"health": 0}

    async def handler(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        req = (await reader.readuntil(b"\r\n\r\n")).decode("latin-1")
        if "GET /health" in req:
            calls["health"] += 1
            if calls["health"] == 1:
                body = json.dumps({"status": "loading model"}).encode()
                writer.write(f"HTTP/1.1 503 Service Unavailable\r\nContent-Length: {len(body)}\r\n\r\n".encode() + body)
            elif calls["health"] == 2:
                body = json.dumps({"status": "no slot available"}).encode()
                writer.write(f"HTTP/1.1 200 OK\r\nContent-Length: {len(body)}\r\n\r\n".encode() + body)
            else:
                writer.write(b"HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\n\r\n")
        elif "GET /v1/models" in req:
            body = json.dumps({"data": [{"id": "legacy"}]}).encode()
            writer.write(f"HTTP/1.1 200 OK\r\nContent-Length: {len(body)}\r\n\r\n".encode() + body)
        await writer.drain()
        writer.close()
        await writer.wait_closed()

    async def check(port: int) -> None:
        m = ModelConfig(
            id="compat",
            model_path="/m.gguf",
            runtime=RuntimeConfig(port=port, startup_timeout_s=2.0, health_poll_interval_s=0.05),
        )
        runner = LlamaServerRunner(m, poll_vram=False)
        await runner._wait_healthy(2.0)
        assert calls["health"] >= 3

    asyncio.run(_serve_custom(handler, check))


def test_native_completion_logprobs_and_cli_timings_variants() -> None:
    async def run() -> None:
        m = ModelConfig(
            id="nat",
            model_path="mock://n.gguf",
            backend=BackendType.MOCK,
            mock_profile="q8_accurate",
            runtime=RuntimeConfig(startup_timeout_s=5.0, warmup_requests=0),
        )
        async with LlamaServerRunner(m, poll_vram=False) as runner:
            resp = await runner.completion_logprobs("hello world llama cpp", use_native_endpoint=True)
            assert len(resp.tokens) >= 2 and len(resp.token_logprobs) == len(resp.tokens)
            assert resp.token_logprobs[1] is not None and resp.token_logprobs[1] <= 0.0

    asyncio.run(run())

    t = parse_llama_cli_stderr_timings("prompt eval time = 40.0 ms / 8 tokens\neval time = 200.0 ms / 10 tokens\n")
    assert t.prompt_tok_s == pytest.approx(200.0)
    assert t.gen_tok_s == pytest.approx(50.0)
