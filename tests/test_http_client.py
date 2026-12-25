"""Tests [CRITIC] de la boucle 6 : HTTP/SSE fragmenté, UTF-8 coupé, timeouts, OOM et 502/204."""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable

import pytest

from llamabench.http_client import (
    HttpClientError,
    HttpResponseTooLargeError,
    HttpTimeoutError,
    http_post_sse,
    http_request,
)

HandlerFn = Callable[[asyncio.StreamReader, asyncio.StreamWriter], Awaitable[None]]


async def _run_with_server(handler: HandlerFn, coro_fn: Callable[[int], Awaitable[None]]) -> None:
    server = await asyncio.start_server(handler, "127.0.0.1", 0)
    port = int(server.sockets[0].getsockname()[1])
    try:
        await coro_fn(port)
    finally:
        server.close()
        await server.wait_closed()


def test_sse_split_utf8_and_crlf() -> None:
    async def handler(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        await reader.readuntil(b"\r\n\r\n")
        ev1 = 'data: {"choices":[{"delta":{"content":"éà"}}]}\r\n\r\n'.encode()
        ev2 = 'data: {"choices":[{"delta":{"content":"π"},"finish_reason":"stop"}]}\r\n\r\n'.encode()
        ev3 = b"data: [DONE]\r\n\r\n"
        payload = ev1 + ev2 + ev3
        writer.write(b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\n")
        await writer.drain()
        # Coupe délibérément au milieu des octets UTF-8 multi-octets.
        for i in range(0, len(payload), 1):
            writer.write(payload[i : i + 1])
            if i % 7 == 0:
                await writer.drain()
                await asyncio.sleep(0.002)
        await writer.drain()
        writer.close()
        await writer.wait_closed()

    async def check(port: int) -> None:
        res = await http_post_sse("127.0.0.1", port, "/v1/chat/completions", {"stream": True})
        assert res.status == 200
        assert res.done_received is True
        assert res.truncated is False
        assert res.ttft_ms is not None and res.ttft_ms >= 0.0
        assert res.total_ms >= res.ttft_ms
        joined = "".join(ev["choices"][0]["delta"]["content"] for ev in res.events)
        assert joined == "éàπ"

    asyncio.run(_run_with_server(handler, check))


def test_sse_idle_timeout_and_truncation() -> None:
    async def stall_handler(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        await reader.readuntil(b"\r\n\r\n")
        writer.write(b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n\r\n")
        writer.write(b'data: {"choices":[{"delta":{"content":"hi"}}]}\n\n')
        await writer.drain()
        await asyncio.sleep(1.5)
        writer.close()
        await writer.wait_closed()

    async def check_stall(port: int) -> None:
        with pytest.raises(HttpTimeoutError):
            await http_post_sse("127.0.0.1", port, "/v1/chat", {}, timeout_s=2.0, idle_timeout_s=0.15)

    asyncio.run(_run_with_server(stall_handler, check_stall))

    async def trunc_handler(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        await reader.readuntil(b"\r\n\r\n")
        writer.write(b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n\r\n")
        writer.write(b'data: {"choices":[{"delta":{"content":"part"}}]}\n\n')
        await writer.drain()
        writer.close()
        await writer.wait_closed()

    async def check_trunc(port: int) -> None:
        res = await http_post_sse("127.0.0.1", port, "/v1/chat", {})
        assert res.truncated is True
        assert res.done_received is False

    asyncio.run(_run_with_server(trunc_handler, check_trunc))


def test_http_chunked_204_502_and_memory_cap() -> None:
    async def chunked_handler(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        req = await reader.readuntil(b"\r\n\r\n")
        if b"GET /204" in req:
            writer.write(b"HTTP/1.1 204 No Content\r\n\r\n")
        elif b"GET /502" in req:
            body = b"bad gateway"
            writer.write(f"HTTP/1.1 502 Bad Gateway\r\nContent-Length: {len(body)}\r\n\r\n".encode() + body)
        elif b"GET /big" in req:
            body = b"x" * 20000
            writer.write(f"HTTP/1.1 200 OK\r\nContent-Length: {len(body)}\r\n\r\n".encode() + body)
        else:
            writer.write(b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n5\r\nhello\r\n6\r\n world\r\n0\r\n\r\n")
        await writer.drain()
        writer.close()
        await writer.wait_closed()

    async def check(port: int) -> None:
        r204 = await http_request("127.0.0.1", port, "GET", "/204")
        assert r204.status == 204 and r204.body == b""
        r502 = await http_request("127.0.0.1", port, "GET", "/502")
        assert r502.status == 502 and r502.body == b"bad gateway"
        rc = await http_request("127.0.0.1", port, "GET", "/chunked")
        assert rc.body == b"hello world"
        with pytest.raises(HttpResponseTooLargeError):
            await http_request("127.0.0.1", port, "GET", "/big", max_response_bytes=1024)
        with pytest.raises(HttpClientError, match="CRLF"):
            await http_request("127.0.0.1", port, "GET", "/ok\r\nInjected: 1")

    asyncio.run(_run_with_server(chunked_handler, check))
