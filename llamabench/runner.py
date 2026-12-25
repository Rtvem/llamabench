"""Pilotage anti-zombie des processus ``llama-server`` / ``llama-cli`` / mock server."""

from __future__ import annotations

import asyncio
import atexit
import collections
import contextlib
import errno
import json
import math
import os
import re
import signal
import socket
import sys
import threading
import time
from typing import Any

from llamabench.config import build_llama_cli_cmd, build_llama_server_cmd
from llamabench.http_client import (
    HttpClientError,
    HttpResponseTooLargeError,
    HttpTimeoutError,
    http_post_sse,
    http_request,
)
from llamabench.metrics import ResourceMonitor
from llamabench.types import (
    BackendType,
    CompletionResponse,
    ErrorCategory,
    ItemStatus,
    ModelConfig,
    ResourceSnapshot,
    SamplingParams,
    TimingMetrics,
)

# Registre global des groupes de processus actifs pour garantir 0 orphelin à l'arrêt.
_ACTIVE_PGIDS_LOCK = threading.Lock()
_ACTIVE_PGIDS: set[int] = set()
_ATEXIT_REGISTERED = False


def _kill_pgid_sync(pgid: int, sig: int) -> None:
    if pgid <= 0:
        return
    with contextlib.suppress(ProcessLookupError, PermissionError):
        os.killpg(pgid, sig)


def _emergency_cleanup_pgids() -> None:
    with _ACTIVE_PGIDS_LOCK:
        pgids = list(_ACTIVE_PGIDS)
        _ACTIVE_PGIDS.clear()
    for pgid in pgids:
        _kill_pgid_sync(pgid, signal.SIGTERM)
    if pgids:
        time.sleep(0.1)
    for pgid in pgids:
        _kill_pgid_sync(pgid, signal.SIGKILL)


def _register_pgid(pgid: int) -> None:
    global _ATEXIT_REGISTERED
    with _ACTIVE_PGIDS_LOCK:
        if not _ATEXIT_REGISTERED:
            atexit.register(_emergency_cleanup_pgids)
            _ATEXIT_REGISTERED = True
        _ACTIVE_PGIDS.add(pgid)


def _unregister_pgid(pgid: int) -> None:
    with _ACTIVE_PGIDS_LOCK:
        _ACTIVE_PGIDS.discard(pgid)


class RunnerStartupError(RuntimeError):
    """Échec de démarrage ou de readiness ``/health`` d'un serveur."""


def allocate_ephemeral_port(host: str = "127.0.0.1") -> int:
    """Alloue un port TCP libre localement."""
    family = socket.AF_INET6 if ":" in host else socket.AF_INET
    with socket.socket(family, socket.SOCK_STREAM) as sock:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind((host, 0))
        return int(sock.getsockname()[1])


def parse_llama_timings_dict(raw: dict[str, Any] | None, *, fallback_prompt_tok: int = 0, fallback_comp_tok: int = 0) -> dict[str, Any]:
    """Normalise le bloc ``timings`` renvoyé par ``llama-server`` avec gardes division par zéro."""
    if not isinstance(raw, dict):
        return {}
    prompt_n = raw.get("prompt_n", fallback_prompt_tok)
    prompt_ms = raw.get("prompt_ms")
    pred_n = raw.get("predicted_n", fallback_comp_tok)
    pred_ms = raw.get("predicted_ms")
    prompt_tps = raw.get("prompt_per_second")
    pred_tps = raw.get("predicted_per_second")

    out: dict[str, Any] = {}
    if isinstance(prompt_n, int) and not isinstance(prompt_n, bool) and prompt_n >= 0:
        out["prompt_tokens"] = prompt_n
    if isinstance(prompt_ms, (int, float)) and not isinstance(prompt_ms, bool) and math.isfinite(prompt_ms) and prompt_ms >= 0:
        out["prompt_eval_ms"] = float(prompt_ms)
    if isinstance(pred_n, int) and not isinstance(pred_n, bool) and pred_n >= 0:
        out["completion_tokens"] = pred_n
    if isinstance(pred_ms, (int, float)) and not isinstance(pred_ms, bool) and math.isfinite(pred_ms) and pred_ms >= 0:
        out["generation_ms"] = float(pred_ms)

    if isinstance(prompt_tps, (int, float)) and not isinstance(prompt_tps, bool) and math.isfinite(prompt_tps) and prompt_tps >= 0:
        out["prompt_tok_s"] = float(prompt_tps)
    elif "prompt_tokens" in out and out.get("prompt_eval_ms", 0.0) > 0.0:
        out["prompt_tok_s"] = out["prompt_tokens"] / (out["prompt_eval_ms"] / 1000.0)

    if isinstance(pred_tps, (int, float)) and not isinstance(pred_tps, bool) and math.isfinite(pred_tps) and pred_tps >= 0:
        out["gen_tok_s"] = float(pred_tps)
    elif "completion_tokens" in out and out.get("generation_ms", 0.0) > 0.0:
        out["gen_tok_s"] = out["completion_tokens"] / (out["generation_ms"] / 1000.0)
    return out


_CLI_PROMPT_RE = re.compile(
    r"prompt eval time\s*=\s*([0-9.]+)\s*ms\s*/\s*(\d+)\s*tokens.*?(?:([0-9.]+)\s*tokens per second)?",
    re.IGNORECASE,
)
_CLI_EVAL_RE = re.compile(
    r"(?<!prompt )eval time\s*=\s*([0-9.]+)\s*ms\s*/\s*(\d+)\s*(?:runs|tokens).*?(?:([0-9.]+)\s*tokens per second)?",
    re.IGNORECASE,
)
_CLI_TOTAL_RE = re.compile(r"total time\s*=\s*([0-9.]+)\s*ms", re.IGNORECASE)


def parse_llama_cli_stderr_timings(stderr_text: str) -> TimingMetrics:
    """Parse les timings stderr émis par ``llama-cli`` (anciens et nouveaux formats)."""
    prompt_ms: float | None = None
    prompt_tokens = 0
    prompt_tps: float | None = None
    gen_ms: float | None = None
    gen_tokens = 0
    gen_tps: float | None = None
    total_ms: float | None = None

    m_prompt = _CLI_PROMPT_RE.search(stderr_text)
    if m_prompt:
        prompt_ms = float(m_prompt.group(1))
        prompt_tokens = int(m_prompt.group(2))
        if m_prompt.group(3):
            prompt_tps = float(m_prompt.group(3))
        elif prompt_ms > 0.0:
            prompt_tps = prompt_tokens / (prompt_ms / 1000.0)

    m_eval = _CLI_EVAL_RE.search(stderr_text)
    if m_eval:
        gen_ms = float(m_eval.group(1))
        gen_tokens = int(m_eval.group(2))
        if m_eval.group(3):
            gen_tps = float(m_eval.group(3))
        elif gen_ms > 0.0:
            gen_tps = gen_tokens / (gen_ms / 1000.0)

    m_total = _CLI_TOTAL_RE.search(stderr_text)
    if m_total:
        total_ms = float(m_total.group(1))
    elif prompt_ms is not None or gen_ms is not None:
        total_ms = (prompt_ms or 0.0) + (gen_ms or 0.0)

    return TimingMetrics(
        ttft_ms=prompt_ms,
        total_ms=total_ms,
        prompt_eval_ms=prompt_ms,
        generation_ms=gen_ms,
        prompt_tokens=prompt_tokens,
        completion_tokens=gen_tokens,
        prompt_tok_s=prompt_tps,
        gen_tok_s=gen_tps,
        timing_source="llama_cli_stderr",
    )


class _BoundedLogDrain:
    """Draine en continu un pipe stdout/stderr dans un buffer circulaire borné anti-deadlock."""

    def __init__(self, max_lines: int = 200) -> None:
        self._lines: collections.deque[str] = collections.deque(maxlen=max_lines)
        self._task: asyncio.Task[None] | None = None

    async def _run(self, stream: asyncio.StreamReader) -> None:
        try:
            while True:
                line = await stream.readline()
                if not line:
                    break
                text = line.decode("utf-8", errors="replace").rstrip("\r\n")
                self._lines.append(text[:1000])
        except (asyncio.CancelledError, OSError, ValueError):
            pass

    def start(self, stream: asyncio.StreamReader | None) -> None:
        if stream is not None and self._task is None:
            self._task = asyncio.create_task(self._run(stream))

    async def stop(self) -> None:
        if self._task is not None:
            try:
                await asyncio.wait_for(self._task, timeout=1.0)
            except TimeoutError:
                self._task.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await self._task
            self._task = None

    def tail(self, n: int = 20) -> str:
        items = list(self._lines)[-n:]
        return "\n".join(items)


class LlamaServerRunner:
    """Gère le cycle de vie complet de ``llama-server`` ou ``llamabench.mock_server``."""

    def __init__(
        self,
        model: ModelConfig,
        *,
        poll_vram: bool = True,
        max_log_lines: int = 200,
    ) -> None:
        self.model = model
        self.host = model.runtime.host
        self.port: int = model.runtime.port or 0
        self._poll_vram = poll_vram
        self._proc: asyncio.subprocess.Process | None = None
        self._pgid: int | None = None
        self._stdout_drain = _BoundedLogDrain(max_lines=max_log_lines)
        self._stderr_drain = _BoundedLogDrain(max_lines=max_log_lines)
        self._monitor: ResourceMonitor | None = None
        self._last_snapshot = ResourceSnapshot()
        self.startup_ms: float | None = None
        self.warmup_ms: list[float] = []
        self.restart_count = 0
        self.last_command: list[str] = []

    @property
    def pid(self) -> int | None:
        return self._proc.pid if self._proc is not None else None

    @property
    def is_running(self) -> bool:
        return self._proc is not None and self._proc.returncode is None

    def stderr_tail(self, n: int = 20) -> str:
        return self._stderr_drain.tail(n)

    def stdout_tail(self, n: int = 20) -> str:
        return self._stdout_drain.tail(n)

    def resource_snapshot(self) -> ResourceSnapshot:
        if self._monitor is not None:
            return self._monitor.snapshot()
        return self._last_snapshot

    def _build_command(self, port: int) -> list[str]:
        if self.model.backend == BackendType.MOCK:
            cmd = [
                sys.executable,
                "-m",
                "llamabench.mock_server",
                "--host",
                self.host,
                "--port",
                str(port),
                "--profile",
                self.model.mock_profile,
                "--ctx-size",
                str(self.model.runtime.ctx_size),
                "--n-gpu-layers",
                str(self.model.runtime.n_gpu_layers),
            ]
            cmd.extend(self.model.mock_args)
            return cmd
        return build_llama_server_cmd(self.model, host=self.host, port=port)

    async def start(self) -> None:
        """Démarre le serveur, attend ``/health`` 200 et lance la sonde RAM/VRAM."""
        if self.is_running:
            return
        start_ns = time.monotonic_ns()
        attempts = 3 if self.model.runtime.port is None else 1
        last_exc: Exception | None = None

        for attempt in range(attempts):
            chosen_port = self.model.runtime.port or allocate_ephemeral_port(self.host)
            self.port = chosen_port
            cmd = self._build_command(chosen_port)
            self.last_command = list(cmd)
            env = dict(os.environ)
            # Préserve PYTHONPATH pour les sous-processus python mock_server.
            root_dir = str(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
            cur_pp = env.get("PYTHONPATH", "")
            if root_dir not in cur_pp.split(os.pathsep):
                env["PYTHONPATH"] = f"{root_dir}{os.pathsep}{cur_pp}" if cur_pp else root_dir
            try:
                self._proc = await asyncio.create_subprocess_exec(
                    *cmd,
                    stdout=asyncio.subprocess.PIPE,
                    stderr=asyncio.subprocess.PIPE,
                    start_new_session=True,
                    env=env,
                )
            except OSError as exc:
                last_exc = exc
                if exc.errno == errno.EADDRINUSE and attempt + 1 < attempts:
                    continue
                raise RunnerStartupError(f"Impossible de lancer {cmd[0]}: {exc}") from exc

            self._pgid = self._proc.pid
            _register_pgid(self._pgid)
            self._stdout_drain = _BoundedLogDrain()
            self._stderr_drain = _BoundedLogDrain()
            self._stdout_drain.start(self._proc.stdout)
            self._stderr_drain.start(self._proc.stderr)

            try:
                await self._wait_healthy(self.model.runtime.startup_timeout_s)
                self.startup_ms = (time.monotonic_ns() - start_ns) / 1_000_000.0
                self._monitor = ResourceMonitor(self._proc.pid, interval_s=0.15, poll_vram=self._poll_vram)
                self._monitor.start()
                return
            except RunnerStartupError as exc:
                last_exc = exc
                await self.stop()
                # Retry uniquement en cas de collision de port sur allocation éphémère.
                if "address already in use" in str(exc).lower() and self.model.runtime.port is None and attempt + 1 < attempts:
                    continue
                raise
        raise RunnerStartupError(f"Échec démarrage après {attempts} tentatives: {last_exc}")

    async def _wait_healthy(self, timeout_s: float) -> None:
        deadline = time.monotonic() + timeout_s
        poll = self.model.runtime.health_poll_interval_s
        last_status = "aucune réponse"
        while time.monotonic() < deadline:
            if self._proc is not None and self._proc.returncode is not None:
                await self._stderr_drain.stop()
                raise RunnerStartupError(
                    f"Serveur arrêté prématurément (code={self._proc.returncode}): {self.stderr_tail(10)}"
                )
            rem = max(0.05, min(1.5, deadline - time.monotonic()))
            try:
                resp = await http_request(
                    self.host,
                    self.port,
                    "GET",
                    "/health",
                    timeout_s=rem,
                    idle_timeout_s=rem,
                    max_response_bytes=65536,
                )
                if resp.status == 200:
                    # Accepte {"status":"ok"} ou {"status":"no slot available"}? Non, uniquement ok/vide/healthy.
                    body_txt = resp.body.decode("utf-8", errors="replace").strip()
                    if not body_txt:
                        return
                    try:
                        obj = json.loads(body_txt)
                    except json.JSONDecodeError:
                        return
                    if isinstance(obj, dict):
                        st = str(obj.get("status", "ok")).lower()
                        if st in ("ok", "ready", "healthy"):
                            return
                        last_status = f"200 status={st}"
                    else:
                        return
                elif resp.status == 503:
                    last_status = "503 loading"
                elif resp.status == 404:
                    # Fallback pour anciens builds llama-server exposant uniquement /v1/models.
                    mresp = await http_request(self.host, self.port, "GET", "/v1/models", timeout_s=rem, max_response_bytes=65536)
                    if mresp.status == 200:
                        return
                    last_status = f"404 (/v1/models -> {mresp.status})"
                else:
                    last_status = f"HTTP {resp.status}"
            except (HttpClientError, OSError) as exc:
                last_status = str(exc)
            await asyncio.sleep(min(poll, max(0.01, deadline - time.monotonic())))
        raise RunnerStartupError(
            f"Timeout readiness /health après {timeout_s:.1f}s (dernier état: {last_status}). "
            f"Stderr: {self.stderr_tail(8)}"
        )

    async def warmup(self, *, count: int | None = None) -> list[float]:
        """Exécute des requêtes de chauffe exclues des métriques mesurées (anti-biais cold start)."""
        n = self.model.runtime.warmup_requests if count is None else max(0, count)
        durations: list[float] = []
        warm_sampling = SamplingParams(temperature=0.0, top_p=1.0, seed=self.model.sampling.seed, max_tokens=8)
        for _ in range(n):
            resp = await self.chat_complete(
                "Reply with OK.",
                sampling=warm_sampling,
                stream=True,
                item_id="__warmup__",
                task_name="__warmup__",
            )
            if resp.timings.total_ms is not None:
                durations.append(resp.timings.total_ms)
        self.warmup_ms.extend(durations)
        return durations

    async def restart(self) -> None:
        """Redémarre proprement le serveur (anti-zombie) et effectue le warmup."""
        await self.stop()
        self.restart_count += 1
        await self.start()
        if self.model.runtime.warmup_requests > 0:
            await self.warmup(count=self.model.runtime.warmup_requests)

    async def stop(self) -> ResourceSnapshot:
        """Arrêt garanti du groupe de processus (SIGTERM -> attente -> SIGKILL -> wait)."""
        if self._monitor is not None:
            self._last_snapshot = await self._monitor.stop()
            self._monitor = None

        proc = self._proc
        pgid = self._pgid
        self._proc = None
        self._pgid = None

        if proc is not None and pgid is not None:
            if proc.returncode is None:
                _kill_pgid_sync(pgid, signal.SIGTERM)
                try:
                    await asyncio.wait_for(proc.wait(), timeout=self.model.runtime.shutdown_timeout_s)
                except TimeoutError:
                    _kill_pgid_sync(pgid, signal.SIGKILL)
                    with contextlib.suppress(TimeoutError):
                        await asyncio.wait_for(proc.wait(), timeout=2.0)
            # S'assure qu'aucun enfant du même groupe de processus ne survit.
            _kill_pgid_sync(pgid, signal.SIGKILL)
            _unregister_pgid(pgid)

        await self._stdout_drain.stop()
        await self._stderr_drain.stop()
        return self._last_snapshot

    async def __aenter__(self) -> LlamaServerRunner:
        await self.start()
        return self

    async def __aexit__(self, *_exc: object) -> None:
        await self.stop()

    def _error_response(
        self,
        category: ErrorCategory,
        message: str,
        *,
        status: ItemStatus = ItemStatus.ERROR,
        http_status: int = 0,
        partial_text: str = "",
        total_ms: float | None = None,
    ) -> CompletionResponse:
        return CompletionResponse(
            text=partial_text,
            timings=TimingMetrics(total_ms=total_ms, timing_source="error"),
            finish_reason="error",
            status=status,
            error_category=category,
            error_message=message,
            truncated=(status == ItemStatus.TRUNCATED),
            http_status=http_status,
        )

    async def chat_complete(
        self,
        prompt: str,
        *,
        system_prompt: str | None = None,
        sampling: SamplingParams | None = None,
        stream: bool = True,
        item_id: str | None = None,
        task_name: str | None = None,
    ) -> CompletionResponse:
        """Exécute ``/v1/chat/completions`` (SSE ou JSON) avec retries bornés sur 503/reset."""
        sp = sampling or self.model.sampling
        messages: list[dict[str, str]] = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})
        body: dict[str, Any] = {
            "model": self.model.id,
            "messages": messages,
            "temperature": sp.temperature,
            "top_p": sp.top_p,
            "seed": sp.seed,
            "max_tokens": sp.max_tokens,
            "stream": stream,
        }
        if sp.top_k is not None:
            body["top_k"] = sp.top_k
        if sp.stop:
            body["stop"] = list(sp.stop)
        if stream:
            body["stream_options"] = {"include_usage": True}

        headers: dict[str, str] = {}
        if item_id:
            headers["X-Mock-Item-Id"] = item_id
        if task_name:
            headers["X-Mock-Task"] = task_name

        max_attempts = self.model.runtime.max_retries + 1
        last_err: CompletionResponse | None = None

        for attempt in range(max_attempts):
            if not self.is_running:
                return self._error_response(
                    ErrorCategory.SERVER_CRASH,
                    f"Serveur inactif (code={self._proc.returncode if self._proc else 'none'})",
                )
            start_ns = time.monotonic_ns()
            try:
                if stream:
                    sse = await http_post_sse(
                        self.host,
                        self.port,
                        "/v1/chat/completions",
                        body,
                        headers=headers,
                        timeout_s=self.model.runtime.request_timeout_s,
                        idle_timeout_s=self.model.runtime.stream_idle_timeout_s,
                        max_response_bytes=self.model.runtime.max_response_bytes,
                    )
                    resp = self._parse_sse_chat(sse, sp)
                else:
                    hresp = await http_request(
                        self.host,
                        self.port,
                        "POST",
                        "/v1/chat/completions",
                        headers=headers,
                        json_body=body,
                        timeout_s=self.model.runtime.request_timeout_s,
                        idle_timeout_s=self.model.runtime.stream_idle_timeout_s,
                        max_response_bytes=self.model.runtime.max_response_bytes,
                    )
                    resp = self._parse_json_chat(hresp.status, hresp.body, hresp.elapsed_ms)
            except HttpTimeoutError as exc:
                total_ms = (time.monotonic_ns() - start_ns) / 1_000_000.0
                return self._error_response(
                    ErrorCategory.TIMEOUT, str(exc), status=ItemStatus.TIMEOUT, total_ms=total_ms
                )
            except HttpResponseTooLargeError as exc:
                total_ms = (time.monotonic_ns() - start_ns) / 1_000_000.0
                return self._error_response(ErrorCategory.MALFORMED_RESPONSE, str(exc), total_ms=total_ms)
            except HttpClientError as exc:
                total_ms = (time.monotonic_ns() - start_ns) / 1_000_000.0
                cat = ErrorCategory.SERVER_CRASH if not self.is_running else ErrorCategory.CONNECTION_ERROR
                if "malformé" in str(exc).lower() or "json" in str(exc).lower():
                    cat = ErrorCategory.MALFORMED_RESPONSE
                last_err = self._error_response(cat, str(exc), total_ms=total_ms)
                if cat == ErrorCategory.CONNECTION_ERROR and attempt + 1 < max_attempts:
                    await asyncio.sleep(0.05 * (2**attempt))
                    continue
                return last_err

            if resp.http_status in (502, 503, 504) and attempt + 1 < max_attempts:
                last_err = resp
                await asyncio.sleep(0.05 * (2**attempt))
                continue
            return resp
        return last_err or self._error_response(ErrorCategory.INTERNAL, "Aucune tentative exécutée")

    def _parse_sse_chat(self, sse: Any, _sp: SamplingParams) -> CompletionResponse:
        if sse.status >= 400:
            raw_err = ""
            if sse.events and isinstance(sse.events[0], dict):
                raw_err = str(sse.events[0].get("_raw_error", ""))[:400]
            return self._error_response(
                ErrorCategory.HTTP_ERROR,
                f"HTTP {sse.status}: {raw_err}",
                http_status=sse.status,
                total_ms=sse.total_ms,
            )
        text_parts: list[str] = []
        finish_reason = "stop"
        raw_timings: dict[str, Any] = {}
        usage: dict[str, Any] = {}

        for ev in sse.events:
            if not isinstance(ev, dict):
                continue
            if isinstance(ev.get("timings"), dict):
                raw_timings = ev["timings"]
            if isinstance(ev.get("usage"), dict):
                usage = ev["usage"]
            choices = ev.get("choices")
            if isinstance(choices, list) and choices and isinstance(choices[0], dict):
                ch = choices[0]
                if isinstance(ch.get("delta"), dict) and ch["delta"].get("content") is not None:
                    text_parts.append(str(ch["delta"]["content"]))
                elif isinstance(ch.get("message"), dict) and ch["message"].get("content") is not None:
                    text_parts.append(str(ch["message"]["content"]))
                if ch.get("finish_reason") is not None:
                    finish_reason = str(ch["finish_reason"])

        full_text = "".join(text_parts)
        prompt_tok = int(usage.get("prompt_tokens", 0)) if isinstance(usage.get("prompt_tokens"), int) else 0
        comp_tok = int(usage.get("completion_tokens", 0)) if isinstance(usage.get("completion_tokens"), int) else 0
        norm = parse_llama_timings_dict(raw_timings, fallback_prompt_tok=prompt_tok, fallback_comp_tok=comp_tok)
        p_tok = int(norm.get("prompt_tokens", prompt_tok))
        c_tok = int(norm.get("completion_tokens", comp_tok or len(text_parts)))
        ttft = float(sse.ttft_ms) if sse.ttft_ms is not None else float(sse.total_ms)
        total = max(ttft, float(sse.total_ms))
        client_gen_ms = max(0.0, total - ttft)
        gen_tok_s = norm.get("gen_tok_s")
        if gen_tok_s is None and c_tok > 0 and client_gen_ms > 0.0:
            gen_tok_s = c_tok / (client_gen_ms / 1000.0)
        timings = TimingMetrics(
            ttft_ms=ttft,
            total_ms=total,
            prompt_eval_ms=norm.get("prompt_eval_ms"),
            generation_ms=norm.get("generation_ms", client_gen_ms),
            prompt_tokens=p_tok,
            completion_tokens=c_tok,
            prompt_tok_s=norm.get("prompt_tok_s"),
            gen_tok_s=gen_tok_s,
            inter_token_latencies_ms=tuple(sse.inter_token_latencies_ms),
            timing_source="llama_server+client" if norm else "client_monotonic",
        )
        if sse.truncated:
            return CompletionResponse(
                text=full_text,
                timings=timings,
                finish_reason="truncated",
                status=ItemStatus.TRUNCATED,
                error_category=ErrorCategory.STREAM_TRUNCATED,
                error_message="Flux SSE fermé sans finish_reason ni [DONE]",
                truncated=True,
                http_status=sse.status,
                raw_timings=raw_timings,
            )
        return CompletionResponse(
            text=full_text,
            timings=timings,
            finish_reason=finish_reason,
            status=ItemStatus.COMPLETED,
            http_status=sse.status,
            raw_timings=raw_timings,
        )

    def _parse_json_chat(self, status: int, body: bytes, elapsed_ms: float) -> CompletionResponse:
        if status >= 400:
            return self._error_response(
                ErrorCategory.HTTP_ERROR,
                f"HTTP {status}: {body.decode('utf-8', errors='replace')[:400]}",
                http_status=status,
                total_ms=elapsed_ms,
            )
        try:
            obj = json.loads(body.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            return self._error_response(
                ErrorCategory.MALFORMED_RESPONSE,
                f"JSON chat invalide: {exc}",
                http_status=status,
                total_ms=elapsed_ms,
            )
        if not isinstance(obj, dict) or not isinstance(obj.get("choices"), list) or not obj["choices"]:
            return self._error_response(
                ErrorCategory.MALFORMED_RESPONSE,
                "Structure JSON /v1/chat/completions invalide",
                http_status=status,
                total_ms=elapsed_ms,
            )
        ch = obj["choices"][0]
        msg = ch.get("message", {}) if isinstance(ch, dict) else {}
        text = str(msg.get("content", "")) if isinstance(msg, dict) else ""
        finish_reason = str(ch.get("finish_reason", "stop")) if isinstance(ch, dict) else "stop"
        usage = obj.get("usage", {}) if isinstance(obj.get("usage"), dict) else {}
        raw_timings = obj.get("timings", {}) if isinstance(obj.get("timings"), dict) else {}
        norm = parse_llama_timings_dict(
            raw_timings,
            fallback_prompt_tok=int(usage.get("prompt_tokens", 0)) if isinstance(usage.get("prompt_tokens"), int) else 0,
            fallback_comp_tok=int(usage.get("completion_tokens", 0)) if isinstance(usage.get("completion_tokens"), int) else 0,
        )
        c_tok = int(norm.get("completion_tokens", usage.get("completion_tokens", 0) or 0))
        gen_ms = norm.get("generation_ms", elapsed_ms)
        gen_tps = norm.get("gen_tok_s")
        if gen_tps is None and c_tok > 0 and elapsed_ms > 0.0:
            gen_tps = c_tok / (elapsed_ms / 1000.0)
        timings = TimingMetrics(
            ttft_ms=elapsed_ms,
            total_ms=elapsed_ms,
            prompt_eval_ms=norm.get("prompt_eval_ms"),
            generation_ms=gen_ms,
            prompt_tokens=int(norm.get("prompt_tokens", usage.get("prompt_tokens", 0) or 0)),
            completion_tokens=c_tok,
            prompt_tok_s=norm.get("prompt_tok_s"),
            gen_tok_s=gen_tps,
            timing_source="llama_server" if norm else "client_monotonic",
        )
        return CompletionResponse(
            text=text,
            timings=timings,
            finish_reason=finish_reason,
            http_status=status,
            raw_timings=raw_timings,
        )

    async def completion_logprobs(
        self,
        prompt: str,
        *,
        item_id: str | None = None,
        use_native_endpoint: bool = False,
    ) -> CompletionResponse:
        """Récupère les logprobs du prompt via ``/v1/completions`` (echo=true) ou ``/completion``."""
        if not self.is_running:
            return self._error_response(ErrorCategory.SERVER_CRASH, "Serveur inactif")
        headers = {"X-Mock-Item-Id": item_id} if item_id else {}
        if use_native_endpoint:
            path = "/completion"
            payload: dict[str, Any] = {"prompt": prompt, "n_predict": 0, "n_probs": 1, "cache_prompt": False}
        else:
            path = "/v1/completions"
            payload = {
                "model": self.model.id,
                "prompt": prompt,
                "max_tokens": 0,
                "echo": True,
                "logprobs": 1,
                "temperature": 0.0,
            }
        start_ns = time.monotonic_ns()
        try:
            hresp = await http_request(
                self.host,
                self.port,
                "POST",
                path,
                headers=headers,
                json_body=payload,
                timeout_s=self.model.runtime.request_timeout_s,
                idle_timeout_s=self.model.runtime.stream_idle_timeout_s,
                max_response_bytes=self.model.runtime.max_response_bytes,
            )
        except HttpTimeoutError as exc:
            return self._error_response(
                ErrorCategory.TIMEOUT, str(exc), status=ItemStatus.TIMEOUT, total_ms=(time.monotonic_ns() - start_ns) / 1_000_000.0
            )
        except HttpClientError as exc:
            cat = ErrorCategory.SERVER_CRASH if not self.is_running else ErrorCategory.CONNECTION_ERROR
            return self._error_response(cat, str(exc), total_ms=(time.monotonic_ns() - start_ns) / 1_000_000.0)

        if hresp.status >= 400:
            return self._error_response(
                ErrorCategory.HTTP_ERROR,
                f"HTTP {hresp.status}",
                http_status=hresp.status,
                total_ms=hresp.elapsed_ms,
            )
        try:
            # Préserve NaN en tant que token invalide pour que l'évaluateur logprobs le rejette explicitement.
            obj = json.loads(hresp.body.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            return self._error_response(
                ErrorCategory.MALFORMED_RESPONSE,
                f"JSON logprobs invalide: {exc}",
                http_status=hresp.status,
                total_ms=hresp.elapsed_ms,
            )
        if not isinstance(obj, dict):
            return self._error_response(ErrorCategory.MALFORMED_RESPONSE, "Objet JSON attendu", http_status=hresp.status)

        tokens: list[str] = []
        lps: list[float | None] = []
        if use_native_endpoint:
            cp = obj.get("completion_probabilities")
            if not isinstance(cp, list):
                return self._error_response(
                    ErrorCategory.BAD_LOGPROBS, "Champ completion_probabilities absent", http_status=hresp.status, total_ms=hresp.elapsed_ms
                )
            for entry in cp:
                if not isinstance(entry, dict):
                    continue
                tok = str(entry.get("tok_str", ""))
                probs = entry.get("probs")
                lp: float | None = None
                if isinstance(probs, list) and probs and isinstance(probs[0], dict):
                    pv = probs[0].get("prob")
                    if isinstance(pv, (int, float)) and not isinstance(pv, bool) and math.isfinite(pv) and pv > 0.0:
                        lp = math.log(float(pv))
                tokens.append(tok)
                lps.append(lp)
        else:
            choices = obj.get("choices")
            if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
                return self._error_response(ErrorCategory.BAD_LOGPROBS, "choices absent pour logprobs", http_status=hresp.status)
            lp_obj = choices[0].get("logprobs")
            if not isinstance(lp_obj, dict):
                return self._error_response(ErrorCategory.BAD_LOGPROBS, "logprobs absent de la réponse", http_status=hresp.status)
            raw_tokens = lp_obj.get("tokens")
            raw_lps = lp_obj.get("token_logprobs")
            if not isinstance(raw_tokens, list) or not isinstance(raw_lps, list):
                return self._error_response(ErrorCategory.BAD_LOGPROBS, "tokens/token_logprobs manquants", http_status=hresp.status)
            tokens = [str(t) for t in raw_tokens]
            for val in raw_lps:
                if val is None:
                    lps.append(None)
                elif isinstance(val, (int, float)) and not isinstance(val, bool):
                    lps.append(float(val))
                else:
                    return self._error_response(
                        ErrorCategory.BAD_LOGPROBS, f"logprob invalide: {val!r}", http_status=hresp.status
                    )

        raw_timings = obj.get("timings", {}) if isinstance(obj.get("timings"), dict) else {}
        norm = parse_llama_timings_dict(raw_timings, fallback_prompt_tok=len(tokens))
        timings = TimingMetrics(
            ttft_ms=hresp.elapsed_ms,
            total_ms=hresp.elapsed_ms,
            prompt_eval_ms=norm.get("prompt_eval_ms"),
            prompt_tokens=int(norm.get("prompt_tokens", len(tokens))),
            prompt_tok_s=norm.get("prompt_tok_s"),
            timing_source="llama_server" if norm else "client_monotonic",
        )
        return CompletionResponse(
            text=prompt,
            timings=timings,
            token_logprobs=tuple(lps),
            tokens=tuple(tokens),
            http_status=hresp.status,
            raw_timings=raw_timings,
        )


class LlamaCliRunner:
    """Exécuteur one-shot pour ``llama-cli`` (sans serveur persistant)."""

    def __init__(self, model: ModelConfig) -> None:
        self.model = model

    async def chat_complete(
        self,
        prompt: str,
        *,
        system_prompt: str | None = None,
        sampling: SamplingParams | None = None,
        stream: bool = True,
        item_id: str | None = None,
        task_name: str | None = None,
    ) -> CompletionResponse:
        del stream, item_id, task_name
        full_prompt = f"{system_prompt}\n\n{prompt}" if system_prompt else prompt
        cmd = build_llama_cli_cmd(self.model, full_prompt, sampling=sampling)
        start_ns = time.monotonic_ns()
        try:
            proc = await asyncio.create_subprocess_exec(
                *cmd,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                start_new_session=True,
            )
        except OSError as exc:
            return CompletionResponse(
                text="",
                timings=TimingMetrics(timing_source="error"),
                status=ItemStatus.ERROR,
                error_category=ErrorCategory.STARTUP_FAILED,
                error_message=f"Impossible de lancer llama-cli: {exc}",
            )
        _register_pgid(proc.pid)
        try:
            stdout_b, stderr_b = await asyncio.wait_for(
                proc.communicate(), timeout=self.model.runtime.request_timeout_s
            )
        except TimeoutError:
            _kill_pgid_sync(proc.pid, signal.SIGKILL)
            with contextlib.suppress(TimeoutError):
                await asyncio.wait_for(proc.wait(), timeout=2.0)
            elapsed_ms = (time.monotonic_ns() - start_ns) / 1_000_000.0
            return CompletionResponse(
                text="",
                timings=TimingMetrics(total_ms=elapsed_ms, timing_source="timeout"),
                status=ItemStatus.TIMEOUT,
                error_category=ErrorCategory.TIMEOUT,
                error_message="Timeout llama-cli",
            )
        finally:
            _unregister_pgid(proc.pid)

        elapsed_ms = (time.monotonic_ns() - start_ns) / 1_000_000.0
        out_txt = stdout_b.decode("utf-8", errors="replace")
        err_txt = stderr_b.decode("utf-8", errors="replace")
        if proc.returncode != 0:
            return CompletionResponse(
                text=out_txt,
                timings=TimingMetrics(total_ms=elapsed_ms, timing_source="llama_cli_error"),
                status=ItemStatus.ERROR,
                error_category=ErrorCategory.SERVER_CRASH,
                error_message=f"llama-cli code={proc.returncode}: {err_txt[-300:]}",
            )
        parsed = parse_llama_cli_stderr_timings(err_txt)
        timings = TimingMetrics(
            ttft_ms=parsed.ttft_ms if parsed.ttft_ms is not None else elapsed_ms,
            total_ms=parsed.total_ms if parsed.total_ms is not None else elapsed_ms,
            prompt_eval_ms=parsed.prompt_eval_ms,
            generation_ms=parsed.generation_ms,
            prompt_tokens=parsed.prompt_tokens,
            completion_tokens=parsed.completion_tokens,
            prompt_tok_s=parsed.prompt_tok_s,
            gen_tok_s=parsed.gen_tok_s,
            timing_source="llama_cli_stderr",
        )
        return CompletionResponse(text=out_txt, timings=timings, status=ItemStatus.COMPLETED)

    async def completion_logprobs(
        self,
        prompt: str,
        *,
        item_id: str | None = None,
        use_native_endpoint: bool = False,
    ) -> CompletionResponse:
        del prompt, item_id, use_native_endpoint
        return CompletionResponse(
            text="",
            timings=TimingMetrics(timing_source="error"),
            status=ItemStatus.ERROR,
            error_category=ErrorCategory.BAD_LOGPROBS,
            error_message="Le backend llama_cli ne supporte pas l'extraction directe de token_logprobs; utilisez llama_server.",
        )
