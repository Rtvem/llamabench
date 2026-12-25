"""Client HTTP/1.1 et SSE asynchrone pur stdlib avec métriques TTFT/ITL précises (monotonic_ns)."""

from __future__ import annotations

import asyncio
import codecs
import json
import time
from dataclasses import dataclass, field
from typing import Any


class HttpClientError(RuntimeError):
    """Erreur réseau ou protocole HTTP."""


class HttpTimeoutError(HttpClientError):
    """Timeout de connexion, total ou d'inactivité du flux SSE."""


class HttpResponseTooLargeError(HttpClientError):
    """Dépassement du plafond mémoire anti-OOM."""


class HttpStreamTruncatedError(HttpClientError):
    """Flux SSE fermé prématurément sans terminaison propre."""

    def __init__(self, message: str, *, partial_text: str = "", events: list[dict[str, Any]] | None = None) -> None:
        super().__init__(message)
        self.partial_text = partial_text
        self.events = events or []


@dataclass(slots=True)
class HttpResponse:
    """Réponse HTTP brute (non-streaming)."""

    status: int
    headers: dict[str, str]
    body: bytes
    elapsed_ms: float


@dataclass(slots=True)
class SseStreamResult:
    """Résultat d'un flux SSE OpenAI/llama.cpp."""

    status: int
    headers: dict[str, str]
    events: list[dict[str, Any]] = field(default_factory=list)
    raw_lines_count: int = 0
    done_received: bool = False
    truncated: bool = False
    ttft_ms: float | None = None
    total_ms: float = 0.0
    inter_token_latencies_ms: list[float] = field(default_factory=list)


def _encode_request(
    method: str,
    path: str,
    host: str,
    port: int,
    *,
    headers: dict[str, str] | None = None,
    body: bytes | None = None,
) -> bytes:
    hdrs: dict[str, str] = {
        "Host": f"{host}:{port}",
        "Connection": "close",
        "Accept": "*/*",
    }
    if body is not None:
        hdrs["Content-Length"] = str(len(body))
        hdrs.setdefault("Content-Type", "application/json")
    if headers:
        hdrs.update(headers)
    # Protection CRLF injection sur method/path/headers.
    if any(ch in path for ch in ("\r", "\n", "\x00")) or any(ch in method for ch in ("\r", "\n", "\x00")):
        raise HttpClientError("Requête HTTP invalide (CRLF ou NUL)")
    lines = [f"{method} {path} HTTP/1.1"]
    for k, v in hdrs.items():
        if "\r" in k or "\n" in k or "\r" in v or "\n" in v:
            raise HttpClientError("En-tête HTTP invalide (CRLF)")
        lines.append(f"{k}: {v}")
    head = ("\r\n".join(lines) + "\r\n\r\n").encode("latin-1")
    return head + (body or b"")


async def _read_headers(
    reader: asyncio.StreamReader,
    *,
    deadline: float,
    max_header_bytes: int = 65536,
) -> tuple[int, dict[str, str]]:
    remaining = max(0.01, deadline - time.monotonic())
    try:
        raw_head = await asyncio.wait_for(reader.readuntil(b"\r\n\r\n"), timeout=remaining)
    except asyncio.IncompleteReadError as exc:
        raise HttpClientError("Connexion fermée avant la fin des en-têtes HTTP") from exc
    except asyncio.LimitOverrunError as exc:
        raise HttpResponseTooLargeError("En-têtes HTTP trop volumineux") from exc
    except TimeoutError as exc:
        raise HttpTimeoutError("Timeout en attente des en-têtes HTTP") from exc

    if len(raw_head) > max_header_bytes:
        raise HttpResponseTooLargeError("En-têtes HTTP dépassent la limite")
    text = raw_head[:-4].decode("latin-1", errors="replace")
    lines = text.split("\r\n")
    if not lines:
        raise HttpClientError("Réponse HTTP vide")
    parts = lines[0].split(" ", 2)
    if len(parts) < 2 or not parts[0].startswith("HTTP/"):
        raise HttpClientError(f"Ligne de statut HTTP invalide: {lines[0]!r}")
    try:
        status = int(parts[1])
    except ValueError as exc:
        raise HttpClientError(f"Code statut HTTP invalide: {parts[1]!r}") from exc
    headers: dict[str, str] = {}
    for line in lines[1:]:
        if ":" not in line:
            continue
        k, v = line.split(":", 1)
        headers[k.strip().lower()] = v.strip()
    return status, headers


async def _read_exact_bounded(
    reader: asyncio.StreamReader,
    n: int,
    *,
    deadline: float,
    idle_timeout_s: float,
) -> bytes:
    buf = bytearray()
    while len(buf) < n:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise HttpTimeoutError("Timeout total pendant la lecture du corps HTTP")
        chunk = await _read_some(reader, min(65536, n - len(buf)), min(remaining, idle_timeout_s))
        if not chunk:
            raise HttpClientError(f"Corps HTTP tronqué ({len(buf)}/{n} octets reçus)")
        buf.extend(chunk)
    return bytes(buf)


async def _read_some(reader: asyncio.StreamReader, size: int, timeout_s: float) -> bytes:
    try:
        return await asyncio.wait_for(reader.read(size), timeout=max(0.01, timeout_s))
    except TimeoutError as exc:
        raise HttpTimeoutError(f"Inactivité réseau dépassant {timeout_s:.2f}s") from exc


async def _read_line_crlf(reader: asyncio.StreamReader, timeout_s: float) -> bytes:
    try:
        return await asyncio.wait_for(reader.readline(), timeout=max(0.01, timeout_s))
    except TimeoutError as exc:
        raise HttpTimeoutError("Timeout lors de la lecture d'une ligne HTTP") from exc


async def _read_chunked_body(
    reader: asyncio.StreamReader,
    *,
    deadline: float,
    idle_timeout_s: float,
    max_bytes: int,
) -> bytes:
    buf = bytearray()
    while True:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise HttpTimeoutError("Timeout total pendant lecture chunked")
        line = await _read_line_crlf(reader, min(remaining, idle_timeout_s))
        if not line:
            raise HttpClientError("Fin prématurée d'un corps chunked")
        size_token = line.split(b";", 1)[0].strip()
        try:
            chunk_len = int(size_token, 16)
        except ValueError as exc:
            raise HttpClientError(f"Taille de chunk invalide: {size_token!r}") from exc
        if chunk_len < 0:
            raise HttpClientError("Taille de chunk négative")
        if chunk_len == 0:
            # Consomme éventuellement les trailers jusqu'à la ligne vide.
            while True:
                tline = await _read_line_crlf(reader, min(max(0.01, deadline - time.monotonic()), idle_timeout_s))
                if not tline or tline in (b"\r\n", b"\n"):
                    break
            break
        if len(buf) + chunk_len > max_bytes:
            raise HttpResponseTooLargeError(f"Réponse chunked > {max_bytes} octets")
        chunk = await _read_exact_bounded(reader, chunk_len, deadline=deadline, idle_timeout_s=idle_timeout_s)
        buf.extend(chunk)
        crlf = await _read_exact_bounded(reader, 2, deadline=deadline, idle_timeout_s=idle_timeout_s)
        if crlf != b"\r\n":
            raise HttpClientError("Terminaison CRLF manquante après un chunk")
    return bytes(buf)


async def _close_writer(writer: asyncio.StreamWriter) -> None:
    try:
        writer.close()
        await asyncio.wait_for(writer.wait_closed(), timeout=1.0)
    except (OSError, TimeoutError):
        pass


async def http_request(
    host: str,
    port: int,
    method: str,
    path: str,
    *,
    headers: dict[str, str] | None = None,
    json_body: dict[str, Any] | None = None,
    timeout_s: float = 30.0,
    idle_timeout_s: float = 10.0,
    max_response_bytes: int = 16 * 1024 * 1024,
) -> HttpResponse:
    """Effectue une requête HTTP/1.1 bornée en temps et en mémoire."""
    start_ns = time.monotonic_ns()
    deadline = time.monotonic() + timeout_s
    body_bytes = (
        json.dumps(json_body, ensure_ascii=False).encode("utf-8") if json_body is not None else None
    )
    payload = _encode_request(method, path, host, port, headers=headers, body=body_bytes)
    try:
        reader, writer = await asyncio.wait_for(
            asyncio.open_connection(host, port, limit=max(262144, max_response_bytes // 8)),
            timeout=max(0.01, timeout_s),
        )
    except TimeoutError as exc:
        raise HttpTimeoutError(f"Timeout connexion vers {host}:{port}") from exc
    except OSError as exc:
        raise HttpClientError(f"Connexion impossible vers {host}:{port}: {exc}") from exc

    try:
        writer.write(payload)
        await asyncio.wait_for(writer.drain(), timeout=max(0.01, deadline - time.monotonic()))
        status, resp_headers = await _read_headers(reader, deadline=deadline)
        if status in (204, 304) or method.upper() == "HEAD":
            data = b""
        elif "chunked" in resp_headers.get("transfer-encoding", "").lower():
            data = await _read_chunked_body(
                reader,
                deadline=deadline,
                idle_timeout_s=idle_timeout_s,
                max_bytes=max_response_bytes,
            )
        elif "content-length" in resp_headers:
            try:
                content_len = int(resp_headers["content-length"])
            except ValueError as exc:
                raise HttpClientError("Content-Length invalide") from exc
            if content_len < 0:
                raise HttpClientError("Content-Length négatif")
            if content_len > max_response_bytes:
                raise HttpResponseTooLargeError(f"Content-Length {content_len} > {max_response_bytes}")
            data = await _read_exact_bounded(reader, content_len, deadline=deadline, idle_timeout_s=idle_timeout_s)
        else:
            buf = bytearray()
            while True:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise HttpTimeoutError("Timeout total pendant lecture corps HTTP")
                chunk = await _read_some(reader, 65536, min(remaining, idle_timeout_s))
                if not chunk:
                    break
                if len(buf) + len(chunk) > max_response_bytes:
                    raise HttpResponseTooLargeError(f"Réponse HTTP > {max_response_bytes} octets")
                buf.extend(chunk)
            data = bytes(buf)
        elapsed_ms = (time.monotonic_ns() - start_ns) / 1_000_000.0
        return HttpResponse(status=status, headers=resp_headers, body=data, elapsed_ms=elapsed_ms)
    finally:
        await _close_writer(writer)


async def http_post_sse(
    host: str,
    port: int,
    path: str,
    json_body: dict[str, Any],
    *,
    headers: dict[str, str] | None = None,
    timeout_s: float = 30.0,
    idle_timeout_s: float = 10.0,
    max_response_bytes: int = 16 * 1024 * 1024,
) -> SseStreamResult:
    """Envoie un POST streaming SSE et mesure TTFT et latences inter-tokens avec ``monotonic_ns``."""
    start_ns = time.monotonic_ns()
    deadline = time.monotonic() + timeout_s
    body_bytes = json.dumps(json_body, ensure_ascii=False).encode("utf-8")
    req_headers = {"Accept": "text/event-stream"}
    if headers:
        req_headers.update(headers)
    payload = _encode_request("POST", path, host, port, headers=req_headers, body=body_bytes)
    try:
        reader, writer = await asyncio.wait_for(
            asyncio.open_connection(host, port, limit=262144),
            timeout=max(0.01, timeout_s),
        )
    except TimeoutError as exc:
        raise HttpTimeoutError(f"Timeout connexion SSE vers {host}:{port}") from exc
    except OSError as exc:
        raise HttpClientError(f"Connexion SSE impossible vers {host}:{port}: {exc}") from exc

    events: list[dict[str, Any]] = []
    itl_ms: list[float] = []
    ttft_ms: float | None = None
    last_token_ns: int | None = None
    done_received = False
    raw_lines_count = 0
    total_bytes = 0
    utf8_decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
    line_buf = ""
    data_lines: list[str] = []

    def _flush_event() -> bool:
        nonlocal done_received, ttft_ms, last_token_ns
        if not data_lines:
            return False
        joined = "\n".join(data_lines)
        data_lines.clear()
        if joined.strip() == "[DONE]":
            done_received = True
            return True
        try:
            obj = json.loads(joined)
        except json.JSONDecodeError as exc:
            raise HttpClientError(f"JSON SSE malformé: {exc}") from exc
        if not isinstance(obj, dict):
            raise HttpClientError("Payload SSE inattendu (objet JSON attendu)")
        now_ns = time.monotonic_ns()
        # Extrait la présence de contenu token pour horodater TTFT/ITL.
        has_token = False
        choices = obj.get("choices")
        if isinstance(choices, list) and choices:
            delta = choices[0].get("delta") if isinstance(choices[0], dict) else None
            if isinstance(delta, dict) and delta.get("content"):
                has_token = True
        elif isinstance(obj.get("content"), str) and obj["content"]:
            has_token = True
        if has_token:
            if ttft_ms is None:
                ttft_ms = (now_ns - start_ns) / 1_000_000.0
            elif last_token_ns is not None:
                itl_ms.append((now_ns - last_token_ns) / 1_000_000.0)
            last_token_ns = now_ns
        events.append(obj)
        return False

    def _feed_text(text: str) -> bool:
        nonlocal line_buf, raw_lines_count
        line_buf += text
        while True:
            idx_n = line_buf.find("\n")
            if idx_n < 0:
                break
            line = line_buf[:idx_n]
            line_buf = line_buf[idx_n + 1 :]
            if line.endswith("\r"):
                line = line[:-1]
            raw_lines_count += 1
            if line == "":
                if _flush_event():
                    return True
            elif line.startswith(":"):
                continue
            elif line.startswith("data:"):
                val = line[5:]
                if val.startswith(" "):
                    val = val[1:]
                data_lines.append(val)
        return False

    try:
        writer.write(payload)
        await asyncio.wait_for(writer.drain(), timeout=max(0.01, deadline - time.monotonic()))
        status, resp_headers = await _read_headers(reader, deadline=deadline)

        # Si le serveur retourne une erreur HTTP ou un corps non-SSE, lire puis renvoyer/lever proprement.
        content_type = resp_headers.get("content-type", "").lower()
        is_chunked = "chunked" in resp_headers.get("transfer-encoding", "").lower()
        if status >= 400 or ("text/event-stream" not in content_type and "application/json" in content_type):
            if is_chunked:
                raw_body = await _read_chunked_body(
                    reader, deadline=deadline, idle_timeout_s=idle_timeout_s, max_bytes=max_response_bytes
                )
            elif "content-length" in resp_headers:
                cl = int(resp_headers["content-length"])
                if cl > max_response_bytes:
                    raise HttpResponseTooLargeError(f"Réponse {cl} > {max_response_bytes}")
                raw_body = await _read_exact_bounded(reader, cl, deadline=deadline, idle_timeout_s=idle_timeout_s)
            else:
                chunks = bytearray()
                while True:
                    rem = deadline - time.monotonic()
                    if rem <= 0:
                        raise HttpTimeoutError("Timeout lecture réponse JSON/erreur")
                    c = await _read_some(reader, 65536, min(rem, idle_timeout_s))
                    if not c:
                        break
                    if len(chunks) + len(c) > max_response_bytes:
                        raise HttpResponseTooLargeError("Réponse dépasse max_response_bytes")
                    chunks.extend(c)
                raw_body = bytes(chunks)
            total_ms = (time.monotonic_ns() - start_ns) / 1_000_000.0
            if status >= 400:
                return SseStreamResult(
                    status=status,
                    headers=resp_headers,
                    events=[{"_raw_error": raw_body.decode("utf-8", errors="replace")}],
                    total_ms=total_ms,
                )
            try:
                single = json.loads(raw_body.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                raise HttpClientError(f"Réponse JSON invalide: {exc}") from exc
            if not isinstance(single, dict):
                raise HttpClientError("Réponse JSON inattendue")
            return SseStreamResult(
                status=status,
                headers=resp_headers,
                events=[single],
                done_received=True,
                ttft_ms=total_ms,
                total_ms=total_ms,
            )

        stop_now = False
        if is_chunked:
            while not stop_now:
                rem = deadline - time.monotonic()
                if rem <= 0:
                    raise HttpTimeoutError("Timeout total pendant flux SSE chunked")
                hdr_line = await _read_line_crlf(reader, min(rem, idle_timeout_s))
                if not hdr_line:
                    break
                token = hdr_line.split(b";", 1)[0].strip()
                try:
                    chunk_len = int(token, 16)
                except ValueError as exc:
                    raise HttpClientError(f"Taille chunk SSE invalide: {token!r}") from exc
                if chunk_len == 0:
                    done_received = done_received or True
                    break
                if total_bytes + chunk_len > max_response_bytes:
                    raise HttpResponseTooLargeError("Flux SSE dépasse max_response_bytes")
                raw_chunk = await _read_exact_bounded(reader, chunk_len, deadline=deadline, idle_timeout_s=idle_timeout_s)
                _ = await _read_exact_bounded(reader, 2, deadline=deadline, idle_timeout_s=idle_timeout_s)
                total_bytes += len(raw_chunk)
                stop_now = _feed_text(utf8_decoder.decode(raw_chunk, final=False))
        else:
            expected_len = int(resp_headers["content-length"]) if "content-length" in resp_headers else None
            while not stop_now:
                if expected_len is not None and total_bytes >= expected_len:
                    break
                rem = deadline - time.monotonic()
                if rem <= 0:
                    raise HttpTimeoutError("Timeout total pendant flux SSE")
                to_read = 16384 if expected_len is None else min(16384, expected_len - total_bytes)
                raw_chunk = await _read_some(reader, to_read, min(rem, idle_timeout_s))
                if not raw_chunk:
                    break
                total_bytes += len(raw_chunk)
                if total_bytes > max_response_bytes:
                    raise HttpResponseTooLargeError("Flux SSE dépasse max_response_bytes")
                stop_now = _feed_text(utf8_decoder.decode(raw_chunk, final=False))

        tail = utf8_decoder.decode(b"", final=True)
        if tail:
            _feed_text(tail)
        if line_buf:
            _feed_text("\n")
        if data_lines:
            _flush_event()

        total_ms = (time.monotonic_ns() - start_ns) / 1_000_000.0
        saw_finish = any(
            isinstance(ev.get("choices"), list)
            and ev["choices"]
            and isinstance(ev["choices"][0], dict)
            and ev["choices"][0].get("finish_reason") is not None
            for ev in events
        )
        saw_llama_stop = any(ev.get("stop") is True for ev in events)
        truncated = not done_received and not saw_finish and not saw_llama_stop
        return SseStreamResult(
            status=status,
            headers=resp_headers,
            events=events,
            raw_lines_count=raw_lines_count,
            done_received=done_received,
            truncated=truncated,
            ttft_ms=ttft_ms,
            total_ms=total_ms,
            inter_token_latencies_ms=itl_ms,
        )
    finally:
        await _close_writer(writer)
