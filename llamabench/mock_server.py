"""Serveur HTTP mock OpenAI/llama.cpp compatible avec profils déterministes et injection de pannes.

Peut être exécuté via ``python -m llamabench.mock_server --port 0 --profile q6_balanced``.
Bind strictement sur ``127.0.0.1`` par défaut.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import signal
import subprocess
import sys
import threading
import time
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any


@dataclass(slots=True)
class MockConfig:
    host: str = "127.0.0.1"
    port: int = 0
    profile: str = "q6_balanced"
    startup_delay_ms: int = 0
    health_503_count: int = 0
    cold_start_extra_ms: int = 0
    fail_after_n: int = 0
    truncate_sse: bool = False
    stall_after_tokens: int = 0
    stall_ms: int = 1200
    malformed_json: bool = False
    http_error_code: int = 0
    spawn_helper_child: bool = False
    bad_logprobs: str = ""  # "", "nan", "positive", "missing", "truncated"
    token_delay_scale: float = 1.0
    stderr_spam_kb: int = 0


_PROFILES: dict[str, dict[str, Any]] = {
    "q4_fast": {"ttft_ms": 18.0, "tok_ms": 4.5, "base_nll": 1.65, "ram_mb": 420.0},
    "q6_balanced": {"ttft_ms": 30.0, "tok_ms": 7.5, "base_nll": 1.18, "ram_mb": 640.0},
    "q8_accurate": {"ttft_ms": 46.0, "tok_ms": 12.0, "base_nll": 0.82, "ram_mb": 890.0},
    "lora_coder": {"ttft_ms": 38.0, "tok_ms": 9.5, "base_nll": 0.96, "ram_mb": 720.0},
    "fp16_slow": {"ttft_ms": 80.0, "tok_ms": 22.0, "base_nll": 0.72, "ram_mb": 1650.0},
    "flaky_broken": {"ttft_ms": 25.0, "tok_ms": 6.0, "base_nll": 2.40, "ram_mb": 510.0},
}

# Réponses déterministes indexées par (item_id ou mot-clé prompt) et profil.
_MATH_CORRECT: dict[str, str] = {
    "math-01": "17 * 23 = 391, then 391 + 14 = 405.\nFinal: \\boxed{405}",
    "math-02": "3/4 = 9/12, 5/6 = 10/12, 1/2 = 6/12 => (9+10-6)/12 = 13/12.\n\\boxed{\\frac{13}{12}}",
    "math-03": "3x - 2x = 5 + 7 => x = 12.\n\\boxed{12}",
    "math-04": "180 / 2.5 = 72 km/h.\n\\boxed{72}",
    "math-05": "0.15 * 240 = 36.\n\\boxed{36}",
    "math-06": "sqrt(72) = sqrt(36*2) = 6 sqrt(2).\n\\boxed{6\\sqrt{2}}",
    "math-07": "(x-3)(x+3) = x^2 - 9.\n\\boxed{x^2 - 9}",
    "math-08": "20 * 21 / 2 = 210.\n\\boxed{210}",
    "math-09": "x^2 - 5x + 6 = (x-2)(x-3) = 0.\n\\boxed{\\{3, 2\\}}",
    "math-10": "(32 * 9) / 16 = 2 * 9 = 18.\n\\boxed{18}",
    "math-11": "width = 34/2 - 10 = 7, area = 7 * 10 = 70.\n\\boxed{70}",
    "math-12": "0.125 * 64 = 8, plus 2.5 = 10.5.\n\\boxed{10.5}",
    "math-13": "C(7, 3) = (7*6*5)/6 = 35.\n\\boxed{35}",
    "math-14": "2^10 = 1024, minus 1 = 1023.\n\\boxed{1,023}",
    "math-15": "Adding: 2x = 14 => x = 7.\n\\boxed{7}",
}

_MATH_WRONG: dict[str, str] = {
    "math-01": "17 * 23 = 381, + 14 = 395.\n\\boxed{395}",
    "math-02": "3/4 + 5/6 - 1/2 = 7/6.\n\\boxed{7/6}",
    "math-03": "x = 120? Wait: \\boxed{120}",
    "math-04": "180 / 2 = 90.\n\\boxed{90}",
    "math-05": "15% of 240 is 34.\n\\boxed{34}",
    "math-06": "\\boxed{4\\sqrt{3}}",
    "math-07": "\\boxed{x^2 + 9}",
    "math-08": "20 * 20 / 2 = 200.\n\\boxed{200}",
    "math-09": "\\boxed{{1, 6}}",
    "math-10": "\\boxed{16}",
    "math-11": "\\boxed{170}",
    "math-12": "\\boxed{11.5}",
    "math-13": "\\boxed{210}",
    "math-14": "\\boxed{1024}",
    "math-15": "\\boxed{4}",
}

_CODE_SOLUTIONS: dict[str, str] = {
    "code-01": "```python\ndef fibonacci(n: int) -> int:\n    if n < 0:\n        raise ValueError('n must be >= 0')\n    a, b = 0, 1\n    for _ in range(n):\n        a, b = b, a + b\n    return a\n```",
    "code-02": "```python\ndef is_palindrome(s: str) -> bool:\n    cleaned = ''.join(ch.lower() for ch in s if ch.isalnum())\n    return cleaned == cleaned[::-1]\n```",
    "code-03": "```python\ndef merge_intervals(intervals: list[list[int]]) -> list[list[int]]:\n    if not intervals:\n        return []\n    pts = sorted([list(x) for x in intervals], key=lambda p: (p[0], p[1]))\n    out = [pts[0]]\n    for s, e in pts[1:]:\n        if s <= out[-1][1]:\n            out[-1][1] = max(out[-1][1], e)\n        else:\n            out.append([s, e])\n    return out\n```",
    "code-04": "```python\ndef two_sum(nums: list[int], target: int) -> tuple[int, int]:\n    seen: dict[int, int] = {}\n    for i, val in enumerate(nums):\n        need = target - val\n        if need in seen:\n            return (seen[need], i)\n        seen[val] = i\n    raise ValueError('no solution')\n```",
    "code-05": "```python\ndef flatten(nested: list) -> list:\n    out: list = []\n    for item in nested:\n        if isinstance(item, list):\n            out.extend(flatten(item))\n        else:\n            out.append(item)\n    return out\n```",
    "code-06": "```python\nimport math\ndef gcd_list(nums: list[int]) -> int:\n    acc = abs(nums[0])\n    for x in nums[1:]:\n        acc = math.gcd(acc, abs(x))\n    return acc\n```",
    "code-07": "```python\ndef balanced_brackets(s: str) -> bool:\n    pairs = {')': '(', ']': '[', '}': '{'}\n    stack: list[str] = []\n    for ch in s:\n        if ch in '([{':\n            stack.append(ch)\n        elif ch in pairs:\n            if not stack or stack.pop() != pairs[ch]:\n                return False\n    return not stack\n```",
    "code-08": "```python\ndef rle_encode(s: str) -> str:\n    if not s:\n        return ''\n    out: list[str] = []\n    cur, count = s[0], 1\n    for ch in s[1:]:\n        if ch == cur:\n            count += 1\n        else:\n            out.append(f'{cur}{count}')\n            cur, count = ch, 1\n    out.append(f'{cur}{count}')\n    return ''.join(out)\n```",
    "code-09": "```python\ndef binary_search(nums: list[int], target: int) -> int:\n    lo, hi = 0, len(nums) - 1\n    while lo <= hi:\n        mid = (lo + hi) // 2\n        if nums[mid] == target:\n            return mid\n        if nums[mid] < target:\n            lo = mid + 1\n        else:\n            hi = mid - 1\n    return -1\n```",
    "code-10": "```python\ndef unique_preserve_order(items: list) -> list:\n    seen: set = set()\n    out: list = []\n    for item in items:\n        if item not in seen:\n            seen.add(item)\n            out.append(item)\n    return out\n```",
    "code-11": "```python\ndef chunk_list(items: list, size: int) -> list[list]:\n    if size <= 0:\n        raise ValueError('size must be > 0')\n    return [items[i:i+size] for i in range(0, len(items), size)]\n```",
    "code-12": "```python\ndef safe_div(a: float, b: float, default: float = 0.0) -> float:\n    return default if b == 0 else a / b\n```",
}

_CODE_BUGGY: dict[str, str] = {
    "code-01": "```python\ndef fibonacci(n: int) -> int:\n    return 0 if n <= 0 else (1 if n == 1 else fibonacci(n-1)+fibonacci(n-2))\n```",
    "code-03": "```python\ndef merge_intervals(intervals: list[list[int]]) -> list[list[int]]:\n    return sorted(intervals)\n```",
    "code-05": "```python\ndef flatten(nested: list) -> list:\n    out: list = []\n    for item in nested:\n        if isinstance(item, (list, tuple)):\n            out.extend(flatten(list(item)))\n        else:\n            out.append(item)\n    return out\n```",
    "code-06": "```python\nimport math\ndef gcd_list(nums: list[int]) -> int:\n    return math.gcd(*nums)\n```",
    "code-07": "```python\ndef balanced_brackets(s: str) -> bool:\n    return s.count('(') == s.count(')')\n```",
    "code-08": "```python\ndef rle_encode(s: str) -> str:\n    return ''.join(f'{c}1' for c in s)\n```",
    "code-09": "```python\ndef binary_search(nums: list[int], target: int) -> int:\n    for i, x in enumerate(nums):\n        if x == target:\n            return i\n    return 0\n```",
    "code-11": "```python\ndef chunk_list(items: list, size: int) -> list[list]:\n    return [items[i:i+size] for i in range(0, len(items), size)]\n```",
}

_FORMAT_CORRECT: dict[str, str] = {
    "fmt-01": '{"name":"Alice","age":30,"active":true}',
    "fmt-02": '{"id":"123e4567-e89b-12d3-a456-426614174000","date":"2026-12-24","total":19.99}',
    "fmt-03": '{"tags":["python","cli"]}',
    "fmt-04": '{"status":"ok","code":200}',
    "fmt-05": '{"contact":"alice@example.com","website":"https://example.com"}',
    "fmt-06": '{"items":[{"sku":"AB-123","qty":2}]}',
    "fmt-07": '{"mode":"strict","retries":2}',
    "fmt-08": '{"value":"abc"}',
    "fmt-09": '{"created_at":"2026-12-24T12:00:00Z","score":0.875}',
    "fmt-10": '{"user":{"id":7,"role":"admin","bio":null}}',
    "fmt-11": "[1, true, 0]",
    "fmt-12": '{"config":{"alpha":0.5}}',
}

_FORMAT_BAD: dict[str, str] = {
    "fmt-01": '{"name":"Alice","age":"30","active":true,"extra":1}',
    "fmt-02": '{"id":"not-a-uuid","date":"2026-02-30","total":19.999}',
    "fmt-03": '{"tags":["python","python"]}',
    "fmt-04": '{"status":"ok","code":true}',
    "fmt-05": '{"contact":"not-an-email","website":"example.com"}',
    "fmt-06": '{"items":[{"sku":"ab-123","qty":0}]}',
    "fmt-07": '{"mode":"loose","retries":2}',
    "fmt-08": '{"value":"abcd"}',
    "fmt-09": '{"created_at":"2026-12-24","score":1.5}',
    "fmt-10": '{"user":{"id":7,"role":"superadmin","bio":123}}',
    "fmt-11": "[1, 1, 0]",
    "fmt-12": '{"config":{}}',
}


def _identify_item(prompt: str, item_id: str | None) -> str:
    if item_id:
        return item_id
    low = prompt.lower()
    checks: list[tuple[str, str]] = [
        ("17 * 23 + 14", "math-01"),
        ("3/4 + 5/6 - 1/2", "math-02"),
        ("3x - 7 = 2x + 5", "math-03"),
        ("180 km in 2.5", "math-04"),
        ("15% of 240", "math-05"),
        ("\\sqrt{72}", "math-06"),
        ("(x - 3)(x + 3)", "math-07"),
        ("first 20 positive", "math-08"),
        ("x^2 - 5x + 6", "math-09"),
        ("(2^5 * 3^2) / 16", "math-10"),
        ("perimeter 34", "math-11"),
        ("0.125 * 64", "math-12"),
        ("3 books be chosen from 7", "math-13"),
        ("2^10 - 1", "math-14"),
        ("x + y = 11", "math-15"),
        ("`fibonacci(", "code-01"),
        ("`is_palindrome(", "code-02"),
        ("`merge_intervals(", "code-03"),
        ("`two_sum(", "code-04"),
        ("`flatten(", "code-05"),
        ("`gcd_list(", "code-06"),
        ("`balanced_brackets(", "code-07"),
        ("`rle_encode(", "code-08"),
        ("`binary_search(", "code-09"),
        ("`unique_preserve_order(", "code-10"),
        ("`chunk_list(", "code-11"),
        ("`safe_div(", "code-12"),
        ("alice, 30, true", "fmt-01"),
        ("123e4567-e89b-12d3", "fmt-02"),
        ("tags python and cli", "fmt-03"),
        ("status (enum: ok", "fmt-04"),
        ("alice@example.com", "fmt-05"),
        ("ab-123 qty 2", "fmt-06"),
        ("constant 'strict'", "fmt-07"),
        ("oneof: integer >= 10", "fmt-08"),
        ("2026-12-24t12:00:00z", "fmt-09"),
        ("bio null", "fmt-10"),
        ("[1, true, 0]", "fmt-11"),
        ('{"alpha": 0.5}', "fmt-12"),
    ]
    for needle, key in checks:
        if needle in low:
            return key
    return ""


def _generate_answer(profile: str, prompt: str, item_id: str | None) -> str:
    key = _identify_item(prompt, item_id)
    if key.startswith("math-"):
        idx = int(key.split("-")[1])
        if profile in ("q8_accurate", "fp16_slow"):
            return _MATH_CORRECT[key]
        if profile == "lora_coder":
            return _MATH_WRONG[key] if idx in (6, 9, 13) else _MATH_CORRECT[key]
        if profile == "q6_balanced":
            return _MATH_WRONG[key] if idx in (2, 6, 7, 9, 13) else _MATH_CORRECT[key]
        if profile == "q4_fast":
            return _MATH_WRONG[key] if idx in (1, 2, 3, 5, 6, 7, 9, 11, 13) else _MATH_CORRECT[key]
        return _MATH_WRONG[key]
    if key.startswith("code-"):
        idx = int(key.split("-")[1])
        if profile == "flaky_broken":
            if idx == 1:
                return "```python\ndef fibonacci(n: int) -> int:\n    while True:\n        pass\n```"
            return "```python\ndef broken(:\n    pass\n```"
        if profile in ("lora_coder", "fp16_slow"):
            return _CODE_SOLUTIONS[key]
        if profile == "q8_accurate":
            return _CODE_BUGGY[key] if idx == 5 and key in _CODE_BUGGY else _CODE_SOLUTIONS[key]
        if profile == "q6_balanced":
            return _CODE_BUGGY[key] if idx in (3, 5, 7) and key in _CODE_BUGGY else _CODE_SOLUTIONS[key]
        if profile == "q4_fast":
            return _CODE_BUGGY[key] if idx in (1, 3, 5, 7, 8, 9, 11) and key in _CODE_BUGGY else _CODE_SOLUTIONS[key]
        return _CODE_SOLUTIONS[key]
    if key.startswith("fmt-"):
        idx = int(key.split("-")[1])
        if profile == "flaky_broken":
            return '{"broken": [1, 2'
        if profile in ("q8_accurate", "fp16_slow"):
            return _FORMAT_CORRECT[key]
        if profile == "lora_coder":
            if idx == 11:
                return _FORMAT_BAD[key]
            return _FORMAT_CORRECT[key]
        if profile == "q6_balanced":
            if idx in (2, 5):
                return f"```json\n{_FORMAT_CORRECT[key]}\n```"
            if idx == 8:
                return _FORMAT_BAD[key]
            return _FORMAT_CORRECT[key]
        if profile == "q4_fast":
            if idx in (1, 2, 3, 4, 6, 7, 11):
                return _FORMAT_BAD[key]
            return _FORMAT_CORRECT[key]
        return _FORMAT_CORRECT[key]
    return "OK"


def _tokenize_simple(text: str) -> list[str]:
    if not text:
        return [" "]
    out: list[str] = []
    cur = ""
    for ch in text:
        cur += ch
        if ch in (" ", "\n", ",", ".", ":", ";") or len(cur) >= 6:
            out.append(cur)
            cur = ""
    if cur:
        out.append(cur)
    return out


class MockState:
    def __init__(self, cfg: MockConfig) -> None:
        self.cfg = cfg
        self.lock = threading.Lock()
        self.health_calls = 0
        self.inference_calls = 0
        self.first_request = True
        self.helper_proc: subprocess.Popen[bytes] | None = None

    def next_health_is_503(self) -> bool:
        with self.lock:
            self.health_calls += 1
            return self.health_calls <= self.cfg.health_503_count

    def record_inference(self) -> tuple[int, bool]:
        with self.lock:
            self.inference_calls += 1
            is_first = self.first_request
            self.first_request = False
            return self.inference_calls, is_first


def _make_handler(state: MockState) -> type[BaseHTTPRequestHandler]:
    prof = _PROFILES.get(state.cfg.profile, _PROFILES["q6_balanced"])

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: Any) -> None:
            return

        def _send_json(self, status: int, payload: dict[str, Any]) -> None:
            raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(raw)
            self.wfile.flush()

        def _read_json_body(self) -> dict[str, Any]:
            cl = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(cl) if cl > 0 else b"{}"
            obj = json.loads(raw.decode("utf-8"))
            return obj if isinstance(obj, dict) else {}

        def _fault_override(self, name: str, default: str = "") -> str:
            return self.headers.get(f"X-Mock-{name}", default)

        def do_GET(self) -> None:
            if self.path.startswith("/health"):
                if state.next_health_is_503():
                    self._send_json(503, {"status": "loading model"})
                else:
                    self._send_json(200, {"status": "ok", "profile": state.cfg.profile})
                return
            if self.path.startswith("/v1/models"):
                self._send_json(
                    200,
                    {"object": "list", "data": [{"id": state.cfg.profile, "object": "model"}]},
                )
                return
            self._send_json(404, {"error": "not found"})

        def do_POST(self) -> None:
            req_num, is_first = state.record_inference()
            if state.cfg.fail_after_n > 0 and req_num >= state.cfg.fail_after_n:
                # Simulation crash brutal type SIGKILL/OOM.
                os._exit(137)

            err_code_hdr = self._fault_override("Http-Error", str(state.cfg.http_error_code))
            err_code = int(err_code_hdr) if err_code_hdr.isdigit() else 0
            if err_code >= 400:
                self._send_json(err_code, {"error": f"injected http {err_code}"})
                return

            malformed = state.cfg.malformed_json or self._fault_override("Malformed-Json") == "1"
            if malformed:
                raw = b'{"choices": [broken json'
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.send_header("Connection", "close")
                self.end_headers()
                self.wfile.write(raw)
                self.wfile.flush()
                return

            try:
                body = self._read_json_body()
            except (ValueError, UnicodeDecodeError):
                self._send_json(400, {"error": "invalid json request"})
                return

            extra_cold = state.cfg.cold_start_extra_ms if is_first else 0
            ttft_ms = float(prof["ttft_ms"]) * state.cfg.token_delay_scale + extra_cold
            tok_ms = float(prof["tok_ms"]) * state.cfg.token_delay_scale

            if self.path.startswith("/v1/chat/completions"):
                self._handle_chat(body, ttft_ms, tok_ms)
                return
            if self.path.startswith("/v1/completions"):
                self._handle_completions(body, ttft_ms, tok_ms)
                return
            if self.path.startswith("/completion"):
                self._handle_native_completion(body, ttft_ms, tok_ms)
                return
            self._send_json(404, {"error": "unknown endpoint"})

        def _handle_chat(self, body: dict[str, Any], ttft_ms: float, tok_ms: float) -> None:
            messages = body.get("messages", [])
            prompt = ""
            if isinstance(messages, list):
                for m in reversed(messages):
                    if isinstance(m, dict) and m.get("role") == "user":
                        prompt = str(m.get("content", ""))
                        break
            item_id = self.headers.get("X-Mock-Item-Id")
            answer = _generate_answer(state.cfg.profile, prompt, item_id)
            max_tokens = body.get("max_tokens")
            stop_list = body.get("stop") or []
            if isinstance(stop_list, str):
                stop_list = [stop_list]
            for st in stop_list:
                if isinstance(st, str) and st and st in answer:
                    answer = answer.split(st, 1)[0]
            chunks = _tokenize_simple(answer)
            finish_reason = "stop"
            if isinstance(max_tokens, int) and max_tokens > 0 and len(chunks) > max_tokens:
                chunks = chunks[:max_tokens]
                finish_reason = "length"
            prompt_tokens = max(1, len(_tokenize_simple(prompt)))
            prompt_ms = max(2.0, prompt_tokens * 0.4)
            gen_ms = max(1.0, len(chunks) * tok_ms)
            timings = {
                "prompt_n": prompt_tokens,
                "prompt_ms": prompt_ms,
                "prompt_per_second": prompt_tokens / (prompt_ms / 1000.0),
                "predicted_n": len(chunks),
                "predicted_ms": gen_ms,
                "predicted_per_second": len(chunks) / (gen_ms / 1000.0),
            }
            stream = bool(body.get("stream", False))
            truncate = state.cfg.truncate_sse or self._fault_override("Truncate-Sse") == "1"
            stall_after = int(self._fault_override("Stall-After", str(state.cfg.stall_after_tokens)) or "0")

            if not stream:
                time.sleep((ttft_ms + gen_ms * 0.15) / 1000.0)
                self._send_json(
                    200,
                    {
                        "id": "chatcmpl-mock",
                        "object": "chat.completion",
                        "model": state.cfg.profile,
                        "choices": [
                            {
                                "index": 0,
                                "message": {"role": "assistant", "content": "".join(chunks)},
                                "finish_reason": finish_reason,
                            }
                        ],
                        "usage": {
                            "prompt_tokens": prompt_tokens,
                            "completion_tokens": len(chunks),
                            "total_tokens": prompt_tokens + len(chunks),
                        },
                        "timings": timings,
                    },
                )
                return

            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "close")
            self.end_headers()
            time.sleep(ttft_ms / 1000.0)
            try:
                for idx, tok in enumerate(chunks, start=1):
                    ev = {
                        "id": "chatcmpl-mock",
                        "object": "chat.completion.chunk",
                        "choices": [{"index": 0, "delta": {"content": tok}, "finish_reason": None}],
                    }
                    self.wfile.write(f"data: {json.dumps(ev, ensure_ascii=False)}\n\n".encode())
                    self.wfile.flush()
                    if stall_after > 0 and idx >= stall_after:
                        time.sleep(state.cfg.stall_ms / 1000.0)
                    if truncate and idx >= max(1, len(chunks) // 2):
                        return
                    time.sleep(min(0.015, tok_ms / 1000.0))
                final_ev = {
                    "id": "chatcmpl-mock",
                    "object": "chat.completion.chunk",
                    "choices": [{"index": 0, "delta": {}, "finish_reason": finish_reason}],
                    "usage": {
                        "prompt_tokens": prompt_tokens,
                        "completion_tokens": len(chunks),
                        "total_tokens": prompt_tokens + len(chunks),
                    },
                    "timings": timings,
                }
                self.wfile.write(f"data: {json.dumps(final_ev, ensure_ascii=False)}\n\n".encode())
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()
            except BrokenPipeError:
                return

        def _compute_logprobs(self, prompt: str) -> tuple[list[str], list[float | None]]:
            tokens = _tokenize_simple(prompt)
            base_nll = float(prof["base_nll"])
            out_lp: list[float | None] = []
            for idx, tok in enumerate(tokens):
                if idx == 0:
                    out_lp.append(None)  # BOS sans logprob précédent
                    continue
                h = int(hashlib.sha256(f"{state.cfg.profile}:{idx}:{tok}".encode()).hexdigest()[:8], 16)
                jitter = ((h % 1000) / 1000.0 - 0.5) * 0.6
                nll = max(0.05, base_nll + jitter)
                out_lp.append(-round(nll, 6))
            mode = self._fault_override("Bad-Logprobs", state.cfg.bad_logprobs)
            if mode == "nan":
                out_lp = [None, float("nan"), -0.5]
                tokens = tokens[:3] if len(tokens) >= 3 else ["a", "b", "c"]
            elif mode == "positive":
                out_lp = [None, 0.42, -0.5]
                tokens = tokens[:3] if len(tokens) >= 3 else ["a", "b", "c"]
            elif mode == "truncated":
                out_lp = out_lp[: max(1, len(out_lp) // 2)]
            return tokens, out_lp

        def _handle_completions(self, body: dict[str, Any], ttft_ms: float, tok_ms: float) -> None:
            del tok_ms
            prompt = str(body.get("prompt", ""))
            time.sleep(min(0.08, ttft_ms / 1000.0))
            mode = self._fault_override("Bad-Logprobs", state.cfg.bad_logprobs)
            tokens, out_lp = self._compute_logprobs(prompt)
            choice: dict[str, Any] = {
                "index": 0,
                "text": prompt if body.get("echo") else "ok",
                "finish_reason": "stop",
            }
            if mode != "missing":
                choice["logprobs"] = {
                    "tokens": tokens,
                    "token_logprobs": out_lp,
                }
            # Allow JSON encoding even if NaN test mode is active.
            raw = json.dumps(
                {
                    "id": "cmpl-mock",
                    "object": "text_completion",
                    "model": state.cfg.profile,
                    "choices": [choice],
                    "usage": {"prompt_tokens": len(tokens), "completion_tokens": 0, "total_tokens": len(tokens)},
                    "timings": {
                        "prompt_n": len(tokens),
                        "prompt_ms": max(1.0, len(tokens) * 0.5),
                        "predicted_n": 0,
                        "predicted_ms": 0.0,
                    },
                },
                allow_nan=True,
            ).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(raw)
            self.wfile.flush()

        def _handle_native_completion(self, body: dict[str, Any], ttft_ms: float, tok_ms: float) -> None:
            del tok_ms
            prompt = str(body.get("prompt", ""))
            time.sleep(min(0.08, ttft_ms / 1000.0))
            tokens, out_lp = self._compute_logprobs(prompt)
            completion_probs = [
                {
                    "tok_str": tok,
                    "probs": [
                        {
                            "tok_str": tok,
                            "prob": (0.0 if lp is None or not math.isfinite(lp) else math.exp(min(0.0, lp))),
                        }
                    ],
                }
                for tok, lp in zip(tokens, out_lp, strict=False)
            ]
            self._send_json(
                200,
                {
                    "content": "",
                    "stop": True,
                    "completion_probabilities": completion_probs,
                    "timings": {"prompt_n": len(tokens), "prompt_ms": max(1.0, len(tokens) * 0.5)},
                },
            )

    return Handler


def _build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Serveur HTTP mock OpenAI/llama.cpp pour llamabench")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8080)
    p.add_argument("--profile", default="q6_balanced")
    p.add_argument("--startup-delay-ms", type=int, default=0)
    p.add_argument("--health-503-count", type=int, default=0)
    p.add_argument("--cold-start-extra-ms", type=int, default=0)
    p.add_argument("--fail-after-n", type=int, default=0)
    p.add_argument("--truncate-sse", action="store_true")
    p.add_argument("--stall-after-tokens", type=int, default=0)
    p.add_argument("--stall-ms", type=int, default=1200)
    p.add_argument("--malformed-json", action="store_true")
    p.add_argument("--http-error-code", type=int, default=0)
    p.add_argument("--spawn-helper-child", action="store_true")
    p.add_argument("--bad-logprobs", default="")
    p.add_argument("--token-delay-scale", type=float, default=1.0)
    p.add_argument("--stderr-spam-kb", type=int, default=0)
    p.add_argument("--exit-immediately", type=int, default=-1)
    # Ignore gracefully common llama-server flags if forwarded.
    p.add_argument("--model", default="")
    p.add_argument("--ctx-size", default="")
    p.add_argument("--n-gpu-layers", default="")
    return p


def main(argv: list[str] | None = None) -> int:
    args = _build_arg_parser().parse_args(argv)
    if args.exit_immediately >= 0:
        sys.stderr.write("mock_server: simulated immediate crash\n")
        sys.stderr.flush()
        return int(args.exit_immediately)

    if args.stderr_spam_kb > 0:
        chunk = "L" * 1023 + "\n"
        for _ in range(args.stderr_spam_kb):
            sys.stderr.write(chunk)
        sys.stderr.flush()

    cfg = MockConfig(
        host=args.host,
        port=args.port,
        profile=args.profile,
        startup_delay_ms=args.startup_delay_ms,
        health_503_count=args.health_503_count,
        cold_start_extra_ms=args.cold_start_extra_ms,
        fail_after_n=args.fail_after_n,
        truncate_sse=bool(args.truncate_sse),
        stall_after_tokens=args.stall_after_tokens,
        stall_ms=args.stall_ms,
        malformed_json=bool(args.malformed_json),
        http_error_code=args.http_error_code,
        spawn_helper_child=bool(args.spawn_helper_child),
        bad_logprobs=args.bad_logprobs,
        token_delay_scale=max(0.01, float(args.token_delay_scale)),
        stderr_spam_kb=args.stderr_spam_kb,
    )
    state = MockState(cfg)

    if cfg.spawn_helper_child:
        # Enfant témoin pour vérifier la terminaison du groupe de processus (PGID) anti-zombie.
        state.helper_proc = subprocess.Popen(
            [sys.executable, "-c", "import time; time.sleep(120)"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        sys.stderr.write(f"HELPER_PID={state.helper_proc.pid}\n")
        sys.stderr.flush()

    if cfg.startup_delay_ms > 0:
        time.sleep(cfg.startup_delay_ms / 1000.0)

    server = ThreadingHTTPServer((cfg.host, cfg.port), _make_handler(state))
    actual_port = int(server.server_address[1])
    stop_event = threading.Event()

    def _handle_sig(_signum: int, _frame: Any) -> None:
        stop_event.set()
        threading.Thread(target=server.shutdown, daemon=True).start()

    signal.signal(signal.SIGTERM, _handle_sig)
    signal.signal(signal.SIGINT, _handle_sig)

    sys.stdout.write(f"MOCK_READY port={actual_port} profile={cfg.profile}\n")
    sys.stdout.flush()

    try:
        server.serve_forever(poll_interval=0.05)
    finally:
        server.server_close()
        if state.helper_proc is not None and state.helper_proc.poll() is None:
            state.helper_proc.terminate()
            try:
                state.helper_proc.wait(timeout=1.0)
            except subprocess.TimeoutExpired:
                state.helper_proc.kill()
                state.helper_proc.wait(timeout=1.0)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
