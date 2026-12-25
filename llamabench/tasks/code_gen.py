"""Suite B : génération de code Python exécutée dans un sous-processus sandboxé isolé."""

from __future__ import annotations

import ast
import asyncio
import contextlib
import json
import math
import os
import re
import secrets
import shutil
import signal
import sys
import tempfile
import time
from dataclasses import dataclass
from typing import Any

from llamabench.tasks import DATA_DIR, BaseTask
from llamabench.types import (
    ErrorCategory,
    EvaluationResult,
    InferenceRunner,
    ItemStatus,
    SamplingParams,
    TaskItem,
    TaskSelection,
)

# Sémaphore global bornant le nombre de sandboxes Python concurrentes.
_SANDBOX_CONCURRENCY = 4
_SEMAPHORE_MAP: dict[int, asyncio.Semaphore] = {}

_FENCE_RE = re.compile(r"```([a-zA-Z0-9_+-]*)\s*\n(.*?)```", re.DOTALL)
_UNCLOSED_FENCE_RE = re.compile(r"```(?:python|py)?\s*\n(.*)\Z", re.DOTALL | re.IGNORECASE)

# Script harnais autonome exécuté via `sys.executable -I -S?` (sans -S pour conserver stdlib sûre).
# Le verdict JSON est écrit sur un descripteur de fichier pipe dédié avec nonce aléatoire.
_HARNESS_SOURCE = r'''
import builtins
import io
import json
import os
import resource
import sys
import time
import traceback

def _apply_limits(cpu_s: int, mem_mb: int) -> None:
    try:
        resource.setrlimit(resource.RLIMIT_CPU, (cpu_s, cpu_s))
    except (ValueError, OSError):
        pass
    mem_bytes = mem_mb * 1024 * 1024
    try:
        resource.setrlimit(resource.RLIMIT_AS, (mem_bytes, mem_bytes))
    except (ValueError, OSError):
        pass
    try:
        resource.setrlimit(resource.RLIMIT_FSIZE, (1024 * 1024, 1024 * 1024))
    except (ValueError, OSError):
        pass
    try:
        resource.setrlimit(resource.RLIMIT_NOFILE, (64, 64))
    except (ValueError, OSError):
        pass

_BLOCKED_MODULES = frozenset({
    "subprocess", "socket", "ctypes", "urllib", "http", "ftplib", "smtplib",
    "multiprocessing", "signal", "pty", "shutil", "webbrowser", "asyncio",
    "ssl", "xmlrpc", "importlib",
})

_BLOCKED_EVENTS = (
    "subprocess.Popen",
    "os.system",
    "os.fork",
    "os.forkpty",
    "os.posix_spawn",
    "os.exec",
    "os.spawn",
    "os.remove",
    "os.unlink",
    "os.rename",
    "os.rmdir",
    "os.mkdir",
    "os.chmod",
    "os.chown",
    "os.kill",
    "socket.",
    "ctypes.dlopen",
    "ctypes.dlsym",
    "shutil.",
    "urllib.",
    "http.client.",
)

def _run() -> None:
    fd_num = int(sys.argv[1])
    nonce = sys.argv[2]
    cpu_s = int(sys.argv[3])
    mem_mb = int(sys.argv[4])
    sandbox_dir = os.path.realpath(sys.argv[5])
    payload_path = sys.argv[6]

    # Ouvre le pipe de verdict puis retire immédiatement les secrets de argv.
    verdict_stream = os.fdopen(fd_num, "wb", closefd=True)
    sys.argv[:] = ["<sandbox>"]

    with open(payload_path, "r", encoding="utf-8") as fh:
        payload = json.load(fh)
    code_src = payload["code"]
    tests = payload["tests"]

    _orig_import = builtins.__import__
    _active = False

    def _safe_import(name, globals=None, locals=None, fromlist=(), level=0):
        if _active:
            root = name.split(".", 1)[0]
            if root in _BLOCKED_MODULES:
                raise PermissionError(f"Import interdit en sandbox: {root}")
        return _orig_import(name, globals, locals, fromlist, level)

    def _audit(event, args):
        if not _active:
            return
        for prefix in _BLOCKED_EVENTS:
            if event == prefix or (prefix.endswith(".") and event.startswith(prefix)):
                raise PermissionError(f"Action interdite en sandbox: {event}")
        if event == "open" and args:
            target = args[0]
            mode = args[1] if len(args) > 1 else "r"
            if isinstance(target, int):
                raise PermissionError("Ouverture par FD entier interdite en sandbox")
            mode_s = str(mode)
            if any(flag in mode_s for flag in ("w", "a", "x", "+")):
                raise PermissionError("Écriture disque interdite en sandbox")
            try:
                real = os.path.realpath(os.fsdecode(target))
            except Exception:
                raise PermissionError("Chemin open() invalide en sandbox")
            if not (real == sandbox_dir or real.startswith(sandbox_dir + os.sep)):
                raise PermissionError(f"Lecture hors sandbox interdite: {real}")

    def _send(obj: dict) -> None:
        obj["_nonce"] = nonce
        raw = json.dumps(obj, ensure_ascii=True).encode("utf-8")
        if len(raw) > 65536:
            obj["details"] = obj.get("details", [])[:5]
            obj["error"] = str(obj.get("error", ""))[:1000]
            raw = json.dumps(obj, ensure_ascii=True).encode("utf-8")
        verdict_stream.write(raw)
        verdict_stream.flush()
        verdict_stream.close()

    # Pré-compile et applique les limites + audit hook juste avant exécution non fiable.
    try:
        compiled_code = compile(code_src, "<candidate>", "exec")
    except SyntaxError as exc:
        _send({
            "passed": False,
            "tests_passed": 0,
            "tests_total": len(tests),
            "termination_reason": "syntax_error",
            "error": f"SyntaxError ligne {exc.lineno}: {exc.msg}"[:500],
            "details": [],
            "execution_ms": 0.0,
        })
        return

    compiled_tests = []
    for i, t_src in enumerate(tests):
        compiled_tests.append(compile(t_src, f"<test_{i}>", "exec"))

    # Pré-importe les modules stdlib sûrs avant d'activer l'audit hook sur open()
    # afin que `import heapq` etc. fonctionnent sans affaiblir le blocage des lectures disque.
    for _mod in (
        "bisect", "collections", "copy", "dataclasses", "decimal", "enum",
        "fractions", "functools", "heapq", "itertools", "math", "operator",
        "re", "statistics", "string", "typing",
    ):
        try:
            _orig_import(_mod)
        except Exception:
            pass

    # Redirige stdout/stderr du code candidat vers des tampons jetables pour éviter tout blocage pipe.
    sys.stdout = io.StringIO()
    sys.stderr = io.StringIO()
    _apply_limits(cpu_s, mem_mb)
    builtins.__import__ = _safe_import
    sys.addaudithook(_audit)
    _active = True

    t0 = time.monotonic_ns()
    base_ns = {"__name__": "__sandbox__"}
    try:
        exec(compiled_code, base_ns, base_ns)
    except MemoryError:
        _active = False
        _send({
            "passed": False,
            "tests_passed": 0,
            "tests_total": len(tests),
            "termination_reason": "memory_error",
            "error": "MemoryError lors du chargement du code candidat",
            "details": [],
            "execution_ms": (time.monotonic_ns() - t0) / 1_000_000.0,
        })
        return
    except BaseException as exc:
        _active = False
        tb = traceback.format_exc(limit=4)
        _send({
            "passed": False,
            "tests_passed": 0,
            "tests_total": len(tests),
            "termination_reason": "import_or_exec_error",
            "error": f"{type(exc).__name__}: {exc}"[:400] + "\n" + tb[-400:],
            "details": [],
            "execution_ms": (time.monotonic_ns() - t0) / 1_000_000.0,
        })
        return

    tests_passed = 0
    details = []
    for idx, c_test in enumerate(compiled_tests):
        # Isole un minimum l'espace local par test tout en ré-exécutant dans un namespace copié.
        test_ns = dict(base_ns)
        try:
            exec(c_test, test_ns, test_ns)
            tests_passed += 1
            details.append({"index": idx, "passed": True, "error": ""})
        except MemoryError:
            details.append({"index": idx, "passed": False, "error": "MemoryError"})
            break
        except BaseException as exc:
            err_msg = f"{type(exc).__name__}: {exc}"
            details.append({"index": idx, "passed": False, "error": err_msg[:300]})

    _active = False
    elapsed_ms = (time.monotonic_ns() - t0) / 1_000_000.0
    reason = "ok" if tests_passed == len(tests) else "assertion_failed"
    _send({
        "passed": tests_passed == len(tests) and len(tests) > 0,
        "tests_passed": tests_passed,
        "tests_total": len(tests),
        "termination_reason": reason,
        "error": "" if reason == "ok" else (details[-1]["error"] if details else "failed"),
        "details": details,
        "execution_ms": elapsed_ms,
    })

if __name__ == "__main__":
    _run()
'''


@dataclass(frozen=True, slots=True)
class SandboxResult:
    passed: bool
    tests_passed: int
    tests_total: int
    termination_reason: str
    error: str
    details: tuple[dict[str, Any], ...]
    execution_ms: float


def _get_semaphore() -> asyncio.Semaphore:
    loop = asyncio.get_running_loop()
    key = id(loop)
    sem = _SEMAPHORE_MAP.get(key)
    if sem is None:
        sem = asyncio.Semaphore(_SANDBOX_CONCURRENCY)
        _SEMAPHORE_MAP[key] = sem
    return sem


def extract_python_code(text: str, *, entry_point: str | None = None) -> str:
    """Extrait le bloc de code Python pertinent (supporte multi-blocs et balises tronquées)."""
    if not text or not text.strip():
        return ""
    matches = _FENCE_RE.findall(text)
    candidates: list[str] = []
    for lang, body in matches:
        if lang.strip().lower() in ("", "python", "py", "python3"):
            candidates.append(body.strip())
    if candidates:
        if entry_point:
            for cand in reversed(candidates):
                if f"def {entry_point}" in cand or f"class {entry_point}" in cand:
                    return cand
        for cand in reversed(candidates):
            if "def " in cand or "class " in cand:
                return cand
        return candidates[-1]
    unclosed = _UNCLOSED_FENCE_RE.search(text)
    if unclosed:
        return unclosed.group(1).strip()
    return text.strip()


def _check_static_syntax(code: str) -> str | None:
    if not code.strip():
        return "Code Python vide"
    try:
        ast.parse(code)
    except SyntaxError as exc:
        return f"SyntaxError ligne {exc.lineno}: {exc.msg}"
    return None


async def run_code_in_sandbox(
    code: str,
    tests: list[str],
    *,
    timeout_s: float = 3.0,
    memory_limit_mb: int = 512,
) -> SandboxResult:
    """Exécute ``code`` contre ``tests`` dans un sous-processus isolé avec pipe FD dédié."""
    if not tests:
        return SandboxResult(False, 0, 0, "no_tests", "Aucun test unitaire défini", (), 0.0)
    syntax_err = _check_static_syntax(code)
    if syntax_err is not None:
        return SandboxResult(False, 0, len(tests), "syntax_error", syntax_err, (), 0.0)

    sem = _get_semaphore()
    async with sem:
        tmpdir = tempfile.mkdtemp(prefix="llamabench_sandbox_")
        read_fd = -1
        write_fd = -1
        proc: asyncio.subprocess.Process | None = None
        start_ns = time.monotonic_ns()
        try:
            harness_path = os.path.join(tmpdir, "_harness.py")
            payload_path = os.path.join(tmpdir, "_payload.json")
            with open(harness_path, "w", encoding="utf-8") as fh:
                fh.write(_HARNESS_SOURCE)
            with open(payload_path, "w", encoding="utf-8") as fh:
                json.dump({"code": code, "tests": tests}, fh, ensure_ascii=True)

            read_fd, write_fd = os.pipe()
            os.set_inheritable(write_fd, True)
            nonce = secrets.token_hex(16)
            cpu_limit = max(1, math.ceil(timeout_s) + 1)
            env = {
                "PATH": "",
                "HOME": tmpdir,
                "TMPDIR": tmpdir,
                "PYTHONNOUSERSITE": "1",
                "PYTHONDONTWRITEBYTECODE": "1",
            }
            cmd = [
                sys.executable,
                "-I",
                harness_path,
                str(write_fd),
                nonce,
                str(cpu_limit),
                str(memory_limit_mb),
                tmpdir,
                payload_path,
            ]
            proc = await asyncio.create_subprocess_exec(
                *cmd,
                stdin=asyncio.subprocess.DEVNULL,
                stdout=asyncio.subprocess.DEVNULL,
                stderr=asyncio.subprocess.DEVNULL,
                cwd=tmpdir,
                env=env,
                start_new_session=True,
                pass_fds=(write_fd,),
            )
            # Ferme immédiatement le côté écriture dans le parent pour recevoir EOF si l'enfant meurt.
            os.close(write_fd)
            write_fd = -1

            try:
                await asyncio.wait_for(proc.wait(), timeout=timeout_s)
            except TimeoutError:
                with contextlib.suppress(ProcessLookupError, PermissionError):
                    os.killpg(proc.pid, signal.SIGKILL)
                with contextlib.suppress(TimeoutError):
                    await asyncio.wait_for(proc.wait(), timeout=2.0)
                elapsed_ms = (time.monotonic_ns() - start_ns) / 1_000_000.0
                return SandboxResult(
                    passed=False,
                    tests_passed=0,
                    tests_total=len(tests),
                    termination_reason="timeout",
                    error=f"Timeout sandbox après {timeout_s:.2f}s (process group tué)",
                    details=(),
                    execution_ms=elapsed_ms,
                )
            finally:
                with contextlib.suppress(ProcessLookupError, PermissionError):
                    os.killpg(proc.pid, signal.SIGKILL)

            # Lecture bornée depuis le pipe verdict dédié.
            chunks = bytearray()
            os.set_blocking(read_fd, False)
            while len(chunks) < 131072:
                try:
                    part = os.read(read_fd, 8192)
                except BlockingIOError:
                    break
                if not part:
                    break
                chunks.extend(part)
            elapsed_ms = (time.monotonic_ns() - start_ns) / 1_000_000.0
            if not chunks:
                return SandboxResult(
                    passed=False,
                    tests_passed=0,
                    tests_total=len(tests),
                    termination_reason=f"process_exit_{proc.returncode}",
                    error=f"Aucun verdict reçu sur le pipe sécurisé (code={proc.returncode})",
                    details=(),
                    execution_ms=elapsed_ms,
                )
            try:
                data = json.loads(chunks.decode("utf-8", errors="strict"))
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                return SandboxResult(
                    passed=False,
                    tests_passed=0,
                    tests_total=len(tests),
                    termination_reason="corrupt_verdict",
                    error=f"Verdict JSON corrompu: {exc}",
                    details=(),
                    execution_ms=elapsed_ms,
                )
            if not isinstance(data, dict) or data.get("_nonce") != nonce:
                return SandboxResult(
                    passed=False,
                    tests_passed=0,
                    tests_total=len(tests),
                    termination_reason="spoofed_verdict",
                    error="Nonce de verdict invalide (tentative de spoofing détectée)",
                    details=(),
                    execution_ms=elapsed_ms,
                )
            details_raw = data.get("details", [])
            details = tuple(d for d in details_raw if isinstance(d, dict)) if isinstance(details_raw, list) else ()
            return SandboxResult(
                passed=bool(data.get("passed", False)),
                tests_passed=int(data.get("tests_passed", 0)),
                tests_total=int(data.get("tests_total", len(tests))),
                termination_reason=str(data.get("termination_reason", "unknown")),
                error=str(data.get("error", ""))[:1000],
                details=details,
                execution_ms=float(data.get("execution_ms", elapsed_ms)),
            )
        finally:
            if write_fd >= 0:
                with contextlib.suppress(OSError):
                    os.close(write_fd)
            if read_fd >= 0:
                with contextlib.suppress(OSError):
                    os.close(read_fd)
            if proc is not None and proc.returncode is None:
                with contextlib.suppress(ProcessLookupError, PermissionError):
                    os.killpg(proc.pid, signal.SIGKILL)
                with contextlib.suppress(TimeoutError):
                    await asyncio.wait_for(proc.wait(), timeout=1.0)
            shutil.rmtree(tmpdir, ignore_errors=True)


class CodeGenTask(BaseTask):
    """Suite B : génération de code Python exécuté en sandbox sous-processus."""

    name = "code_gen"
    default_dataset = DATA_DIR / "code_gen.jsonl"

    def __init__(self, *, timeout_s: float = 2.5, memory_limit_mb: int = 512) -> None:
        self.timeout_s = timeout_s
        self.memory_limit_mb = memory_limit_mb

    async def evaluate_item(
        self,
        runner: InferenceRunner,
        item: TaskItem,
        *,
        sampling: SamplingParams,
        selection: TaskSelection,
    ) -> EvaluationResult:
        del selection
        resp = await runner.chat_complete(
            item.prompt,
            system_prompt="Return ONLY clean Python code inside a ```python code block.",
            sampling=sampling,
            stream=True,
            item_id=item.item_id,
            task_name=self.name,
        )
        expected_name = str(item.expected or item.metadata.get("entry_point", ""))
        if resp.status != ItemStatus.COMPLETED:
            return EvaluationResult(
                item_id=item.item_id,
                task_name=self.name,
                prompt=item.prompt,
                expected=expected_name,
                output=resp.text,
                passed=False,
                score=0.0,
                status=resp.status,
                error_category=resp.error_category,
                error_message=resp.error_message,
                timings=resp.timings,
                diagnostics={"termination_reason": f"runner_{resp.error_category.value}"},
            )
        entry_point = str(item.metadata.get("entry_point", "")) or None
        tests = [str(t) for t in item.metadata.get("tests", [])]
        code = extract_python_code(resp.text, entry_point=entry_point)
        res = await run_code_in_sandbox(
            code,
            tests,
            timeout_s=self.timeout_s,
            memory_limit_mb=self.memory_limit_mb,
        )
        score = (res.tests_passed / res.tests_total) if res.tests_total > 0 else 0.0
        return EvaluationResult(
            item_id=item.item_id,
            task_name=self.name,
            prompt=item.prompt,
            expected=expected_name,
            output=resp.text,
            passed=res.passed,
            score=score,
            status=ItemStatus.COMPLETED,
            error_category=ErrorCategory.NONE,
            timings=resp.timings,
            diagnostics={
                "tests_passed": res.tests_passed,
                "tests_total": res.tests_total,
                "termination_reason": res.termination_reason,
                "sandbox_error": res.error,
                "execution_ms": round(res.execution_ms, 2),
                "details": list(res.details),
            },
        )
