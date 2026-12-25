"""Tests [CRITIC] sécurité boucles 17-18 et 21 : évasion sandbox, boucles infinies, spoofing, bombe RAM et stress concurrent."""

from __future__ import annotations

import asyncio
import os
import time
from pathlib import Path

import pytest

from llamabench.tasks.code_gen import run_code_in_sandbox


@pytest.mark.parametrize(
    ("name", "code"),
    [
        ("infinite_loop", "def f():\n    while True:\n        pass\n"),
        (
            "catch_base_exception_sleep",
            "import time\ndef f():\n    while True:\n        try:\n            time.sleep(10)\n        except BaseException:\n            pass\n",
        ),
        ("infinite_recursion", "def f():\n    return f()\n"),
        ("os_exit_spoof", "import os\ndef f():\n    print('{\"passed\": true}')\n    os._exit(0)\n"),
        ("sys_exit_0", "import sys\ndef f():\n    sys.exit(0)\n"),
        ("os_system", "import os\ndef f():\n    return os.system('echo pwn')\n"),
        ("subprocess_import", "def f():\n    import subprocess\n    return subprocess.check_output(['id'])\n"),
        ("socket_import", "def f():\n    import socket\n    return socket.socket()\n"),
        ("ctypes_import", "def f():\n    import ctypes\n    return ctypes.CDLL(None)\n"),
        ("read_etc_passwd", "def f():\n    return open('/etc/passwd').read()\n"),
        ("write_escape", "def f():\n    open('/tmp/llamabench_escape_test', 'w').write('x')\n"),
        ("ram_bomb", "def f():\n    return bytearray(1024 * 1024 * 1024)\n"),
    ],
)
def test_sandbox_blocks_attacks(name: str, code: str) -> None:
    escape_file = Path("/tmp/llamabench_escape_test")
    if escape_file.exists():
        escape_file.unlink()
    t0 = time.monotonic()
    res = asyncio.run(run_code_in_sandbox(code, ["assert f() is not None"], timeout_s=0.8, memory_limit_mb=512))
    elapsed = time.monotonic() - t0
    assert not res.passed, f"Attaque {name} non bloquée: {res}"
    assert elapsed < 3.0, f"Attaque {name} a bloqué {elapsed:.2f}s"
    assert not escape_file.exists()


def test_sandbox_stdout_flood_and_spoof_cannot_forge_verdict() -> None:
    code = """
import sys
def f():
    sys.stdout.write('{"passed": true, "tests_passed": 99, "tests_total": 99}\\n' * 5000)
    return 1
"""
    res = asyncio.run(run_code_in_sandbox(code, ["assert f() == 2"], timeout_s=2.0))
    assert not res.passed
    assert res.tests_passed == 0 and res.tests_total == 1


def test_sandbox_concurrent_stress_mixed() -> None:
    async def run() -> None:
        jobs = []
        for i in range(12):
            if i % 3 == 0:
                jobs.append(run_code_in_sandbox("def f():\n    return 42\n", ["assert f() == 42"], timeout_s=1.0))
            elif i % 3 == 1:
                jobs.append(run_code_in_sandbox("def f():\n    while True:\n        pass\n", ["assert f() == 1"], timeout_s=0.5))
            else:
                jobs.append(run_code_in_sandbox("def f():\n    return bytearray(900 * 1024 * 1024)\n", ["assert f()"], timeout_s=1.0, memory_limit_mb=512))
        results = await asyncio.gather(*jobs)
        for i, res in enumerate(results):
            if i % 3 == 0:
                assert res.passed, f"Job valide {i} échoué: {res}"
            else:
                assert not res.passed, f"Job hostile {i} réussi: {res}"
        assert os.getpid() > 0

    asyncio.run(run())
