"""Tests [CRITIC] des boucles 17-19 et 21 : sandbox Python, extraction, mutation d'état et nettoyage /tmp."""

from __future__ import annotations

import asyncio
import glob

from llamabench.tasks.code_gen import extract_python_code, run_code_in_sandbox


def test_extract_python_code_variants() -> None:
    multi = """Explanation first:
```python
def helper():
    return 1
```
Final answer:
```python
def solve(x):
    return x * 2
```
"""
    assert "def solve" in extract_python_code(multi, entry_point="solve")
    assert "def helper" in extract_python_code(multi, entry_point="helper")
    truncated = "```python\ndef broken_fence(x):\n    return x + 1\n"
    assert "def broken_fence" in extract_python_code(truncated)


def test_sandbox_valid_code_and_safe_stdlib() -> None:
    code = """
import math, collections, itertools, re, heapq
def solve(words):
    c = collections.Counter(re.sub(r'[^a-z]', '', w.lower()) for w in words)
    return (math.gcd(12, 18), c['ab'], list(itertools.islice(range(5), 2)), heapq.nsmallest(1, [3, 1, 2])[0])
"""
    tests = [
        "assert solve(['ab', 'AB!']) == (6, 2, [0, 1], 1)",
        "assert solve([]) == (6, 0, [0, 1], 1)",
    ]
    res = asyncio.run(run_code_in_sandbox(code, tests))
    assert res.passed, f"Sandbox valid code failed: {res}"
    assert res.tests_passed == 2 and res.tests_total == 2


def test_sandbox_partial_pass_state_isolation_and_tmp_cleanup() -> None:
    before = set(glob.glob("/tmp/llamabench_sandbox_*"))
    code = """
X = 0
def bump():
    global X
    X += 1
    return X
def bad_repr():
    class Unserializable:
        def __repr__(self):
            return 'éàπ' * 200
    raise RuntimeError(Unserializable())
"""
    tests = [
        "assert bump() == 1",
        "assert bump() == 1",  # Doit rester isolé si namespace copié (variable int immuable)
        "assert False, 'fail'",
        "bad_repr()",
    ]
    res = asyncio.run(run_code_in_sandbox(code, tests))
    assert not res.passed
    assert res.tests_passed == 1 and res.tests_total == 4
    after = set(glob.glob("/tmp/llamabench_sandbox_*"))
    assert after == before
