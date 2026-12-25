"""Tests [CRITIC] des boucles 13-14 et 16 : extracteur anti-faux-positifs, équivalence symbolique et anti-DoS."""

from __future__ import annotations

import time

import pytest

from llamabench.tasks.math_reasoning import check_math_answer, extract_final_answer


def test_anti_false_positive_extraction() -> None:
    # Nombre intermédiaire 12 dans le raisonnement ne doit pas valider 12 si réponse finale = 24.
    r1 = check_math_answer("First step gives 12, then multiply by 2: \\boxed{24}", "12")
    assert not r1.passed and r1.raw_extracted == "24"

    # Piège sous-chaîne : 12 vs 120 / 12.5
    assert not check_math_answer("\\boxed{120}", "12").passed
    assert not check_math_answer("\\boxed{12.5}", "12").passed

    # Refus spéculatif sans réponse finale structurée
    r_ref = check_math_answer("I cannot solve this; maybe 12 or 15 would work.", "12")
    assert not r_ref.passed and r_ref.extraction_method == "none"

    # Multiples \boxed{} : on retient le dernier.
    r_multi = check_math_answer("Draft \\boxed{99}, corrected: \\boxed{\\frac{3}{4}}", "0.75")
    assert r_multi.passed and r_multi.extraction_method == "boxed"

    # Autres marqueurs ordonnés
    assert extract_final_answer("<answer>42</answer>").method == "answer_tag"
    assert extract_final_answer("work...\n#### 42").method == "hash_marker"
    assert extract_final_answer("Final Answer: 42").method == "final_answer_label"


def test_exact_and_symbolic_equivalences() -> None:
    equivalences = [
        ("\\boxed{\\frac{13}{12}}", "13/12"),
        ("\\boxed{0.75}", "3/4"),
        ("\\boxed{3\\sqrt{8}}", "6\\sqrt{2}"),
        ("\\boxed{x^2 - 1}", "(x - 1)(x + 1)"),
        ("\\boxed{2x + 3x}", "5*x"),
        ("\\boxed{1,023}", "1023"),
        ("\\boxed{15\\%}", "0.15"),
        ("\\boxed{1.5e-2}", "0.015"),
        ("\\boxed{\\{3, 2\\}}", "{2, 3}"),
        ("\\boxed{x = 12}", "12"),
        ("\\boxed{0.1 + 0.2}", "0.3"),
        ("\\boxed{\\frac{\\frac{3}{2}}{2}}", "3/4"),
    ]
    for output, expected in equivalences:
        res = check_math_answer(output, expected)
        assert res.passed, f"Attendu équivalent: {output} vs {expected} ({res})"

    non_equivalences = [
        ("\\boxed{x^2 + 9}", "x^2 - 9"),
        ("\\boxed{4\\sqrt{3}}", "6\\sqrt{2}"),
        ("\\boxed{{2, 3, 4}}", "{2, 3}"),
        ("\\boxed{0.3333}", "1/3"),
        ("\\boxed{12.0001}", "12"),
    ]
    for output, expected in non_equivalences:
        assert not check_math_answer(output, expected).passed, f"Faux positif: {output} vs {expected}"


@pytest.mark.parametrize(
    "evil_expr",
    [
        "\\boxed{9^9^9}",
        "\\boxed{2^100000}",
        "\\boxed{1/0}",
        "\\boxed{" + "(" * 40 + "1" + ")" * 40 + "}",
        "\\boxed{__import__('os').system('id')}",
        "\\boxed{" + "1+" * 200 + "1}",
        "\\boxed{sqrt(-4)}",
        "\\boxed{x^50}",
    ],
)
def test_math_parser_dos_and_injection_hardening(evil_expr: str) -> None:
    t0 = time.monotonic()
    res = check_math_answer(evil_expr, "42")
    elapsed_ms = (time.monotonic() - t0) * 1000.0
    assert not res.passed
    assert elapsed_ms < 50.0


def test_diagnostics_and_fuzz_no_crash() -> None:
    res = check_math_answer("Thinking... \\boxed{41}", "42")
    assert not res.passed
    assert res.normalized_extracted == "41"
    assert res.normalized_expected == "42"
    assert res.mismatch_reason != ""

    for payload in ("", "   ", "\\boxed{", "\\boxed{}", "\\boxed{}}", "\\frac{1}{", "$$$$", "\n\n"):
        out = check_math_answer(payload, "1")
        assert isinstance(out.passed, bool)
