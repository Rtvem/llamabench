"""Tests [CRITIC] de la boucle 40 : diff côte à côte, troncature 50 Ko, XSS et Unicode/LaTeX."""

from __future__ import annotations

from llamabench.report import MAX_DIFF_CHARS, build_side_by_side_diff_html


def test_diff_truncates_50kb_and_escapes_xss_and_latex() -> None:
    huge = ("ligne\n" * 10_000) + '<script>alert(1)</script><img src=x onerror="pwn()">'
    html_out = build_side_by_side_diff_html(
        "\\boxed{\\frac{13}{12}}\n<style>body{display:none}</style>",
        huge,
    )
    assert "Sortie tronquée pour affichage" in html_out
    assert str(MAX_DIFF_CHARS) in html_out
    assert "<script>" not in html_out
    assert "<style>" not in html_out
    assert "&lt;style&gt;" in html_out
    assert "\\boxed{\\frac{13}{12}}" in html_out


def test_diff_handles_empty_and_identical() -> None:
    out = build_side_by_side_diff_html("", "")
    assert "diff-table" in out
    out2 = build_side_by_side_diff_html("ok\nline2", "ok\nline2")
    assert "diff-eq" in out2
