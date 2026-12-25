"""Tests [CRITIC] de la boucle 28 : agrégation scores par tâche et composite sans NaN/ZeroDivisionError."""

from __future__ import annotations

import math

import pytest

from llamabench.tasks.scoring import compute_composite_score, summarize_task_rows


def test_scoring_subsets_empty_and_all_errors() -> None:
    empty = summarize_task_rows("math_reasoning", [])
    assert empty.total_items == 0 and empty.mean_score is None and empty.pass_rate is None
    assert compute_composite_score({"math_reasoning": empty}) is None

    all_err = summarize_task_rows(
        "code_gen",
        [
            {"status": "timeout", "passed": False, "score": 0.0, "diagnostics": {}},
            {"status": "error", "passed": False, "score": 0.0, "diagnostics": {}},
        ],
    )
    assert all_err.timeout_items == 1 and all_err.error_items == 1 and all_err.mean_score == 0.0

    ppl = summarize_task_rows(
        "perplexity",
        [
            {"status": "completed", "passed": True, "score": 0.5, "diagnostics": {"perplexity": 2.71828}},
            {"status": "completed", "passed": True, "score": 0.7, "diagnostics": {"perplexity": 1.5}},
            {"status": "completed", "passed": True, "score": math.nan, "diagnostics": {"perplexity": math.inf}},
        ],
    )
    assert ppl.mean_score == pytest.approx(0.6)
    assert ppl.mean_perplexity == pytest.approx((2.71828 + 1.5) / 2.0)

    comp = compute_composite_score({"code_gen": all_err, "perplexity": ppl, "empty": empty})
    assert comp == pytest.approx(0.3)


def test_corpus_perplexity_weighted_by_tokens() -> None:
    # Doc 1 : 2 tokens, NLL=0.2 (PPL~1.105); Doc 2 : 10 tokens, NLL=20.0 (PPL~7.389).
    weighted = summarize_task_rows(
        "perplexity",
        [
            {
                "status": "completed",
                "passed": True,
                "score": 0.9,
                "diagnostics": {"nll_sum": 0.2, "scored_tokens": 2, "perplexity": math.exp(0.1)},
            },
            {
                "status": "completed",
                "passed": True,
                "score": 0.3,
                "diagnostics": {"nll_sum": 20.0, "scored_tokens": 10, "perplexity": math.exp(2.0)},
            },
        ],
    )
    expected = math.exp(20.2 / 12.0)
    naive = (math.exp(0.1) + math.exp(2.0)) / 2.0
    assert weighted.mean_perplexity == pytest.approx(expected)
    assert weighted.mean_perplexity != pytest.approx(naive)
