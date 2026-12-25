"""Tests [CRITIC] des boucles 22-23 : pondération par tokens, BOS None, logprobs positifs/NaN, fenêtre glissante."""

from __future__ import annotations

import math

import pytest

from llamabench.tasks.perplexity import (
    LogprobsError,
    compute_weighted_perplexity,
    plan_sliding_windows,
    validate_and_sum_logprobs,
)


def test_weighted_perplexity_vs_naive_mean() -> None:
    # Fenêtre 1 : 2 tokens, logprob = -0.1 => NLL=0.2
    # Fenêtre 2 : 10 tokens, logprob = -2.0 => NLL=20.0
    # Pondéré exact : (0.2 + 20.0) / 12 = 1.683333... (différent de la moyenne naïve (0.1 + 2.0)/2 = 1.05).
    stats = compute_weighted_perplexity([(0.2, 2), (20.0, 10)])
    assert stats.token_count == 12
    assert stats.mean_nll == pytest.approx(20.2 / 12.0)
    assert stats.perplexity == pytest.approx(math.exp(20.2 / 12.0))
    assert stats.perplexity != pytest.approx(math.exp(1.05))
    assert 0.0 < stats.normalized_score < 1.0


def test_logprobs_validation_rejects_bad_values() -> None:
    assert validate_and_sum_logprobs([None, -0.5, -1.0]) == pytest.approx((1.5, 2))
    assert validate_and_sum_logprobs([None, -0.5, -1.0], skip_first=2) == pytest.approx((1.0, 1))

    with pytest.raises(LogprobsError, match="vide"):
        validate_and_sum_logprobs([])
    with pytest.raises(LogprobsError, match="Aucun token"):
        validate_and_sum_logprobs([None])
    with pytest.raises(LogprobsError, match="positif"):
        validate_and_sum_logprobs([None, 0.25])
    with pytest.raises(LogprobsError, match="non fini"):
        validate_and_sum_logprobs([None, math.nan])
    with pytest.raises(LogprobsError, match="non fini"):
        validate_and_sum_logprobs([None, -math.inf])
    with pytest.raises(LogprobsError, match="manquant"):
        validate_and_sum_logprobs([None, None, -0.5])


def test_overflow_guard_and_sliding_windows() -> None:
    huge = compute_weighted_perplexity([(5000.0, 1)])
    assert math.isfinite(huge.perplexity)

    wins = plan_sliding_windows("a" * 1000, window_chars=400, stride_chars=200)
    assert wins[0] == ("a" * 400, 0)
    assert wins[1][1] == 200
    assert len(wins) >= 4
    with pytest.raises(ValueError):
        plan_sliding_windows("abc", window_chars=10, stride_chars=0)
    with pytest.raises(ValueError):
        plan_sliding_windows("abc", window_chars=10, stride_chars=20)
