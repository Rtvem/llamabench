"""Agrégation cohérente des scores par suite et du score global composite (Pareto)."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True, slots=True)
class TaskSummary:
    task_name: str
    total_items: int
    completed_items: int
    passed_items: int
    error_items: int
    timeout_items: int
    truncated_items: int
    mean_score: float | None
    pass_rate: float | None
    mean_perplexity: float | None = None


def summarize_task_rows(task_name: str, rows: list[dict[str, Any]]) -> TaskSummary:
    """Agrège les résultats d'un modèle sur une tâche donnée (sans ZeroDivisionError ni NaN)."""
    if not rows:
        return TaskSummary(
            task_name=task_name,
            total_items=0,
            completed_items=0,
            passed_items=0,
            error_items=0,
            timeout_items=0,
            truncated_items=0,
            mean_score=None,
            pass_rate=None,
        )
    total = len(rows)
    completed = sum(1 for r in rows if r.get("status") == "completed")
    passed = sum(1 for r in rows if bool(r.get("passed")))
    errors = sum(1 for r in rows if r.get("status") == "error")
    timeouts = sum(1 for r in rows if r.get("status") == "timeout")
    truncated = sum(1 for r in rows if r.get("status") == "truncated")

    scores = [
        float(r["score"])
        for r in rows
        if r.get("score") is not None and not isinstance(r.get("score"), bool) and math.isfinite(float(r["score"]))
    ]
    mean_score = (sum(scores) / len(scores)) if scores else None
    pass_rate = (passed / total) if total > 0 else None

    mean_ppl: float | None = None
    if task_name == "perplexity":
        total_nll = 0.0
        total_tok = 0
        ppl_vals: list[float] = []
        for r in rows:
            diags = r.get("diagnostics") or {}
            nll = diags.get("nll_sum")
            tok = diags.get("scored_tokens")
            if (
                isinstance(nll, (int, float))
                and not isinstance(nll, bool)
                and math.isfinite(float(nll))
                and float(nll) >= 0.0
                and isinstance(tok, int)
                and not isinstance(tok, bool)
                and tok > 0
            ):
                total_nll += float(nll)
                total_tok += tok
            pv = diags.get("perplexity")
            if isinstance(pv, (int, float)) and not isinstance(pv, bool) and math.isfinite(float(pv)):
                ppl_vals.append(float(pv))
        if total_tok > 0:
            mean_ppl = math.exp(min(700.0, total_nll / total_tok))
        elif ppl_vals:
            mean_ppl = sum(ppl_vals) / len(ppl_vals)

    return TaskSummary(
        task_name=task_name,
        total_items=total,
        completed_items=completed,
        passed_items=passed,
        error_items=errors,
        timeout_items=timeouts,
        truncated_items=truncated,
        mean_score=mean_score,
        pass_rate=pass_rate,
        mean_perplexity=mean_ppl,
    )


def compute_composite_score(task_summaries: dict[str, TaskSummary]) -> float | None:
    """Moyenne équipondérée des ``mean_score`` valides (tâches ayant au moins un item)."""
    vals = [
        ts.mean_score
        for ts in task_summaries.values()
        if ts.total_items > 0 and ts.mean_score is not None and math.isfinite(ts.mean_score)
    ]
    if not vals:
        return None
    return sum(vals) / len(vals)
