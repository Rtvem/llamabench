"""Tests [CRITIC] des boucles 39 et 42 : Pareto 2D exact, XML SVG strict, anti-collision et cas extrêmes."""

from __future__ import annotations

import math
import re
import xml.etree.ElementTree as ET

from llamabench.report_charts import (
    ParetoPoint,
    compute_pareto_frontier,
    render_latency_boxplot_svg,
    render_pareto_svg,
    render_task_breakdown_svg,
)


def _assert_valid_svg(svg: str) -> ET.Element:
    assert not re.search(r"\b(?:NaN|Infinity|-Infinity)\b", svg), f"NaN/Inf trouvé: {svg[:200]}"
    root = ET.fromstring(svg)
    assert root.tag.endswith("svg")
    vb = root.attrib["viewBox"].split()
    assert len(vb) == 4 and float(vb[2]) > 0 and float(vb[3]) > 0
    return root


def test_pareto_frontier_exactness_and_ties() -> None:
    assert compute_pareto_frontier([]) == []
    one = compute_pareto_frontier([ParetoPoint("a", 0.5, 100.0)])
    assert len(one) == 1 and one[0].is_pareto

    pts = [
        ParetoPoint("fast_weak", 0.4, 200.0),
        ParetoPoint("balanced", 0.75, 120.0),
        ParetoPoint("best_slow", 0.95, 60.0),
        ParetoPoint("dominated", 0.6, 100.0),
        ParetoPoint("tie1", 0.75, 120.0),
        ParetoPoint("nan_pt", math.nan, 50.0),
    ]
    res = compute_pareto_frontier(pts)
    by_id = {p.model_id: p.is_pareto for p in res}
    assert "nan_pt" not in by_id
    assert by_id["fast_weak"] is True
    assert by_id["balanced"] is True
    assert by_id["tie1"] is True
    assert by_id["best_slow"] is True
    assert by_id["dominated"] is False


def test_svg_xml_validity_near_overlap_long_names_and_10_models() -> None:
    models = []
    for i in range(10):
        # Inclut 2 points quasi superposés et un nom de 80 caractères.
        mid = f"model_{i}_" + ("x" * 72 if i == 0 else "cfg")
        tok_s = 100.0 if i in (0, 1) else 40.0 + i * 18.0
        sc = 0.75 if i in (0, 1) else 0.4 + (i % 6) * 0.1
        models.append(
            {
                "model_id": mid,
                "quantization": "Q4_K_M",
                "composite_score": sc,
                "peak_ram_mb": None if i == 2 else 512.0 + i * 40.0,
                "gen_tok_s_stats": {"p50": tok_s},
                "ttft_stats": {"count": 5, "min": 10.0, "p25": 15.0, "p50": 20.0 + i, "p75": 30.0, "p95": 45.0, "max": 60.0},
                "ttft_samples": [10.0, 15.0, 20.0 + i, 30.0, 60.0],
                "tasks": {
                    "math_reasoning": {"mean_score": sc},
                    "code_gen": {"mean_score": min(1.0, sc + 0.05)},
                },
            }
        )
    _assert_valid_svg(render_pareto_svg([]))
    _assert_valid_svg(render_pareto_svg(models))
    _assert_valid_svg(render_latency_boxplot_svg([]))
    _assert_valid_svg(render_latency_boxplot_svg(models))
    _assert_valid_svg(render_task_breakdown_svg([], []))
    _assert_valid_svg(render_task_breakdown_svg(models, ["math_reasoning", "code_gen"]))
