"""Générateurs de graphiques SVG purs (zéro dépendance, XML strict, palette Okabe-Ito) et calcul Pareto 2D."""

from __future__ import annotations

import html
import math
from dataclasses import dataclass
from typing import Any, TypeGuard

# Palette Okabe-Ito (accessible daltoniens).
OKABE_ITO: tuple[str, ...] = (
    "#0072B2",  # bleu
    "#E69F00",  # orange
    "#009E73",  # vert bleuté
    "#D55E00",  # vermillon
    "#CC79A7",  # rose pourpre
    "#56B4E9",  # bleu ciel
    "#F0E442",  # jaune
    "#64748B",  # ardoise
)


@dataclass(frozen=True, slots=True)
class ParetoPoint:
    model_id: str
    score: float
    tok_s: float
    is_pareto: bool = False
    quantization: str = ""
    peak_ram_mb: float | None = None


def _is_finite_num(val: Any) -> TypeGuard[int | float]:
    return isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val))


def _esc(text: str) -> str:
    return html.escape(str(text), quote=True)


def _fmt_num(val: float, digits: int = 2) -> str:
    if not math.isfinite(val):
        return "0"
    return f"{val:.{digits}f}"


def _truncate_label(text: str, max_len: int = 24) -> str:
    if len(text) <= max_len:
        return text
    return text[: max_len - 1] + "\u2026"


def compute_pareto_frontier(points: list[ParetoPoint]) -> list[ParetoPoint]:
    """Calcule la frontière de Pareto 2D (maximise ``score`` et ``tok_s``).

    Les points identiques non dominés (ex-aequo) sont tous marqués ``is_pareto=True``.
    Les valeurs non finies sont filtrées.
    """
    valid = [p for p in points if math.isfinite(p.score) and math.isfinite(p.tok_s)]
    if not valid:
        return []
    result: list[ParetoPoint] = []
    for p in valid:
        dominated = any(
            (q.score >= p.score and q.tok_s >= p.tok_s) and (q.score > p.score or q.tok_s > p.tok_s)
            for q in valid
            if q is not p
        )
        result.append(
            ParetoPoint(
                model_id=p.model_id,
                score=p.score,
                tok_s=p.tok_s,
                is_pareto=not dominated,
                quantization=p.quantization,
                peak_ram_mb=p.peak_ram_mb,
            )
        )
    return sorted(result, key=lambda pt: (pt.tok_s, -pt.score, pt.model_id))


def _empty_svg(title: str, message: str, width: int = 680, height: int = 220) -> str:
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" '
        f'width="100%" role="img" aria-label="{_esc(title)}" class="lb-svg">'
        f"<title>{_esc(title)}</title>"
        f'<rect x="1" y="1" width="{width - 2}" height="{height - 2}" rx="10" '
        f'fill="#f8fafc" stroke="#cbd5e1" stroke-width="1"/>'
        f'<text x="{width / 2:.1f}" y="{height / 2:.1f}" text-anchor="middle" '
        f'fill="#475569" font-size="14" font-family="system-ui, sans-serif">{_esc(message)}</text>'
        f"</svg>"
    )


def _place_labels_without_overlap(
    items: list[tuple[float, float, str]],
    *,
    x_min: float,
    x_max: float,
    y_min: float,
    y_max: float,
) -> list[tuple[float, float, str, str]]:
    """Positionne les étiquettes (x, y, anchor, text) en évitant les collisions et hors-cadre."""
    placed_boxes: list[tuple[float, float, float, float]] = []
    out: list[tuple[float, float, str, str]] = []
    offsets: list[tuple[float, float, str]] = [
        (10.0, -10.0, "start"),
        (10.0, 14.0, "start"),
        (-10.0, -10.0, "end"),
        (-10.0, 14.0, "end"),
        (0.0, -18.0, "middle"),
        (0.0, 22.0, "middle"),
        (12.0, -26.0, "start"),
        (12.0, 28.0, "start"),
        (-12.0, -26.0, "end"),
        (-12.0, 28.0, "end"),
        (0.0, -36.0, "middle"),
        (0.0, 40.0, "middle"),
    ]
    for px, py, raw_label in items:
        label = _truncate_label(raw_label, 22)
        est_w = max(36.0, len(label) * 6.4)
        est_h = 14.0
        chosen: tuple[float, float, str, tuple[float, float, float, float]] | None = None
        for dx, dy, anchor in offsets:
            lx = px + dx
            ly = py + dy
            if anchor == "start":
                bx1, bx2 = lx, lx + est_w
            elif anchor == "end":
                bx1, bx2 = lx - est_w, lx
            else:
                bx1, bx2 = lx - est_w / 2.0, lx + est_w / 2.0
            by1, by2 = ly - est_h + 2.0, ly + 2.0
            # Clamp strict dans le viewBox.
            if bx1 < x_min:
                shift = x_min - bx1
                lx += shift
                bx1 += shift
                bx2 += shift
            if bx2 > x_max:
                shift = bx2 - x_max
                lx -= shift
                bx1 -= shift
                bx2 -= shift
            if by1 < y_min:
                shift = y_min - by1
                ly += shift
                by1 += shift
                by2 += shift
            if by2 > y_max:
                shift = by2 - y_max
                ly -= shift
                by1 -= shift
                by2 -= shift
            overlaps = any(
                not (bx2 + 3 < ox1 or bx1 - 3 > ox2 or by2 + 2 < oy1 or by1 - 2 > oy2)
                for ox1, oy1, ox2, oy2 in placed_boxes
            )
            if not overlaps:
                chosen = (lx, ly, anchor, (bx1, by1, bx2, by2))
                break
        if chosen is None:
            # Fallback borné si zone très dense.
            lx = min(max(px + 8.0, x_min), x_max - est_w)
            ly = min(max(py - 8.0 - (len(placed_boxes) % 4) * 14.0, y_min + est_h), y_max - 2.0)
            anchor = "start"
            box = (lx, ly - est_h, lx + est_w, ly)
            chosen = (lx, ly, anchor, box)
        placed_boxes.append(chosen[3])
        out.append((chosen[0], chosen[1], chosen[2], label))
    return out


def render_pareto_svg(models: list[dict[str, Any]], *, width: int = 720, height: int = 380) -> str:
    """Rend le nuage de points score composite vs débit (tok/s) avec frontière de Pareto."""
    raw_pts: list[ParetoPoint] = []
    for m in models:
        sc = m.get("composite_score")
        tps = (m.get("gen_tok_s_stats") or {}).get("p50")
        if _is_finite_num(sc) and _is_finite_num(tps):
            raw_pts.append(
                ParetoPoint(
                    model_id=str(m.get("model_id", "?")),
                    score=max(0.0, min(1.0, float(sc))),
                    tok_s=max(0.0, float(tps)),
                    quantization=str(m.get("quantization", "")),
                    peak_ram_mb=(float(m["peak_ram_mb"]) if _is_finite_num(m.get("peak_ram_mb")) else None),
                )
            )
    pts = compute_pareto_frontier(raw_pts)
    if not pts:
        return _empty_svg("Frontière de Pareto", "Données score / tok/s insuffisantes pour tracer Pareto.", width, height)

    pad_l, pad_r, pad_t, pad_b = 64.0, 28.0, 34.0, 56.0
    plot_w = max(100.0, width - pad_l - pad_r)
    plot_h = max(100.0, height - pad_t - pad_b)

    min_x = min(p.tok_s for p in pts)
    max_x = max(p.tok_s for p in pts)
    if max_x - min_x < 1e-6:
        min_x = max(0.0, min_x - 10.0)
        max_x = max_x + 10.0
    else:
        margin_x = (max_x - min_x) * 0.14
        min_x = max(0.0, min_x - margin_x)
        max_x = max_x + margin_x

    min_y = min(p.score for p in pts)
    max_y = max(p.score for p in pts)
    if max_y - min_y < 1e-6:
        min_y = max(0.0, min_y - 0.1)
        max_y = min(1.05, max_y + 0.1)
    else:
        margin_y = (max_y - min_y) * 0.16
        min_y = max(0.0, min_y - margin_y)
        max_y = min(1.05, max_y + margin_y)

    def sx(v: float) -> float:
        return pad_l + ((v - min_x) / max(1e-9, max_x - min_x)) * plot_w

    def sy(v: float) -> float:
        return pad_t + plot_h - ((v - min_y) / max(1e-9, max_y - min_y)) * plot_h

    parts: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" '
        f'width="100%" role="img" aria-label="Frontière de Pareto score contre tok/s" class="lb-svg">',
        "<title>Frontière de Pareto : score composite vs vitesse de génération (tok/s)</title>",
        f'<rect x="{pad_l:.1f}" y="{pad_t:.1f}" width="{plot_w:.1f}" height="{plot_h:.1f}" rx="4" fill="#f8fafc" stroke="#cbd5e1"/>',
    ]

    # Grille horizontale et verticale.
    for i in range(5):
        frac = i / 4.0
        gy = pad_t + plot_h * (1.0 - frac)
        val_y = min_y + (max_y - min_y) * frac
        parts.append(f'<line x1="{pad_l:.1f}" y1="{gy:.1f}" x2="{pad_l + plot_w:.1f}" y2="{gy:.1f}" stroke="#e2e8f0" stroke-dasharray="3,3"/>')
        parts.append(
            f'<text x="{pad_l - 8:.1f}" y="{gy + 4:.1f}" text-anchor="end" fill="#475569" font-size="11" font-family="system-ui, sans-serif">{val_y * 100:.0f}%</text>'
        )
        gx = pad_l + plot_w * frac
        val_x = min_x + (max_x - min_x) * frac
        parts.append(f'<line x1="{gx:.1f}" y1="{pad_t:.1f}" x2="{gx:.1f}" y2="{pad_t + plot_h:.1f}" stroke="#e2e8f0" stroke-dasharray="3,3"/>')
        parts.append(
            f'<text x="{gx:.1f}" y="{pad_t + plot_h + 18:.1f}" text-anchor="middle" fill="#475569" font-size="11" font-family="system-ui, sans-serif">{val_x:.0f}</text>'
        )

    # Titres des axes.
    parts.append(
        f'<text x="{pad_l + plot_w / 2:.1f}" y="{height - 14:.1f}" text-anchor="middle" fill="#0f172a" font-size="12" font-weight="600" font-family="system-ui, sans-serif">Débit médian de génération (tok/s) →</text>'
    )
    parts.append(
        f'<text x="18" y="{pad_t + plot_h / 2:.1f}" text-anchor="middle" transform="rotate(-90 18 {pad_t + plot_h / 2:.1f})" fill="#0f172a" font-size="12" font-weight="600" font-family="system-ui, sans-serif">Score composite (%) →</text>'
    )

    # Ligne de frontière Pareto (triée par tok/s croissant).
    frontier = sorted((p for p in pts if p.is_pareto), key=lambda p: (p.tok_s, -p.score))
    if len(frontier) >= 2:
        poly_pts = " ".join(f"{sx(p.tok_s):.2f},{sy(p.score):.2f}" for p in frontier)
        parts.append(
            f'<polyline fill="none" stroke="#0072B2" stroke-width="2.5" stroke-dasharray="6,4" points="{poly_pts}"/>'
        )

    # Points et placement d'étiquettes sans collision.
    label_inputs: list[tuple[float, float, str]] = []
    for idx, p in enumerate(pts):
        cx = sx(p.tok_s)
        cy = sy(p.score)
        color = OKABE_ITO[idx % len(OKABE_ITO)]
        radius = 8.5 if p.is_pareto else 6.0
        stroke = "#0f172a" if p.is_pareto else "#ffffff"
        sw = 2.0 if p.is_pareto else 1.5
        ram_txt = f"{p.peak_ram_mb:.0f} Mo" if p.peak_ram_mb is not None else "N/A"
        tag = "Pareto-optimal" if p.is_pareto else "Dominé"
        tooltip = f"{p.model_id} ({p.quantization or 'n/a'}) — Score: {p.score * 100:.1f}%, Débit: {p.tok_s:.1f} tok/s, RAM pic: {ram_txt} [{tag}]"
        parts.append(
            f'<circle cx="{cx:.2f}" cy="{cy:.2f}" r="{radius:.1f}" fill="{color}" stroke="{stroke}" stroke-width="{sw}">'
            f"<title>{_esc(tooltip)}</title></circle>"
        )
        label_inputs.append((cx, cy, p.model_id))

    placed = _place_labels_without_overlap(
        label_inputs,
        x_min=pad_l + 4.0,
        x_max=pad_l + plot_w - 4.0,
        y_min=pad_t + 14.0,
        y_max=pad_t + plot_h - 4.0,
    )
    for (lx, ly, anchor, text), (_, _, full_id) in zip(placed, label_inputs, strict=True):
        parts.append(
            f'<text x="{lx:.2f}" y="{ly:.2f}" text-anchor="{anchor}" fill="#0f172a" font-size="11" '
            f'font-weight="600" font-family="system-ui, sans-serif"><title>{_esc(full_id)}</title>{_esc(text)}</text>'
        )

    # Légende en haut.
    parts.append(
        f'<circle cx="{pad_l + 8:.1f}" cy="16" r="5" fill="#0072B2" stroke="#0f172a" stroke-width="1.6"/>'
        f'<text x="{pad_l + 18:.1f}" y="20" fill="#334155" font-size="11" font-family="system-ui, sans-serif">Optimal Pareto</text>'
        f'<circle cx="{pad_l + 115:.1f}" cy="16" r="4.5" fill="#94a3b8" stroke="#ffffff" stroke-width="1.2"/>'
        f'<text x="{pad_l + 125:.1f}" y="20" fill="#334155" font-size="11" font-family="system-ui, sans-serif">Dominé</text>'
    )
    parts.append("</svg>")
    return "".join(parts)


def render_latency_boxplot_svg(
    models: list[dict[str, Any]],
    *,
    metric_key: str = "ttft_stats",
    samples_key: str = "ttft_samples",
    title: str = "Distribution TTFT (ms)",
    width: int = 720,
    height: int = 300,
) -> str:
    """Rend des boîtes à moustaches horizontales (min, p25, p50, p75, p95, max + points)."""
    valid_models: list[tuple[str, dict[str, Any], list[float]]] = []
    max_val = 0.0
    for m in models:
        st = m.get(metric_key) or {}
        if int(st.get("count", 0)) <= 0 or not _is_finite_num(st.get("p50")):
            continue
        smps = [float(x) for x in (m.get(samples_key) or []) if _is_finite_num(x) and float(x) >= 0.0]
        hi = max(
            [float(st[k]) for k in ("min", "p25", "p50", "p75", "p95", "max") if _is_finite_num(st.get(k))],
            default=0.0,
        )
        max_val = max(max_val, hi)
        valid_models.append((str(m.get("model_id", "?")), st, smps))

    if not valid_models:
        return _empty_svg(title, f"Aucune mesure valide pour {title}.", width, height)

    row_h = 44.0
    pad_l, pad_r, pad_t, pad_b = 158.0, 28.0, 34.0, 44.0
    svg_h = max(height, int(pad_t + pad_b + row_h * len(valid_models)))
    plot_w = max(120.0, width - pad_l - pad_r)
    plot_h = svg_h - pad_t - pad_b
    x_max = max(10.0, max_val * 1.12)

    def sx(v: float) -> float:
        return pad_l + (max(0.0, min(x_max, v)) / x_max) * plot_w

    parts: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {svg_h}" '
        f'width="100%" role="img" aria-label="{_esc(title)}" class="lb-svg">',
        f"<title>{_esc(title)}</title>",
        f'<rect x="{pad_l:.1f}" y="{pad_t:.1f}" width="{plot_w:.1f}" height="{plot_h:.1f}" rx="4" fill="#f8fafc" stroke="#cbd5e1"/>',
    ]

    for i in range(5):
        frac = i / 4.0
        gx = pad_l + plot_w * frac
        val = x_max * frac
        parts.append(f'<line x1="{gx:.1f}" y1="{pad_t:.1f}" x2="{gx:.1f}" y2="{pad_t + plot_h:.1f}" stroke="#e2e8f0" stroke-dasharray="3,3"/>')
        parts.append(
            f'<text x="{gx:.1f}" y="{pad_t + plot_h + 18:.1f}" text-anchor="middle" fill="#475569" font-size="11" font-family="system-ui, sans-serif">{_fmt_num(val, 0)} ms</text>'
        )

    for idx, (mid, st, smps) in enumerate(valid_models):
        cy = pad_t + row_h * (idx + 0.5)
        color = OKABE_ITO[idx % len(OKABE_ITO)]
        v_min = float(st["min"])
        v_p25 = float(st["p25"])
        v_p50 = float(st["p50"])
        v_p75 = float(st["p75"])
        v_p95 = float(st["p95"])
        v_max = float(st["max"])
        tooltip = f"{mid} (n={st['count']}): min={v_min:.1f}ms p25={v_p25:.1f}ms p50={v_p50:.1f}ms p75={v_p75:.1f}ms p95={v_p95:.1f}ms max={v_max:.1f}ms"
        parts.append(
            f'<text x="{pad_l - 10:.1f}" y="{cy + 4:.1f}" text-anchor="end" fill="#0f172a" font-size="11.5" '
            f'font-weight="600" font-family="system-ui, sans-serif"><title>{_esc(mid)}</title>{_esc(_truncate_label(mid, 20))}</text>'
        )
        # Moustache min -> max
        parts.append(f'<line x1="{sx(v_min):.2f}" y1="{cy:.2f}" x2="{sx(v_max):.2f}" y2="{cy:.2f}" stroke="#64748b" stroke-width="1.5"/>')
        parts.append(f'<line x1="{sx(v_min):.2f}" y1="{cy - 7:.2f}" x2="{sx(v_min):.2f}" y2="{cy + 7:.2f}" stroke="#64748b" stroke-width="1.5"/>')
        parts.append(f'<line x1="{sx(v_max):.2f}" y1="{cy - 7:.2f}" x2="{sx(v_max):.2f}" y2="{cy + 7:.2f}" stroke="#64748b" stroke-width="1.5"/>')
        # Boîte IQR p25 -> p75
        bx = sx(v_p25)
        bw = max(2.0, sx(v_p75) - bx)
        parts.append(
            f'<rect x="{bx:.2f}" y="{cy - 10:.2f}" width="{bw:.2f}" height="20" rx="3" fill="{color}" fill-opacity="0.28" stroke="{color}" stroke-width="1.8">'
            f"<title>{_esc(tooltip)}</title></rect>"
        )
        # Médiane p50 et repère p95
        parts.append(f'<line x1="{sx(v_p50):.2f}" y1="{cy - 11:.2f}" x2="{sx(v_p50):.2f}" y2="{cy + 11:.2f}" stroke="{color}" stroke-width="2.8"/>')
        parts.append(f'<circle cx="{sx(v_p95):.2f}" cy="{cy:.2f}" r="3.4" fill="#0f172a"><title>p95: {v_p95:.1f} ms</title></circle>')
        # Points individuels (capés à 40 pour garder un SVG léger)
        step = max(1, len(smps) // 40)
        for s_i, s_val in enumerate(smps[::step][:40]):
            jitter = ((s_i % 5) - 2) * 3.0
            parts.append(
                f'<circle cx="{sx(s_val):.2f}" cy="{cy + jitter:.2f}" r="1.9" fill="{color}" fill-opacity="0.65"/>'
            )

    parts.append(
        f'<text x="{pad_l + plot_w / 2:.1f}" y="{svg_h - 10:.1f}" text-anchor="middle" fill="#0f172a" font-size="11.5" font-weight="600" font-family="system-ui, sans-serif">{_esc(title)} — boîte p25-p75, barre p50, point noir p95</text>'
    )
    parts.append("</svg>")
    return "".join(parts)


def render_task_breakdown_svg(
    models: list[dict[str, Any]],
    tasks: list[str],
    *,
    width: int = 720,
    height: int = 320,
) -> str:
    """Rend des barres groupées comparant le score moyen (%) de chaque modèle par suite."""
    if not models or not tasks:
        return _empty_svg("Scores par suite", "Aucune donnée par tâche disponible.", width, height)

    pad_l, pad_r, pad_t, pad_b = 58.0, 24.0, 44.0, 56.0
    plot_w = max(120.0, width - pad_l - pad_r)
    plot_h = max(100.0, height - pad_t - pad_b)
    n_tasks = len(tasks)
    n_models = len(models)
    group_w = plot_w / max(1, n_tasks)
    inner_w = group_w * 0.78
    bar_w = max(6.0, min(42.0, inner_w / max(1, n_models) - 2.0))

    parts: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" '
        f'width="100%" role="img" aria-label="Scores par suite d\'évaluation" class="lb-svg">',
        "<title>Comparaison des scores moyens (%) par suite d'évaluation</title>",
        f'<rect x="{pad_l:.1f}" y="{pad_t:.1f}" width="{plot_w:.1f}" height="{plot_h:.1f}" rx="4" fill="#f8fafc" stroke="#cbd5e1"/>',
    ]

    for i in range(5):
        frac = i / 4.0
        gy = pad_t + plot_h * (1.0 - frac)
        parts.append(f'<line x1="{pad_l:.1f}" y1="{gy:.1f}" x2="{pad_l + plot_w:.1f}" y2="{gy:.1f}" stroke="#e2e8f0" stroke-dasharray="3,3"/>')
        parts.append(
            f'<text x="{pad_l - 8:.1f}" y="{gy + 4:.1f}" text-anchor="end" fill="#475569" font-size="11" font-family="system-ui, sans-serif">{frac * 100:.0f}%</text>'
        )

    # Légende horizontale compacte.
    leg_x = pad_l
    for m_idx, m in enumerate(models[:8]):
        color = OKABE_ITO[m_idx % len(OKABE_ITO)]
        lbl = _truncate_label(str(m.get("model_id", "?")), 14)
        parts.append(f'<rect x="{leg_x:.1f}" y="12" width="10" height="10" rx="2" fill="{color}"/>')
        parts.append(
            f'<text x="{leg_x + 14:.1f}" y="21" fill="#334155" font-size="10.5" font-family="system-ui, sans-serif">{_esc(lbl)}</text>'
        )
        leg_x += max(72.0, len(lbl) * 6.4 + 26.0)
        if leg_x > width - 80.0:
            break

    task_labels = {
        "math_reasoning": "Maths",
        "code_gen": "Code Python",
        "perplexity": "Perplexité (norm.)",
        "format_compliance": "JSON Strict",
    }
    for t_idx, tname in enumerate(tasks):
        gx_center = pad_l + group_w * (t_idx + 0.5)
        total_bars_w = n_models * bar_w + max(0, n_models - 1) * 2.0
        start_x = gx_center - total_bars_w / 2.0
        for m_idx, m in enumerate(models):
            color = OKABE_ITO[m_idx % len(OKABE_ITO)]
            t_info = (m.get("tasks") or {}).get(tname) or {}
            sc = t_info.get("mean_score")
            val = max(0.0, min(1.0, float(sc))) if _is_finite_num(sc) else 0.0
            bh = val * plot_h
            bx = start_x + m_idx * (bar_w + 2.0)
            by = pad_t + plot_h - bh
            mid = str(m.get("model_id", "?"))
            ppl = t_info.get("mean_perplexity")
            extra = f" | PPL={ppl:.2f}" if _is_finite_num(ppl) else ""
            tip = f"{mid} — {tname}: {val * 100:.1f}%{extra}" if _is_finite_num(sc) else f"{mid} — {tname}: N/A"
            parts.append(
                f'<rect x="{bx:.2f}" y="{by:.2f}" width="{bar_w:.2f}" height="{max(0.0, bh):.2f}" rx="2" fill="{color}">'
                f"<title>{_esc(tip)}</title></rect>"
            )
        t_lbl = task_labels.get(tname, _truncate_label(tname, 18))
        parts.append(
            f'<text x="{gx_center:.2f}" y="{pad_t + plot_h + 20:.1f}" text-anchor="middle" fill="#0f172a" font-size="11.5" font-weight="600" font-family="system-ui, sans-serif">{_esc(t_lbl)}</text>'
        )

    parts.append("</svg>")
    return "".join(parts)
