//! Graphiques SVG purs (XML strict, palette Okabe-Ito), calcul exact de frontière de Pareto 2D,
//! et échappement XML vectorisé AVX2/SSE2.

use crate::json::JsonValue;
use crate::sys_asm::simd_find_html_special;
use std::fmt::Write;

pub const OKABE_ITO: &[&str] = &[
    "#0072B2", "#E69F00", "#009E73", "#D55E00", "#CC79A7", "#56B4E9", "#F0E442", "#64748B",
];

#[derive(Debug, Clone)]
pub struct ParetoPoint {
    pub model_id: String,
    pub score: f64,
    pub tok_s: f64,
    pub is_pareto: bool,
    pub quantization: String,
    pub peak_ram_mb: Option<f64>,
}

/// Échappe une chaîne HTML/XML directement dans `out` via le scanner AVX2/SSE2 `simd_find_html_special`.
pub fn escape_xml_into(s: &str, out: &mut String) {
    let bytes = s.as_bytes();
    out.reserve(bytes.len());
    let mut pos = 0usize;
    while pos < bytes.len() {
        let rel = simd_find_html_special(&bytes[pos..]);
        if rel > 0 {
            // SAFETY: rel s'arrête sur un octet ASCII spécial (< 0x80) ou en fin de slice (frontière UTF-8 valide).
            out.push_str(unsafe { std::str::from_utf8_unchecked(&bytes[pos..pos + rel]) });
            pos += rel;
        }
        if pos >= bytes.len() {
            break;
        }
        let b = bytes[pos];
        pos += 1;
        match b {
            b'&' => out.push_str("&amp;"),
            b'<' => out.push_str("&lt;"),
            b'>' => out.push_str("&gt;"),
            b'"' => out.push_str("&quot;"),
            b'\'' => out.push_str("&#x27;"),
            _ => out.push(b as char),
        }
    }
}

pub fn escape_xml(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 8);
    escape_xml_into(s, &mut out);
    out
}

fn truncate_lbl(text: &str, max_len: usize) -> String {
    if text.len() <= max_len {
        return text.to_string();
    }
    let chars: Vec<char> = text.chars().collect();
    if chars.len() <= max_len {
        text.to_string()
    } else {
        let mut s: String = chars[..max_len.saturating_sub(1)].iter().collect();
        s.push('\u{2026}');
        s
    }
}

pub fn compute_pareto_frontier(points: &[ParetoPoint]) -> Vec<ParetoPoint> {
    let valid: Vec<&ParetoPoint> = points
        .iter()
        .filter(|p| p.score.is_finite() && p.tok_s.is_finite())
        .collect();
    let mut out = Vec::with_capacity(valid.len());
    for p in &valid {
        let dominated = valid.iter().any(|q| {
            !std::ptr::eq(*q, *p)
                && q.score >= p.score
                && q.tok_s >= p.tok_s
                && (q.score > p.score || q.tok_s > p.tok_s)
        });
        let mut cp = (*p).clone();
        cp.is_pareto = !dominated;
        out.push(cp);
    }
    out.sort_by(|a, b| {
        a.tok_s
            .partial_cmp(&b.tok_s)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| {
                b.score
                    .partial_cmp(&a.score)
                    .unwrap_or(std::cmp::Ordering::Equal)
            })
            .then_with(|| a.model_id.cmp(&b.model_id))
    });
    out
}

fn empty_svg(title: &str, msg: &str, width: usize, height: usize) -> String {
    let mut s = String::with_capacity(512);
    let _ = write!(
        s,
        r##"<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="100%" role="img" aria-label=""##
    );
    escape_xml_into(title, &mut s);
    s.push_str(r##"" class="lb-svg"><title>"##);
    escape_xml_into(title, &mut s);
    let _ = write!(
        s,
        r##"</title><rect x="1" y="1" width="{}" height="{}" rx="10" fill="#f8fafc" stroke="#cbd5e1"/><text x="{:.1}" y="{:.1}" text-anchor="middle" fill="#475569" font-size="14" font-family="system-ui, sans-serif">"##,
        width - 2,
        height - 2,
        width as f64 / 2.0,
        height as f64 / 2.0,
    );
    escape_xml_into(msg, &mut s);
    s.push_str("</text></svg>");
    s
}

fn place_labels_no_overlap(
    items: &[(f64, f64, String)],
    x_min: f64,
    x_max: f64,
    y_min: f64,
    y_max: f64,
) -> Vec<(f64, f64, &'static str, String)> {
    let offsets: &[(f64, f64, &str)] = &[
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
    ];
    let mut placed: Vec<(f64, f64, f64, f64)> = Vec::with_capacity(items.len());
    let mut out = Vec::with_capacity(items.len());
    for (px, py, raw) in items {
        let lbl = truncate_lbl(raw, 22);
        let est_w = (lbl.chars().count() as f64 * 6.4).max(36.0);
        let est_h = 14.0;
        let mut chosen = None;
        for &(dx, dy, anchor) in offsets {
            let mut lx = px + dx;
            let mut ly = py + dy;
            let (mut bx1, mut bx2) = match anchor {
                "start" => (lx, lx + est_w),
                "end" => (lx - est_w, lx),
                _ => (lx - est_w / 2.0, lx + est_w / 2.0),
            };
            let (mut by1, mut by2) = (ly - est_h + 2.0, ly + 2.0);
            if bx1 < x_min {
                let s = x_min - bx1;
                lx += s;
                bx1 += s;
                bx2 += s;
            }
            if bx2 > x_max {
                let s = bx2 - x_max;
                lx -= s;
                bx1 -= s;
                bx2 -= s;
            }
            if by1 < y_min {
                let s = y_min - by1;
                ly += s;
                by1 += s;
                by2 += s;
            }
            if by2 > y_max {
                let s = by2 - y_max;
                ly -= s;
                by1 -= s;
                by2 -= s;
            }
            let overlaps = placed.iter().any(|&(ox1, oy1, ox2, oy2)| {
                !(bx2 + 3.0 < ox1 || bx1 - 3.0 > ox2 || by2 + 2.0 < oy1 || by1 - 2.0 > oy2)
            });
            if !overlaps {
                chosen = Some((lx, ly, anchor, (bx1, by1, bx2, by2)));
                break;
            }
        }
        let (lx, ly, anchor, bx) = chosen.unwrap_or_else(|| {
            let lx = (px + 8.0).clamp(x_min, (x_max - est_w).max(x_min));
            let ly =
                (py - 8.0 - (placed.len() % 4) as f64 * 14.0).clamp(y_min + est_h, y_max - 2.0);
            (lx, ly, "start", (lx, ly - est_h, lx + est_w, ly))
        });
        placed.push(bx);
        out.push((lx, ly, anchor, lbl));
    }
    out
}

pub fn render_pareto_svg(models: &[JsonValue]) -> String {
    let width = 720usize;
    let height = 380usize;
    let mut raw = Vec::with_capacity(models.len());
    for m in models {
        let sc = m.get("composite_score").and_then(JsonValue::as_f64);
        let tps = m
            .get("gen_tok_s_stats")
            .and_then(|s| s.get("p50"))
            .and_then(JsonValue::as_f64);
        if let (Some(s), Some(t)) = (sc, tps) {
            if s.is_finite() && t.is_finite() {
                raw.push(ParetoPoint {
                    model_id: m
                        .get("model_id")
                        .and_then(JsonValue::as_str)
                        .unwrap_or("?")
                        .into(),
                    score: s.clamp(0.0, 1.0),
                    tok_s: t.max(0.0),
                    is_pareto: false,
                    quantization: m
                        .get("quantization")
                        .and_then(JsonValue::as_str)
                        .unwrap_or("")
                        .into(),
                    peak_ram_mb: m
                        .get("peak_ram_mb")
                        .and_then(JsonValue::as_f64)
                        .filter(|v| v.is_finite()),
                });
            }
        }
    }
    let pts = compute_pareto_frontier(&raw);
    if pts.is_empty() {
        return empty_svg(
            "Frontière de Pareto",
            "Données score / tok/s insuffisantes.",
            width,
            height,
        );
    }

    let (pad_l, pad_r, pad_t, pad_b) = (64.0, 28.0, 34.0, 56.0);
    let plot_w = width as f64 - pad_l - pad_r;
    let plot_h = height as f64 - pad_t - pad_b;
    let mut min_x = pts.iter().map(|p| p.tok_s).fold(f64::INFINITY, f64::min);
    let mut max_x = pts
        .iter()
        .map(|p| p.tok_s)
        .fold(f64::NEG_INFINITY, f64::max);
    if max_x - min_x < 1e-6 {
        min_x = (min_x - 10.0).max(0.0);
        max_x += 10.0;
    } else {
        let mx = (max_x - min_x) * 0.14;
        min_x = (min_x - mx).max(0.0);
        max_x += mx;
    }
    let mut min_y = pts.iter().map(|p| p.score).fold(f64::INFINITY, f64::min);
    let mut max_y = pts
        .iter()
        .map(|p| p.score)
        .fold(f64::NEG_INFINITY, f64::max);
    if max_y - min_y < 1e-6 {
        min_y = (min_y - 0.1).max(0.0);
        max_y = (max_y + 0.1).min(1.05);
    } else {
        let my = (max_y - min_y) * 0.16;
        min_y = (min_y - my).max(0.0);
        max_y = (max_y + my).min(1.05);
    }

    let sx = |v: f64| pad_l + ((v - min_x) / (max_x - min_x).max(1e-9)) * plot_w;
    let sy = |v: f64| pad_t + plot_h - ((v - min_y) / (max_y - min_y).max(1e-9)) * plot_h;

    let mut s = String::with_capacity(4096);
    let _ = write!(
        s,
        r##"<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="100%" role="img" aria-label="Frontière de Pareto" class="lb-svg"><title>Frontière de Pareto : score composite vs tok/s</title><rect x="{pad_l:.1}" y="{pad_t:.1}" width="{plot_w:.1}" height="{plot_h:.1}" rx="4" fill="#f8fafc" stroke="#cbd5e1"/>"##
    );
    for i in 0..5 {
        let frac = i as f64 / 4.0;
        let gy = pad_t + plot_h * (1.0 - frac);
        let vy = min_y + (max_y - min_y) * frac;
        let _ = write!(
            s,
            r##"<line x1="{pad_l:.1}" y1="{gy:.1}" x2="{:.1}" y2="{gy:.1}" stroke="#e2e8f0" stroke-dasharray="3,3"/><text x="{:.1}" y="{:.1}" text-anchor="end" fill="#475569" font-size="11" font-family="system-ui, sans-serif">{:.0}%</text>"##,
            pad_l + plot_w,
            pad_l - 8.0,
            gy + 4.0,
            vy * 100.0
        );
        let gx = pad_l + plot_w * frac;
        let vx = min_x + (max_x - min_x) * frac;
        let _ = write!(
            s,
            r##"<line x1="{gx:.1}" y1="{pad_t:.1}" x2="{gx:.1}" y2="{:.1}" stroke="#e2e8f0" stroke-dasharray="3,3"/><text x="{gx:.1}" y="{:.1}" text-anchor="middle" fill="#475569" font-size="11" font-family="system-ui, sans-serif">{vx:.0}</text>"##,
            pad_t + plot_h,
            pad_t + plot_h + 18.0
        );
    }
    let _ = write!(
        s,
        r##"<text x="{:.1}" y="{}" text-anchor="middle" fill="#0f172a" font-size="12" font-weight="600" font-family="system-ui, sans-serif">Débit médian de génération (tok/s) &#x2192;</text><text x="18" y="{:.1}" text-anchor="middle" transform="rotate(-90 18 {:.1})" fill="#0f172a" font-size="12" font-weight="600" font-family="system-ui, sans-serif">Score composite (%) &#x2192;</text>"##,
        pad_l + plot_w / 2.0,
        height - 14,
        pad_t + plot_h / 2.0,
        pad_t + plot_h / 2.0
    );

    let frontier_cnt = pts.iter().filter(|p| p.is_pareto).count();
    if frontier_cnt >= 2 {
        s.push_str(r##"<polyline fill="none" stroke="#0072B2" stroke-width="2.5" stroke-dasharray="6,4" points=""##);
        let mut first = true;
        for p in pts.iter().filter(|p| p.is_pareto) {
            if !first {
                s.push(' ');
            }
            first = false;
            let _ = write!(s, "{:.2},{:.2}", sx(p.tok_s), sy(p.score));
        }
        s.push_str(r##""/>"##);
    }

    let mut label_inputs = Vec::with_capacity(pts.len());
    let mut tip = String::with_capacity(128);
    for (idx, p) in pts.iter().enumerate() {
        let cx = sx(p.tok_s);
        let cy = sy(p.score);
        let color = OKABE_ITO[idx % OKABE_ITO.len()];
        let (r, stroke, sw) = if p.is_pareto {
            (8.5, "#0f172a", 2.0)
        } else {
            (6.0, "#ffffff", 1.5)
        };
        let tag = if p.is_pareto {
            "Pareto-optimal"
        } else {
            "Dominé"
        };
        tip.clear();
        let _ = write!(
            tip,
            "{} ({}) — Score: {:.1}%, Débit: {:.1} tok/s, RAM: ",
            p.model_id,
            p.quantization,
            p.score * 100.0,
            p.tok_s
        );
        match p.peak_ram_mb {
            Some(v) => {
                let _ = write!(tip, "{v:.0} Mo");
            }
            None => tip.push_str("N/A"),
        }
        let _ = write!(tip, " [{tag}]");
        let _ = write!(
            s,
            r##"<circle cx="{cx:.2}" cy="{cy:.2}" r="{r:.1}" fill="{color}" stroke="{stroke}" stroke-width="{sw}"><title>"##
        );
        escape_xml_into(&tip, &mut s);
        s.push_str("</title></circle>");
        label_inputs.push((cx, cy, p.model_id.clone()));
    }
    let placed = place_labels_no_overlap(
        &label_inputs,
        pad_l + 4.0,
        pad_l + plot_w - 4.0,
        pad_t + 14.0,
        pad_t + plot_h - 4.0,
    );
    for ((lx, ly, anchor, lbl), (_, _, full)) in placed.iter().zip(label_inputs.iter()) {
        let _ = write!(
            s,
            r##"<text x="{lx:.2}" y="{ly:.2}" text-anchor="{anchor}" fill="#0f172a" font-size="11" font-weight="600" font-family="system-ui, sans-serif"><title>"##
        );
        escape_xml_into(full, &mut s);
        s.push_str("</title>");
        escape_xml_into(lbl, &mut s);
        s.push_str("</text>");
    }
    let _ = write!(
        s,
        r##"<circle cx="{:.1}" cy="16" r="5" fill="#0072B2" stroke="#0f172a" stroke-width="1.6"/><text x="{:.1}" y="20" fill="#334155" font-size="11" font-family="system-ui, sans-serif">Optimal Pareto</text><circle cx="{:.1}" cy="16" r="4.5" fill="#94a3b8" stroke="#ffffff" stroke-width="1.2"/><text x="{:.1}" y="20" fill="#334155" font-size="11" font-family="system-ui, sans-serif">Dominé</text></svg>"##,
        pad_l + 8.0,
        pad_l + 18.0,
        pad_l + 115.0,
        pad_l + 125.0
    );
    s
}

pub fn render_latency_boxplot_svg(
    models: &[JsonValue],
    metric_key: &str,
    samples_key: &str,
    title: &str,
) -> String {
    let width = 720usize;
    let mut valid = Vec::with_capacity(models.len());
    let mut max_val = 0.0f64;
    for m in models {
        let Some(st) = m.get(metric_key) else {
            continue;
        };
        let cnt = st.get("count").and_then(JsonValue::as_i64).unwrap_or(0);
        if cnt <= 0 || st.get("p50").and_then(JsonValue::as_f64).is_none() {
            continue;
        }
        let hi = ["min", "p25", "p50", "p75", "p95", "max"]
            .iter()
            .filter_map(|k| st.get(k).and_then(JsonValue::as_f64))
            .filter(|v| v.is_finite())
            .fold(0.0f64, f64::max);
        max_val = max_val.max(hi);
        let smps = m.get(samples_key).and_then(JsonValue::as_array);
        valid.push((
            m.get("model_id").and_then(JsonValue::as_str).unwrap_or("?"),
            st,
            smps,
        ));
    }
    if valid.is_empty() {
        return empty_svg(
            title,
            &format!("Aucune mesure valide pour {title}."),
            width,
            260,
        );
    }

    let row_h = 44.0;
    let (pad_l, pad_r, pad_t, pad_b) = (158.0, 28.0, 34.0, 44.0);
    let height = (pad_t + pad_b + row_h * valid.len() as f64).max(260.0) as usize;
    let plot_w = width as f64 - pad_l - pad_r;
    let plot_h = height as f64 - pad_t - pad_b;
    let x_max = (max_val * 1.12).max(10.0);
    let sx = |v: f64| pad_l + (v.clamp(0.0, x_max) / x_max) * plot_w;

    let mut s = String::with_capacity(4096);
    let _ = write!(
        s,
        r##"<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="100%" role="img" aria-label=""##
    );
    escape_xml_into(title, &mut s);
    s.push_str(r##"" class="lb-svg"><title>"##);
    escape_xml_into(title, &mut s);
    let _ = write!(
        s,
        r##"</title><rect x="{pad_l:.1}" y="{pad_t:.1}" width="{plot_w:.1}" height="{plot_h:.1}" rx="4" fill="#f8fafc" stroke="#cbd5e1"/>"##
    );
    for i in 0..5 {
        let frac = i as f64 / 4.0;
        let gx = pad_l + plot_w * frac;
        let _ = write!(
            s,
            r##"<line x1="{gx:.1}" y1="{pad_t:.1}" x2="{gx:.1}" y2="{:.1}" stroke="#e2e8f0" stroke-dasharray="3,3"/><text x="{gx:.1}" y="{:.1}" text-anchor="middle" fill="#475569" font-size="11" font-family="system-ui, sans-serif">{:.0} ms</text>"##,
            pad_t + plot_h,
            pad_t + plot_h + 18.0,
            x_max * frac
        );
    }
    let mut tip = String::with_capacity(128);
    for (idx, (mid, st, smps_opt)) in valid.iter().enumerate() {
        let cy = pad_t + row_h * (idx as f64 + 0.5);
        let color = OKABE_ITO[idx % OKABE_ITO.len()];
        let vmin = st.get("min").and_then(JsonValue::as_f64).unwrap_or(0.0);
        let vp25 = st.get("p25").and_then(JsonValue::as_f64).unwrap_or(0.0);
        let vp50 = st.get("p50").and_then(JsonValue::as_f64).unwrap_or(0.0);
        let vp75 = st.get("p75").and_then(JsonValue::as_f64).unwrap_or(0.0);
        let vp95 = st.get("p95").and_then(JsonValue::as_f64).unwrap_or(0.0);
        let vmax = st.get("max").and_then(JsonValue::as_f64).unwrap_or(0.0);
        tip.clear();
        let _ = write!(
            tip,
            "{mid}: min={vmin:.1}ms p25={vp25:.1}ms p50={vp50:.1}ms p75={vp75:.1}ms p95={vp95:.1}ms max={vmax:.1}ms"
        );
        let bx = sx(vp25);
        let bw = (sx(vp75) - bx).max(2.0);
        let _ = write!(
            s,
            r##"<text x="{:.1}" y="{:.1}" text-anchor="end" fill="#0f172a" font-size="11.5" font-weight="600" font-family="system-ui, sans-serif"><title>"##,
            pad_l - 10.0,
            cy + 4.0
        );
        escape_xml_into(mid, &mut s);
        s.push_str("</title>");
        escape_xml_into(&truncate_lbl(mid, 20), &mut s);
        let _ = write!(
            s,
            r##"</text><line x1="{:.2}" y1="{cy:.2}" x2="{:.2}" y2="{cy:.2}" stroke="#64748b" stroke-width="1.5"/><line x1="{:.2}" y1="{:.2}" x2="{:.2}" y2="{:.2}" stroke="#64748b" stroke-width="1.5"/><line x1="{:.2}" y1="{:.2}" x2="{:.2}" y2="{:.2}" stroke="#64748b" stroke-width="1.5"/><rect x="{bx:.2}" y="{:.2}" width="{bw:.2}" height="20" rx="3" fill="{color}" fill-opacity="0.28" stroke="{color}" stroke-width="1.8"><title>"##,
            sx(vmin),
            sx(vmax),
            sx(vmin),
            cy - 7.0,
            sx(vmin),
            cy + 7.0,
            sx(vmax),
            cy - 7.0,
            sx(vmax),
            cy + 7.0,
            cy - 10.0
        );
        escape_xml_into(&tip, &mut s);
        let _ = write!(
            s,
            r##"</title></rect><line x1="{:.2}" y1="{:.2}" x2="{:.2}" y2="{:.2}" stroke="{color}" stroke-width="2.8"/><circle cx="{:.2}" cy="{cy:.2}" r="3.4" fill="#0f172a"><title>p95: {vp95:.1} ms</title></circle>"##,
            sx(vp50),
            cy - 11.0,
            sx(vp50),
            cy + 11.0,
            sx(vp95)
        );
        if let Some(arr) = smps_opt {
            let finite_cnt = arr
                .iter()
                .filter_map(JsonValue::as_f64)
                .filter(|v| v.is_finite() && *v >= 0.0)
                .count();
            let step = (finite_cnt / 40).max(1);
            for (si, sv) in arr
                .iter()
                .filter_map(JsonValue::as_f64)
                .filter(|v| v.is_finite() && *v >= 0.0)
                .step_by(step)
                .take(40)
                .enumerate()
            {
                let jitter = ((si % 5) as f64 - 2.0) * 3.0;
                let _ = write!(
                    s,
                    r##"<circle cx="{:.2}" cy="{:.2}" r="1.9" fill="{color}" fill-opacity="0.65"/>"##,
                    sx(sv),
                    cy + jitter
                );
            }
        }
    }
    let _ = write!(
        s,
        r##"<text x="{:.1}" y="{}" text-anchor="middle" fill="#0f172a" font-size="11.5" font-weight="600" font-family="system-ui, sans-serif">"##,
        pad_l + plot_w / 2.0,
        height - 10
    );
    escape_xml_into(title, &mut s);
    s.push_str(" — boîte p25-p75, barre p50, point noir p95</text></svg>");
    s
}

pub fn render_task_breakdown_svg(models: &[JsonValue], tasks: &[String]) -> String {
    let width = 720usize;
    let height = 320usize;
    if models.is_empty() || tasks.is_empty() {
        return empty_svg(
            "Scores par suite",
            "Aucune donnée par tâche disponible.",
            width,
            height,
        );
    }
    let (pad_l, pad_r, pad_t, pad_b) = (58.0, 24.0, 44.0, 56.0);
    let plot_w = width as f64 - pad_l - pad_r;
    let plot_h = height as f64 - pad_t - pad_b;
    let group_w = plot_w / tasks.len() as f64;
    let bar_w = ((group_w * 0.78) / models.len() as f64 - 2.0).clamp(6.0, 42.0);

    let mut s = String::with_capacity(4096);
    let _ = write!(
        s,
        r##"<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="100%" role="img" aria-label="Scores par suite" class="lb-svg"><title>Comparaison des scores moyens (%) par suite</title><rect x="{pad_l:.1}" y="{pad_t:.1}" width="{plot_w:.1}" height="{plot_h:.1}" rx="4" fill="#f8fafc" stroke="#cbd5e1"/>"##
    );
    for i in 0..5 {
        let frac = i as f64 / 4.0;
        let gy = pad_t + plot_h * (1.0 - frac);
        let _ = write!(
            s,
            r##"<line x1="{pad_l:.1}" y1="{gy:.1}" x2="{:.1}" y2="{gy:.1}" stroke="#e2e8f0" stroke-dasharray="3,3"/><text x="{:.1}" y="{:.1}" text-anchor="end" fill="#475569" font-size="11" font-family="system-ui, sans-serif">{:.0}%</text>"##,
            pad_l + plot_w,
            pad_l - 8.0,
            gy + 4.0,
            frac * 100.0
        );
    }
    let mut leg_x = pad_l;
    for (mi, m) in models.iter().take(8).enumerate() {
        let color = OKABE_ITO[mi % OKABE_ITO.len()];
        let lbl = truncate_lbl(
            m.get("model_id").and_then(JsonValue::as_str).unwrap_or("?"),
            14,
        );
        let _ = write!(
            s,
            r##"<rect x="{leg_x:.1}" y="12" width="10" height="10" rx="2" fill="{color}"/><text x="{:.1}" y="21" fill="#334155" font-size="10.5" font-family="system-ui, sans-serif">"##,
            leg_x + 14.0
        );
        escape_xml_into(&lbl, &mut s);
        s.push_str("</text>");
        leg_x += (lbl.chars().count() as f64 * 6.4 + 26.0).max(72.0);
        if leg_x > width as f64 - 80.0 {
            break;
        }
    }
    let mut tip = String::with_capacity(96);
    for (ti, tname) in tasks.iter().enumerate() {
        let center = pad_l + group_w * (ti as f64 + 0.5);
        let total_w = models.len() as f64 * bar_w + (models.len().saturating_sub(1)) as f64 * 2.0;
        let start_x = center - total_w / 2.0;
        for (mi, m) in models.iter().enumerate() {
            let color = OKABE_ITO[mi % OKABE_ITO.len()];
            let tinfo = m.get("tasks").and_then(|t| t.get(tname));
            let sc = tinfo
                .and_then(|ti| ti.get("mean_score"))
                .and_then(JsonValue::as_f64);
            let val = sc
                .filter(|v| v.is_finite())
                .map(|v| v.clamp(0.0, 1.0))
                .unwrap_or(0.0);
            let bh = val * plot_h;
            let bx = start_x + mi as f64 * (bar_w + 2.0);
            let by = pad_t + plot_h - bh;
            let mid = m.get("model_id").and_then(JsonValue::as_str).unwrap_or("?");
            let ppl = tinfo
                .and_then(|ti| ti.get("mean_perplexity"))
                .and_then(JsonValue::as_f64);
            tip.clear();
            if sc.is_some() {
                let _ = write!(tip, "{mid} — {tname}: {:.1}%", val * 100.0);
                if let Some(pv) = ppl.filter(|v| v.is_finite()) {
                    let _ = write!(tip, " | PPL={pv:.2}");
                }
            } else {
                let _ = write!(tip, "{mid} — {tname}: N/A");
            }
            let _ = write!(
                s,
                r##"<rect x="{bx:.2}" y="{by:.2}" width="{bar_w:.2}" height="{bh:.2}" rx="2" fill="{color}"><title>"##
            );
            escape_xml_into(&tip, &mut s);
            s.push_str("</title></rect>");
        }
        let lbl = match tname.as_str() {
            "math_reasoning" => "Maths".to_string(),
            "code_gen" => "Code Python".to_string(),
            "perplexity" => "Perplexité (norm.)".to_string(),
            "format_compliance" => "JSON Strict".to_string(),
            other => truncate_lbl(other, 18),
        };
        let _ = write!(
            s,
            r##"<text x="{center:.2}" y="{:.1}" text-anchor="middle" fill="#0f172a" font-size="11.5" font-weight="600" font-family="system-ui, sans-serif">"##,
            pad_t + plot_h + 20.0
        );
        escape_xml_into(&lbl, &mut s);
        s.push_str("</text>");
    }
    s.push_str("</svg>");
    s
}
