//! Générateur de rapport HTML5 autonome (fichier unique, zéro CDN, SVG purs, diff côte à côte, XSS-safe).

use crate::json::{self, JsonValue};
use crate::report_charts::{
    compute_pareto_frontier, escape_xml, escape_xml_into, render_latency_boxplot_svg,
    render_pareto_svg, render_task_breakdown_svg, ParetoPoint,
};
use crate::storage::BenchmarkStorage;
use std::borrow::Cow;
use std::collections::BTreeSet;
use std::fmt::Write;
use std::fs;
use std::path::Path;

pub const MAX_DIFF_CHARS: usize = 4000;

fn truncate_display(text: &str, limit: usize) -> (Cow<'_, str>, bool, usize) {
    let bytes = text.len();
    if bytes <= limit || text.chars().count() <= limit {
        (Cow::Borrowed(text), false, bytes)
    } else {
        let mut end = bytes;
        for (i, (idx, _)) in text.char_indices().enumerate() {
            if i == limit {
                end = idx;
                break;
            }
        }
        (Cow::Borrowed(&text[..end]), true, bytes)
    }
}

#[inline]
fn write_pct(out: &mut String, val: Option<f64>) {
    match val {
        Some(v) if v.is_finite() => {
            let _ = write!(out, "{:.1}%", v * 100.0);
        }
        _ => out.push_str("N/A"),
    }
}

#[inline]
fn write_f(out: &mut String, val: Option<f64>, suffix: &str, digits: usize) {
    match val {
        Some(v) if v.is_finite() => {
            let _ = write!(out, "{v:.digits$}{suffix}");
        }
        _ => out.push_str("N/A"),
    }
}

/// Écrit le diff côte à côte directement dans `out` sans allocations intermédiaires par ligne.
pub fn build_side_by_side_diff_html_into(
    reference_text: &str,
    candidate_text: &str,
    out: &mut String,
) {
    let (ref_disp, ref_trunc, ref_bytes) = truncate_display(reference_text, MAX_DIFF_CHARS);
    let (cand_disp, cand_trunc, cand_bytes) = truncate_display(candidate_text, MAX_DIFF_CHARS);
    let mut ref_iter = ref_disp.lines();
    let mut cand_iter = cand_disp.lines();
    let mut ref_empty_pending = ref_disp.is_empty();
    let mut cand_empty_pending = cand_disp.is_empty();

    out.reserve(ref_disp.len() + cand_disp.len() + 256);
    out.push_str(r#"<table class="diff-table"><thead><tr><th colspan="2">Référence / Meilleur modèle passant</th><th colspan="2">Sortie du modèle évalué</th></tr></thead><tbody>"#);
    let mut i = 0usize;
    loop {
        let l_opt = if ref_empty_pending {
            ref_empty_pending = false;
            Some("")
        } else {
            ref_iter.next()
        };
        let r_opt = if cand_empty_pending {
            cand_empty_pending = false;
            Some("")
        } else {
            cand_iter.next()
        };
        if l_opt.is_none() && r_opt.is_none() {
            break;
        }
        let l = l_opt.unwrap_or("");
        let r = r_opt.unwrap_or("");
        let cls = if l == r {
            "diff-eq"
        } else if l_opt.is_none() {
            "diff-ins"
        } else if r_opt.is_none() {
            "diff-del"
        } else {
            "diff-rep"
        };
        let _ = write!(out, r#"<tr class="{cls}"><td class="ln">"#);
        if l_opt.is_some() {
            let _ = write!(out, "{}", i + 1);
        }
        out.push_str(r#"</td><td class="code">"#);
        escape_xml_into(l, out);
        out.push_str(r#"</td><td class="ln">"#);
        if r_opt.is_some() {
            let _ = write!(out, "{}", i + 1);
        }
        out.push_str(r#"</td><td class="code">"#);
        escape_xml_into(r, out);
        out.push_str("</td></tr>");
        i += 1;
    }
    out.push_str("</tbody></table>");
    if ref_trunc || cand_trunc {
        let _ = write!(
            out,
            r#"<div class="diff-trunc-note">Sortie tronquée pour affichage (référence: {ref_bytes} o, candidat: {cand_bytes} o, limite: {MAX_DIFF_CHARS} caractères).</div>"#
        );
    }
}

/// Diff côte à côte par comparaison ligne à ligne (bornée en taille) avec échappement HTML intégral.
pub fn build_side_by_side_diff_html(reference_text: &str, candidate_text: &str) -> String {
    let mut out = String::with_capacity(reference_text.len() + candidate_text.len() + 256);
    build_side_by_side_diff_html_into(reference_text, candidate_text, &mut out);
    out
}

fn format_diagnostics(diags: Option<&JsonValue>) -> String {
    let Some(obj) = diags.and_then(JsonValue::as_object) else {
        return String::new();
    };
    let mut bits = Vec::new();
    for (k, lbl) in [
        ("mismatch_reason", "motif"),
        ("extraction_method", "extraction"),
        ("normalized_extracted", "extrait"),
        ("normalized_expected", "attendu"),
        ("termination_reason", "fin"),
        ("parse_error", "json"),
    ] {
        if let Some(s) = obj.get(k).and_then(JsonValue::as_str) {
            if !s.is_empty() {
                bits.push(format!("{lbl}={s}"));
            }
        }
    }
    if let (Some(tp), Some(tt)) = (
        obj.get("tests_passed").and_then(JsonValue::as_i64),
        obj.get("tests_total").and_then(JsonValue::as_i64),
    ) {
        bits.push(format!("tests={tp}/{tt}"));
    }
    if obj.get("wrapped_in_markdown").and_then(JsonValue::as_bool) == Some(true) {
        bits.push("markdown_fence_detecte".into());
    }
    if let Some(errs) = obj.get("errors").and_then(JsonValue::as_array) {
        if !errs.is_empty() {
            let joined: Vec<&str> = errs.iter().take(3).filter_map(JsonValue::as_str).collect();
            bits.push(format!("schema={}", joined.join("; ")));
        }
    }
    if let Some(se) = obj.get("sandbox_error").and_then(JsonValue::as_str) {
        if !se.is_empty() {
            let short: String = se.chars().take(180).collect();
            bits.push(format!("sandbox={short}"));
        }
    }
    bits.join(" · ")
}

const CSS: &str = r#"
:root { --bg: #f1f5f9; --surface: #ffffff; --border: #cbd5e1; --ink: #0f172a; --muted: #475569; --accent: #0072B2; --mono: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace; }
@media (prefers-color-scheme: dark) { :root { --bg: #0f172a; --surface: #1e293b; --border: #334155; --ink: #f8fafc; --muted: #94a3b8; } }
* { box-sizing: border-box; }
body { margin: 0; padding: 24px; font-family: system-ui, -apple-system, Segoe UI, Roboto, sans-serif; background: var(--bg); color: var(--ink); line-height: 1.45; }
.container { max-width: 1240px; margin: 0 auto; }
header.hero { background: var(--surface); border: 1px solid var(--border); border-radius: 14px; padding: 22px 26px; margin-bottom: 18px; display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center; gap: 12px; }
header.hero h1 { margin: 0; font-size: 1.65rem; }
.subtitle { color: var(--muted); font-size: 0.9rem; margin-top: 4px; }
.badge { display: inline-block; padding: 4px 10px; border-radius: 999px; font-size: 0.78rem; font-weight: 700; background: #e0f2fe; color: #0369a1; }
.badge-ok { background: #d1fae5; color: #065f46; }
.badge-fail { background: #fee2e2; color: #991b1b; }
.badge-warn { background: #fef3c7; color: #92400e; }
.kpi-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(190px, 1fr)); gap: 14px; margin-bottom: 18px; }
.kpi { background: var(--surface); border: 1px solid var(--border); border-radius: 12px; padding: 14px 18px; }
.kpi .label { color: var(--muted); font-size: 0.78rem; text-transform: uppercase; letter-spacing: 0.05em; }
.kpi .value { font-size: 1.45rem; font-weight: 700; margin-top: 4px; }
.card { background: var(--surface); border: 1px solid var(--border); border-radius: 14px; padding: 18px 22px; margin-bottom: 18px; }
.card h2 { margin: 0 0 12px 0; font-size: 1.15rem; }
.chart-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(360px, 1fr)); gap: 16px; }
.lb-svg { display: block; max-width: 100%; height: auto; background: #ffffff; border-radius: 8px; }
.table-wrap { overflow-x: auto; }
table.summary { width: 100%; border-collapse: collapse; font-size: 0.88rem; }
table.summary th, table.summary td { padding: 9px 10px; border-bottom: 1px solid var(--border); text-align: left; white-space: nowrap; }
table.summary th { cursor: pointer; user-select: none; color: var(--muted); font-size: 0.78rem; text-transform: uppercase; }
table.summary th:hover { color: var(--accent); }
table.summary td.num { font-variant-numeric: tabular-nums; text-align: right; }
.filters { display: flex; flex-wrap: wrap; gap: 10px; margin-bottom: 12px; align-items: center; }
.filters select, .filters input { padding: 6px 10px; border: 1px solid var(--border); border-radius: 8px; background: var(--surface); color: var(--ink); font-size: 0.86rem; }
details.diff-card { border: 1px solid var(--border); border-radius: 10px; margin-bottom: 10px; overflow: hidden; }
details.diff-card summary { padding: 10px 14px; cursor: pointer; font-weight: 600; font-size: 0.9rem; display: flex; flex-wrap: wrap; justify-content: space-between; gap: 8px; background: rgba(100,116,139,0.08); }
.diff-body { padding: 12px 14px; }
.diff-meta { font-size: 0.82rem; color: var(--muted); margin-bottom: 8px; font-family: var(--mono); }
.diff-prompt { font-size: 0.86rem; margin-bottom: 10px; white-space: pre-wrap; }
table.diff-table { width: 100%; border-collapse: collapse; font-family: var(--mono); font-size: 0.78rem; table-layout: fixed; }
table.diff-table th { background: rgba(100,116,139,0.14); padding: 6px 8px; text-align: left; border-bottom: 1px solid var(--border); }
table.diff-table td.ln { width: 34px; color: var(--muted); text-align: right; padding: 2px 6px; border-right: 1px solid var(--border); }
table.diff-table td.code { padding: 2px 8px; white-space: pre-wrap; word-break: break-word; vertical-align: top; }
tr.diff-del td.code { background: rgba(213,94,0,0.12); }
tr.diff-ins td.code { background: rgba(0,158,115,0.12); }
tr.diff-rep td.code { background: rgba(230,159,0,0.14); }
.diff-trunc-note { font-size: 0.78rem; color: #D55E00; margin-top: 6px; }
.model-diff-block { margin-top: 10px; padding-top: 10px; border-top: 1px dashed var(--border); }
footer.repro { color: var(--muted); font-size: 0.8rem; margin-top: 20px; padding: 12px 16px; border-top: 1px solid var(--border); }
.mono { font-family: var(--mono); }
"#;

const INLINE_JS: &str = r#"
(function() {
  var table = document.getElementById("lb-summary-table");
  if (table) {
    var headers = table.querySelectorAll("thead th[data-sort-col]");
    var state = { col: -1, asc: false };
    headers.forEach(function(th) {
      th.addEventListener("click", function() {
        var col = parseInt(th.dataset.sortCol || "0", 10);
        var isNum = th.dataset.sortType === "num";
        var asc = state.col === col ? !state.asc : !isNum;
        state = { col: col, asc: asc };
        var tbody = table.querySelector("tbody");
        var rows = Array.prototype.slice.call(tbody.querySelectorAll("tr"));
        rows.sort(function(a, b) {
          var ca = a.children[col]; var cb = b.children[col];
          var va = (ca && ca.dataset.sortVal !== undefined) ? ca.dataset.sortVal : (ca ? ca.textContent : "");
          var vb = (cb && cb.dataset.sortVal !== undefined) ? cb.dataset.sortVal : (cb ? cb.textContent : "");
          if (isNum) {
            var na = va === "" ? -1e18 : parseFloat(va);
            var nb = vb === "" ? -1e18 : parseFloat(vb);
            return asc ? (na - nb) : (nb - na);
          }
          return asc ? va.localeCompare(vb) : vb.localeCompare(va);
        });
        rows.forEach(function(r) { tbody.appendChild(r); });
      });
    });
  }
  var taskSel = document.getElementById("lb-filter-task");
  var modelSel = document.getElementById("lb-filter-model");
  var queryInp = document.getElementById("lb-filter-query");
  var counter = document.getElementById("lb-diff-count");
  var cards = Array.prototype.slice.call(document.querySelectorAll("details.diff-card"));
  function applyFilters() {
    var t = taskSel ? taskSel.value : "";
    var m = modelSel ? modelSel.value : "";
    var q = queryInp ? queryInp.value.toLowerCase().trim() : "";
    var shown = 0;
    cards.forEach(function(card) {
      var okT = !t || card.dataset.task === t;
      var fm = (card.dataset.failedModels || "").split(",");
      var okM = !m || fm.indexOf(m) !== -1;
      var hay = (card.dataset.search || "").toLowerCase();
      var okQ = !q || hay.indexOf(q) !== -1;
      var vis = okT && okM && okQ;
      card.hidden = !vis;
      if (vis) { shown += 1; }
    });
    if (counter) { counter.textContent = shown + " / " + cards.length + " question(s) affichée(s)"; }
  }
  if (taskSel) { taskSel.addEventListener("change", applyFilters); }
  if (modelSel) { modelSel.addEventListener("change", applyFilters); }
  if (queryInp) { queryInp.addEventListener("input", applyFilters); }
  applyFilters();
})();
"#;

pub fn generate_html_report(analytics: &JsonValue) -> String {
    let run = analytics.get("run");
    let env = analytics.get("env");
    let tasks: Vec<&str> = analytics
        .get("tasks")
        .and_then(JsonValue::as_array)
        .map(|a| a.iter().filter_map(JsonValue::as_str).collect())
        .unwrap_or_default();
    let models: &[JsonValue] = analytics
        .get("models")
        .and_then(JsonValue::as_array)
        .unwrap_or(&[]);
    let failed_qs: &[JsonValue] = analytics
        .get("failed_questions")
        .and_then(JsonValue::as_array)
        .unwrap_or(&[]);

    let mut p_in = Vec::with_capacity(models.len());
    for m in models {
        if let (Some(sc), Some(tps)) = (
            m.get("composite_score").and_then(JsonValue::as_f64),
            m.get("gen_tok_s_stats")
                .and_then(|s| s.get("p50"))
                .and_then(JsonValue::as_f64),
        ) {
            p_in.push(ParetoPoint {
                model_id: m
                    .get("model_id")
                    .and_then(JsonValue::as_str)
                    .unwrap_or("?")
                    .into(),
                score: sc,
                tok_s: tps,
                is_pareto: false,
                quantization: String::new(),
                peak_ram_mb: None,
            });
        }
    }
    let pareto_ids: BTreeSet<String> = compute_pareto_frontier(&p_in)
        .into_iter()
        .filter(|p| p.is_pareto)
        .map(|p| p.model_id)
        .collect();

    let best_model = models
        .iter()
        .filter_map(|m| Some((m.get("composite_score").and_then(JsonValue::as_f64)?, m)))
        .max_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
    let fastest_model = models
        .iter()
        .filter_map(|m| {
            Some((
                m.get("gen_tok_s_stats")
                    .and_then(|s| s.get("p50"))
                    .and_then(JsonValue::as_f64)?,
                m,
            ))
        })
        .max_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
    let total_errors: i64 = models
        .iter()
        .map(|m| {
            m.get("error_items")
                .and_then(JsonValue::as_i64)
                .unwrap_or(0)
        })
        .sum();

    let run_name = run
        .and_then(|r| r.get("name"))
        .and_then(JsonValue::as_str)
        .unwrap_or("Benchmark");
    let run_id = run
        .and_then(|r| r.get("run_id"))
        .and_then(JsonValue::as_str)
        .unwrap_or("n/a");
    let run_status = run
        .and_then(|r| r.get("status"))
        .and_then(JsonValue::as_str)
        .unwrap_or("unknown");
    let fp = run
        .and_then(|r| r.get("config_fingerprint"))
        .and_then(JsonValue::as_str)
        .unwrap_or("");
    let status_cls = match run_status {
        "completed" => "badge-ok",
        "interrupted" => "badge-warn",
        _ => "badge-fail",
    };

    let mut task_headers = String::with_capacity(tasks.len() * 64);
    for (idx, t) in tasks.iter().enumerate() {
        let _ = write!(
            task_headers,
            r#"<th data-sort-col="{}" data-sort-type="num">"#,
            4 + idx
        );
        escape_xml_into(t, &mut task_headers);
        task_headers.push_str("</th>");
    }
    let base_after = 4 + tasks.len();

    let mut sorted_models: Vec<&JsonValue> = models.iter().collect();
    sorted_models.sort_by(|a, b| {
        let sa = a
            .get("composite_score")
            .and_then(JsonValue::as_f64)
            .unwrap_or(-1.0);
        let sb = b
            .get("composite_score")
            .and_then(JsonValue::as_f64)
            .unwrap_or(-1.0);
        sb.partial_cmp(&sa).unwrap_or(std::cmp::Ordering::Equal)
    });

    let mut summary_rows = String::with_capacity(sorted_models.len() * 512);
    let mut t_cells = String::with_capacity(tasks.len() * 64);
    for m in &sorted_models {
        let mid = m.get("model_id").and_then(JsonValue::as_str).unwrap_or("?");
        let quant = m
            .get("quantization")
            .and_then(JsonValue::as_str)
            .unwrap_or("unknown");
        let mpath = m
            .get("model_path")
            .and_then(JsonValue::as_str)
            .unwrap_or("");
        let mst = m.get("status").and_then(JsonValue::as_str).unwrap_or("?");
        let st_cls = match mst {
            "completed" => "badge-ok",
            "interrupted" => "badge-warn",
            _ => "badge-fail",
        };
        let comp = m.get("composite_score").and_then(JsonValue::as_f64);
        t_cells.clear();
        for t in &tasks {
            let tinfo = m.get("tasks").and_then(|tm| tm.get(t));
            let sc = tinfo
                .and_then(|ti| ti.get("mean_score"))
                .and_then(JsonValue::as_f64);
            t_cells.push_str(r#"<td class="num" data-sort-val=""#);
            if let Some(v) = sc {
                let _ = write!(t_cells, "{v:.6}");
            }
            t_cells.push_str(r#"">"#);
            if *t == "perplexity" {
                if let Some(ppl) = tinfo
                    .and_then(|ti| ti.get("mean_perplexity"))
                    .and_then(JsonValue::as_f64)
                {
                    write_pct(&mut t_cells, sc);
                    let _ = write!(t_cells, " (PPL {ppl:.2})");
                } else {
                    write_pct(&mut t_cells, sc);
                }
            } else {
                write_pct(&mut t_cells, sc);
            }
            t_cells.push_str("</td>");
        }
        let p_badge = if pareto_ids.contains(mid) {
            r#" <span class="badge badge-ok">Pareto</span>"#
        } else {
            ""
        };
        let gen_p50 = m
            .get("gen_tok_s_stats")
            .and_then(|s| s.get("p50"))
            .and_then(JsonValue::as_f64);
        let prm_p50 = m
            .get("prompt_tok_s_stats")
            .and_then(|s| s.get("p50"))
            .and_then(JsonValue::as_f64);
        let ttft_p50 = m
            .get("ttft_stats")
            .and_then(|s| s.get("p50"))
            .and_then(JsonValue::as_f64);
        let ram = m.get("peak_ram_mb").and_then(JsonValue::as_f64);
        let vram = m.get("peak_vram_mb").and_then(JsonValue::as_f64);
        let errs = m
            .get("error_items")
            .and_then(JsonValue::as_i64)
            .unwrap_or(0);
        let restarts = m
            .get("restart_count")
            .and_then(JsonValue::as_i64)
            .unwrap_or(0);

        let mid_e = escape_xml(mid);
        let path_e = escape_xml(mpath);
        let q_e = escape_xml(quant);
        let st_e = escape_xml(mst);
        let _ = write!(
            summary_rows,
            r#"<tr><td data-sort-val="{mid_e}"><strong>{mid_e}</strong>{p_badge}<div class="subtitle mono">{path_e}</div></td><td data-sort-val="{q_e}">{q_e}</td><td data-sort-val="{st_e}"><span class="badge {st_cls}">{st_e}</span></td><td class="num" data-sort-val=""#
        );
        if let Some(v) = comp {
            let _ = write!(summary_rows, "{v:.6}");
        }
        summary_rows.push_str(r#""><strong>"#);
        write_pct(&mut summary_rows, comp);
        summary_rows.push_str("</strong></td>");
        summary_rows.push_str(&t_cells);
        for (val, suffix, digits) in [
            (gen_p50, " tok/s", 1),
            (prm_p50, " tok/s", 1),
            (ttft_p50, " ms", 1),
            (ram, " Mo", 1),
            (vram, " Mo", 0),
        ] {
            summary_rows.push_str(r#"<td class="num" data-sort-val=""#);
            if let Some(v) = val {
                let _ = write!(summary_rows, "{v:.3}");
            }
            summary_rows.push_str(r#"">"#);
            write_f(&mut summary_rows, val, suffix, digits);
            summary_rows.push_str("</td>");
        }
        let _ = write!(
            summary_rows,
            r#"<td class="num" data-sort-val="{errs}">{errs}</td><td class="num" data-sort-val="{restarts}">{restarts}</td></tr>"#
        );
    }

    let task_strings: Vec<String> = tasks.iter().map(|s| (*s).to_string()).collect();
    let pareto_svg = render_pareto_svg(models);
    let task_svg = render_task_breakdown_svg(models, &task_strings);
    let ttft_svg = render_latency_boxplot_svg(
        models,
        "ttft_stats",
        "ttft_samples",
        "Distribution TTFT (ms)",
    );
    let lat_svg = render_latency_boxplot_svg(
        models,
        "latency_stats",
        "latency_samples",
        "Distribution latence totale (ms)",
    );

    let mut task_opts = String::with_capacity(tasks.len() * 48);
    for t in &tasks {
        task_opts.push_str(r#"<option value=""#);
        escape_xml_into(t, &mut task_opts);
        task_opts.push_str(r#"">"#);
        escape_xml_into(t, &mut task_opts);
        task_opts.push_str("</option>");
    }
    let mut model_opts = String::with_capacity(models.len() * 48);
    for m in models {
        let mid = m.get("model_id").and_then(JsonValue::as_str).unwrap_or("");
        model_opts.push_str(r#"<option value=""#);
        escape_xml_into(mid, &mut model_opts);
        model_opts.push_str(r#"">"#);
        escape_xml_into(mid, &mut model_opts);
        model_opts.push_str("</option>");
    }

    let mut diff_cards = String::with_capacity(failed_qs.len() * 768);
    let mut blocks = String::with_capacity(1024);
    let mut failed_mids: Vec<&str> = Vec::new();
    let mut search_blob = String::with_capacity(256);
    for q in failed_qs {
        let tn = q.get("task_name").and_then(JsonValue::as_str).unwrap_or("");
        let iid = q.get("item_id").and_then(JsonValue::as_str).unwrap_or("");
        let prompt = q.get("prompt").and_then(JsonValue::as_str).unwrap_or("");
        let expected = q.get("expected").and_then(JsonValue::as_str).unwrap_or("");
        let Some(per_m) = q.get("models").and_then(JsonValue::as_object) else {
            continue;
        };
        let (ref_text, ref_label) = per_m
            .iter()
            .find(|(_, md)| {
                md.get("passed").and_then(JsonValue::as_bool) == Some(true)
                    && md.get("status").and_then(JsonValue::as_str) == Some("completed")
                    && md
                        .get("output")
                        .and_then(JsonValue::as_str)
                        .is_some_and(|s| !s.is_empty())
            })
            .map(|(mid, md)| {
                (
                    md.get("output").and_then(JsonValue::as_str).unwrap_or(""),
                    Cow::Owned(format!("Modèle passant ({mid})")),
                )
            })
            .unwrap_or_else(|| (expected, Cow::Borrowed("Attendu (référence)")));

        failed_mids.clear();
        blocks.clear();
        for (mid, md) in per_m {
            let ok = md.get("passed").and_then(JsonValue::as_bool) == Some(true)
                && md.get("status").and_then(JsonValue::as_str) == Some("completed");
            if ok {
                continue;
            }
            failed_mids.push(mid.as_str());
            let diag_txt = format_diagnostics(md.get("diagnostics"));
            let err_txt = md
                .get("error_message")
                .and_then(JsonValue::as_str)
                .unwrap_or("");
            let out_s = md.get("output").and_then(JsonValue::as_str).unwrap_or("");
            let cand_cow: Cow<'_, str> = if !out_s.is_empty() {
                Cow::Borrowed(out_s)
            } else if !err_txt.is_empty() {
                Cow::Owned(format!("[AUCUNE SORTIE — {err_txt}]"))
            } else {
                Cow::Borrowed("[VIDE]")
            };
            let st_s = md
                .get("status")
                .and_then(JsonValue::as_str)
                .unwrap_or("failed");
            let cat_s = md
                .get("error_category")
                .and_then(JsonValue::as_str)
                .unwrap_or("none");
            blocks.push_str(r#"<div class="model-diff-block"><div><strong>"#);
            escape_xml_into(mid, &mut blocks);
            blocks.push_str(r#"</strong> <span class="badge badge-fail">"#);
            escape_xml_into(st_s, &mut blocks);
            blocks.push_str("</span>");
            if cat_s != "none" {
                blocks.push_str(r#" <span class="badge badge-warn">"#);
                escape_xml_into(cat_s, &mut blocks);
                blocks.push_str("</span>");
            }
            blocks.push_str(r#" <span class="subtitle">score="#);
            write_pct(&mut blocks, md.get("score").and_then(JsonValue::as_f64));
            blocks.push_str(" · TTFT=");
            write_f(
                &mut blocks,
                md.get("ttft_ms").and_then(JsonValue::as_f64),
                " ms",
                1,
            );
            blocks.push_str("</span></div>");
            if !diag_txt.is_empty() {
                blocks.push_str(r#"<div class="diff-meta">"#);
                escape_xml_into(&diag_txt, &mut blocks);
                blocks.push_str("</div>");
            }
            if !err_txt.is_empty() {
                blocks.push_str(r#"<div class="diff-meta">erreur="#);
                escape_xml_into(err_txt, &mut blocks);
                blocks.push_str("</div>");
            }
            build_side_by_side_diff_html_into(ref_text, &cand_cow, &mut blocks);
            blocks.push_str("</div>");
        }
        let (short_prompt, _, _) = truncate_display(prompt, 1200);
        search_blob.clear();
        let _ = write!(search_blob, "{tn} {iid} {prompt}");
        for fm in &failed_mids {
            search_blob.push(' ');
            search_blob.push_str(fm);
        }
        diff_cards.push_str(r#"<details class="diff-card" data-task=""#);
        escape_xml_into(tn, &mut diff_cards);
        diff_cards.push_str(r#"" data-failed-models=""#);
        for (i, fm) in failed_mids.iter().enumerate() {
            if i > 0 {
                diff_cards.push(',');
            }
            escape_xml_into(fm, &mut diff_cards);
        }
        diff_cards.push_str(r#"" data-search=""#);
        escape_xml_into(&search_blob, &mut diff_cards);
        diff_cards.push_str(r#""><summary><span>["#);
        escape_xml_into(tn, &mut diff_cards);
        diff_cards.push_str("] <strong>");
        escape_xml_into(iid, &mut diff_cards);
        diff_cards.push_str("</strong> — ");
        for (i, fm) in failed_mids.iter().enumerate() {
            if i > 0 {
                diff_cards.push_str(", ");
            }
            escape_xml_into(fm, &mut diff_cards);
        }
        let _ = write!(
            diff_cards,
            r#"</span><span class="badge badge-fail">{} échec(s)</span></summary><div class="diff-body"><div class="diff-meta">Source : "#,
            failed_mids.len()
        );
        escape_xml_into(&ref_label, &mut diff_cards);
        diff_cards.push_str(r#"</div><div class="diff-prompt"><strong>Prompt :</strong> "#);
        escape_xml_into(&short_prompt, &mut diff_cards);
        diff_cards.push_str("</div>");
        diff_cards.push_str(&blocks);
        diff_cards.push_str("</div></details>");
    }
    let diffs_html = if diff_cards.is_empty() {
        r#"<p class="subtitle">Aucun échec ni divergence détectée sur l'ensemble du run.</p>"#
            .to_string()
    } else {
        diff_cards
    };

    let mut meta_map = std::collections::BTreeMap::new();
    meta_map.insert("run_id".into(), JsonValue::Str(run_id.into()));
    meta_map.insert("config_fingerprint".into(), JsonValue::Str(fp.into()));
    meta_map.insert("env".into(), env.cloned().unwrap_or(JsonValue::Null));
    let repro_json = JsonValue::Object(meta_map).to_html_safe_json();

    let mut best_val = String::with_capacity(12);
    if let Some((v, _)) = best_model {
        write_pct(&mut best_val, Some(v));
    } else {
        best_val.push_str("N/A");
    }
    let best_name = best_model
        .and_then(|(_, m)| m.get("model_id").and_then(JsonValue::as_str))
        .unwrap_or("");
    let mut fast_val = String::with_capacity(16);
    if let Some((v, _)) = fastest_model {
        write_f(&mut fast_val, Some(v), " tok/s", 1);
    } else {
        fast_val.push_str("N/A");
    }
    let fast_name = fastest_model
        .and_then(|(_, m)| m.get("model_id").and_then(JsonValue::as_str))
        .unwrap_or("");
    let total_rec = analytics
        .get("total_records")
        .and_then(JsonValue::as_i64)
        .unwrap_or(0);
    let runtime_s = env
        .and_then(|e| e.get("runtime"))
        .and_then(JsonValue::as_str)
        .unwrap_or("rust+x86_64-asm");
    let arch_s = env
        .and_then(|e| e.get("arch"))
        .and_then(JsonValue::as_str)
        .unwrap_or("x86_64");
    let asm_s = env
        .and_then(|e| e.get("asm_backend"))
        .and_then(JsonValue::as_str)
        .unwrap_or("syscalls+sse2+rdtscp");
    let cpus = env
        .and_then(|e| e.get("cpu_count"))
        .and_then(JsonValue::as_i64)
        .unwrap_or(1);

    format!(
        r#"<!DOCTYPE html>
<html lang="fr">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1"/>
<title>llamabench — {name_e}</title>
<style>{CSS}</style>
</head>
<body>
<div class="container">
  <header class="hero">
    <div>
      <h1>llamabench — {name_e}</h1>
      <div class="subtitle">Run <span class="mono">{rid_e}</span> · Runtime <strong>{rt_e}</strong> ({arch_e}) · Fingerprint <span class="mono">{fp_short}</span></div>
    </div>
    <span class="badge {status_cls}">{st_e}</span>
  </header>
  <section class="kpi-grid" aria-label="Indicateurs clés">
    <div class="kpi"><div class="label">Modèles évalués</div><div class="value">{m_cnt}</div></div>
    <div class="kpi"><div class="label">Meilleur score</div><div class="value">{bv}</div><div class="subtitle">{bn}</div></div>
    <div class="kpi"><div class="label">Plus rapide (p50)</div><div class="value">{fv}</div><div class="subtitle">{fn_}</div></div>
    <div class="kpi"><div class="label">Résultats enregistrés</div><div class="value">{total_rec}</div><div class="subtitle">{total_errors} erreur(s)/timeout(s)</div></div>
  </section>
  <section class="card">
    <h2>Tableau de synthèse comparatif (cliquez un en-tête pour trier)</h2>
    <div class="table-wrap">
      <table class="summary" id="lb-summary-table">
        <thead><tr>
          <th data-sort-col="0" data-sort-type="str">Modèle</th>
          <th data-sort-col="1" data-sort-type="str">Quant</th>
          <th data-sort-col="2" data-sort-type="str">Statut</th>
          <th data-sort-col="3" data-sort-type="num">Score global</th>
          {task_headers}
          <th data-sort-col="{base_after}" data-sort-type="num">Gen p50</th>
          <th data-sort-col="{b1}" data-sort-type="num">Prompt p50</th>
          <th data-sort-col="{b2}" data-sort-type="num">TTFT p50</th>
          <th data-sort-col="{b3}" data-sort-type="num">RAM pic</th>
          <th data-sort-col="{b4}" data-sort-type="num">VRAM pic</th>
          <th data-sort-col="{b5}" data-sort-type="num">Erreurs</th>
          <th data-sort-col="{b6}" data-sort-type="num">Restarts</th>
        </tr></thead>
        <tbody>{summary_rows}</tbody>
      </table>
    </div>
  </section>
  <section class="card">
    <h2>Frontière de Pareto &amp; profils par suite</h2>
    <div class="chart-grid"><div>{pareto_svg}</div><div>{task_svg}</div></div>
  </section>
  <section class="card">
    <h2>Distributions de latence (cold start exclu via warmup)</h2>
    <div class="chart-grid"><div>{ttft_svg}</div><div>{lat_svg}</div></div>
  </section>
  <section class="card">
    <h2>Diff côte à côte des questions ratées ou divergentes</h2>
    <div class="filters">
      <select id="lb-filter-task" aria-label="Filtrer par suite"><option value="">Toutes les suites</option>{task_opts}</select>
      <select id="lb-filter-model" aria-label="Filtrer par modèle"><option value="">Tous les modèles</option>{model_opts}</select>
      <input id="lb-filter-query" type="search" placeholder="Rechercher ID, prompt…"/>
      <span class="subtitle" id="lb-diff-count"></span>
    </div>
    {diffs_html}
  </section>
  <footer class="repro">
    <div><strong>Reproductibilité :</strong> {rt_e} · arch={arch_e} · asm={asm_e} · CPU={cpus}</div>
    <div class="mono">Fingerprint SHA-256 : {fp_e}</div>
  </footer>
</div>
<script type="application/json" id="lb-repro-meta">{repro_json}</script>
<script>{INLINE_JS}</script>
</body>
</html>
"#,
        name_e = escape_xml(run_name),
        rid_e = escape_xml(run_id),
        rt_e = escape_xml(runtime_s),
        arch_e = escape_xml(arch_s),
        asm_e = escape_xml(asm_s),
        fp_short = escape_xml(&fp[..fp.len().min(12)]),
        fp_e = escape_xml(fp),
        st_e = escape_xml(run_status),
        m_cnt = models.len(),
        bv = escape_xml(&best_val),
        bn = escape_xml(best_name),
        fv = escape_xml(&fast_val),
        fn_ = escape_xml(fast_name),
        b1 = base_after + 1,
        b2 = base_after + 2,
        b3 = base_after + 3,
        b4 = base_after + 4,
        b5 = base_after + 5,
        b6 = base_after + 6,
    )
}

pub fn write_html_report(
    storage: &BenchmarkStorage,
    run_id: &str,
    out_path: &Path,
) -> Result<(), String> {
    let analytics = storage.build_run_analytics(run_id)?;
    let html = generate_html_report(&analytics);
    if let Some(parent) = out_path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)
                .map_err(|e| format!("Création dossier rapport {}: {e}", parent.display()))?;
        }
    }
    fs::write(out_path, html).map_err(|e| format!("Écriture rapport {}: {e}", out_path.display()))
}

/// Vérifie qu'un rapport HTML est autonome, sans CDN, sans DOM-XSS, et possède des SVG valides sans NaN/Infinity.
pub fn verify_report_html(html: &str) -> Vec<String> {
    let mut issues = Vec::new();
    if !html.trim_start().starts_with("<!DOCTYPE html>") {
        issues.push("DOCTYPE HTML5 manquant".into());
    }
    let low = html.to_ascii_lowercase();
    for needle in [
        "<link ",
        "<img ",
        "<iframe ",
        "@import ",
        "src=\"http://",
        "src=\"https://",
        "href=\"http://",
        "href=\"https://",
    ] {
        if low.contains(needle) {
            issues.push(format!("Référence externe potentielle interdite: {needle}"));
        }
    }
    // Vérifie les blocs <script>.
    let mut pos = 0usize;
    let mut script_idx = 0usize;
    while let Some(rel) = low[pos..].find("<script") {
        let start = pos + rel;
        let Some(gt_rel) = html[start..].find('>') else {
            issues.push("Balise <script> non fermée".into());
            break;
        };
        let open_tag = &low[start..start + gt_rel + 1];
        if open_tag.contains("src=") {
            issues.push("Script externe src= interdit".into());
        }
        let body_start = start + gt_rel + 1;
        let Some(end_rel) = low[body_start..].find("</script>") else {
            issues.push("Balise </script> manquante".into());
            break;
        };
        let body = &html[body_start..body_start + end_rel];
        if script_idx == 0 && open_tag.contains("application/json") {
            if let Err(e) = json::parse_strict(body) {
                issues.push(format!("JSON meta embarqué invalide: {e}"));
            }
        } else {
            for bad in ["innerHTML", "outerHTML", "document.write", "eval("] {
                if body.contains(bad) {
                    issues.push(format!("Primitive DOM-XSS interdite dans JS inline: {bad}"));
                }
            }
        }
        script_idx += 1;
        pos = body_start + end_rel + "</script>".len();
    }
    // Vérifie l'absence de balises non échappées `<script>alert` ou vrais attributs HTML `onerror=`.
    if low.contains("<script>alert(") {
        issues.push("Payload <script>alert( non échappé détecté".into());
    }
    // Scan léger des balises HTML ouvrantes pour détecter des attributs on* réels (hors <script>/<style>).
    let mut tpos = 0usize;
    while let Some(rel) = html[tpos..].find('<') {
        let s = tpos + rel;
        let Some(gt_rel) = html[s..].find('>') else {
            break;
        };
        let tag = &html[s + 1..s + gt_rel];
        let mut next_pos = s + gt_rel + 1;
        if !tag.starts_with('/') && !tag.starts_with('!') {
            let tag_low = tag.to_ascii_lowercase();
            let tag_name = tag_low
                .split_whitespace()
                .next()
                .unwrap_or("")
                .trim_end_matches('/');
            // Tokenise les attributs hors valeurs quotées.
            let mut in_q = false;
            let mut qc = '"';
            let mut word = String::new();
            let mut first = true;
            for ch in tag_low.chars() {
                if in_q {
                    if ch == qc {
                        in_q = false;
                    }
                } else if ch == '"' || ch == '\'' {
                    in_q = true;
                    qc = ch;
                    word.clear();
                } else if ch == '=' {
                    if !first && word.starts_with("on") {
                        issues.push(format!("Attribut événementiel interdit: {word}="));
                    }
                    word.clear();
                } else if ch.is_whitespace() {
                    if !word.is_empty() {
                        first = false;
                    }
                    word.clear();
                } else {
                    word.push(ch);
                }
            }
            if tag_name == "script" {
                if let Some(end_rel) = low[next_pos..].find("</script>") {
                    next_pos += end_rel + "</script>".len();
                } else {
                    break;
                }
            } else if tag_name == "style" {
                if let Some(end_rel) = low[next_pos..].find("</style>") {
                    next_pos += end_rel + "</style>".len();
                } else {
                    break;
                }
            }
        }
        tpos = next_pos;
    }

    // Vérifie les SVG.
    let mut spos = 0usize;
    let mut svg_count = 0usize;
    while let Some(rel) = html[spos..].find("<svg ") {
        let start = spos + rel;
        let Some(end_rel) = html[start..].find("</svg>") else {
            issues.push(format!("SVG #{svg_count} non fermé"));
            break;
        };
        let svg = &html[start..start + end_rel + 6];
        if svg.contains("NaN") || svg.contains("Infinity") {
            issues.push(format!("NaN/Infinity détecté dans SVG #{svg_count}"));
        }
        if !svg.contains("viewBox=") {
            issues.push(format!("viewBox manquant dans SVG #{svg_count}"));
        }
        svg_count += 1;
        spos = start + end_rel + 6;
    }
    if svg_count == 0 {
        issues.push("Aucun graphique SVG trouvé dans le rapport".into());
    }
    for sec in [
        "Frontière de Pareto",
        "Tableau de synthèse",
        "Distributions de latence",
        "Diff côte à côte",
    ] {
        if !html.contains(sec) {
            issues.push(format!("Section obligatoire absente: {sec}"));
        }
    }
    issues
}
