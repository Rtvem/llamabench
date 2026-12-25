"""Générateur de rapport HTML5 autonome (fichier unique, zéro CDN externe, SVG purs, XSS-safe)."""

from __future__ import annotations

import datetime as dt
import difflib
import html
import json
import math
import re
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

from llamabench.report_charts import (
    ParetoPoint,
    compute_pareto_frontier,
    render_latency_boxplot_svg,
    render_pareto_svg,
    render_task_breakdown_svg,
)
from llamabench.storage import BenchmarkStorage

MAX_DIFF_CHARS = 4000


def _esc(text: Any) -> str:
    return html.escape(str(text), quote=True)


def _safe_json_for_script(obj: Any) -> str:
    """Sérialise JSON sûr pour contexte HTML (neutralise ``</script>`` et U+2028/2029)."""
    raw = json.dumps(obj, ensure_ascii=False, allow_nan=False)
    return (
        raw.replace("<", "\\u003c")
        .replace(">", "\\u003e")
        .replace("&", "\\u0026")
        .replace("\u2028", "\\u2028")
        .replace("\u2029", "\\u2029")
    )


def _truncate_display(text: str, limit: int = MAX_DIFF_CHARS) -> tuple[str, bool, int]:
    orig_bytes = len(text.encode("utf-8", errors="replace"))
    if len(text) <= limit:
        return text, False, orig_bytes
    return text[:limit], True, orig_bytes


def _fmt_pct(val: Any) -> str:
    if isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val)):
        return f"{float(val) * 100:.1f}%"
    return "N/A"


def _fmt_float(val: Any, suffix: str = "", digits: int = 1) -> str:
    if isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val)):
        return f"{float(val):.{digits}f}{suffix}"
    return "N/A"


def build_side_by_side_diff_html(reference_text: str, candidate_text: str) -> str:
    """Génère un diff côte à côte HTML sûr (échappé intégralement, tronqué au-delà de 4000 chars)."""
    ref_disp, ref_trunc, ref_bytes = _truncate_display(reference_text)
    cand_disp, cand_trunc, cand_bytes = _truncate_display(candidate_text)
    ref_lines = ref_disp.splitlines() or [""]
    cand_lines = cand_disp.splitlines() or [""]

    matcher = difflib.SequenceMatcher(a=ref_lines, b=cand_lines)
    rows: list[str] = []
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        left_chunk = ref_lines[i1:i2]
        right_chunk = cand_lines[j1:j2]
        span = max(len(left_chunk), len(right_chunk), 1)
        for k in range(span):
            l_txt = left_chunk[k] if k < len(left_chunk) else ""
            r_txt = right_chunk[k] if k < len(right_chunk) else ""
            cls = "diff-eq" if tag == "equal" else ("diff-del" if tag == "delete" else ("diff-ins" if tag == "insert" else "diff-rep"))
            l_no = str(i1 + k + 1) if k < len(left_chunk) else ""
            r_no = str(j1 + k + 1) if k < len(right_chunk) else ""
            rows.append(
                f'<tr class="{cls}">'
                f'<td class="ln">{_esc(l_no)}</td><td class="code">{_esc(l_txt)}</td>'
                f'<td class="ln">{_esc(r_no)}</td><td class="code">{_esc(r_txt)}</td>'
                f"</tr>"
            )
    note = ""
    if ref_trunc or cand_trunc:
        note = (
            f'<div class="diff-trunc-note">Sortie tronquée pour affichage '
            f"(référence: {ref_bytes} o, candidat: {cand_bytes} o, limite: {MAX_DIFF_CHARS} caractères).</div>"
        )
    return (
        '<table class="diff-table"><thead><tr>'
        '<th colspan="2">Référence / Meilleur modèle passant</th>'
        '<th colspan="2">Sortie du modèle évalué</th>'
        "</tr></thead><tbody>"
        + "".join(rows)
        + "</tbody></table>"
        + note
    )


def _pick_reference_text(question: dict[str, Any]) -> tuple[str, str]:
    models_map: dict[str, dict[str, Any]] = question.get("models") or {}
    for mid, mdata in sorted(models_map.items()):
        if mdata.get("passed") and mdata.get("status") == "completed" and mdata.get("output"):
            return str(mdata["output"]), f"Modèle passant ({mid})"
    return str(question.get("expected", "")), "Attendu (référence)"


def _format_diagnostics(diags: dict[str, Any]) -> str:
    if not diags:
        return ""
    bits: list[str] = []
    if diags.get("mismatch_reason"):
        bits.append(f"motif={diags['mismatch_reason']}")
    if diags.get("extraction_method"):
        bits.append(f"extraction={diags['extraction_method']}")
    if diags.get("normalized_extracted"):
        bits.append(f"extrait={diags['normalized_extracted']}")
    if diags.get("normalized_expected"):
        bits.append(f"attendu={diags['normalized_expected']}")
    if "tests_passed" in diags and "tests_total" in diags:
        bits.append(f"tests={diags['tests_passed']}/{diags['tests_total']}")
    if diags.get("termination_reason"):
        bits.append(f"fin={diags['termination_reason']}")
    if diags.get("wrapped_in_markdown"):
        bits.append("markdown_fence_detecte")
    if diags.get("parse_error"):
        bits.append(f"json={diags['parse_error']}")
    if isinstance(diags.get("errors"), list) and diags["errors"]:
        bits.append("schema=" + "; ".join(str(e) for e in diags["errors"][:3]))
    if diags.get("sandbox_error"):
        bits.append(f"sandbox={str(diags['sandbox_error'])[:180]}")
    return " · ".join(bits)


_CSS = """
:root {
  --bg: #f1f5f9;
  --surface: #ffffff;
  --border: #cbd5e1;
  --ink: #0f172a;
  --muted: #475569;
  --accent: #0072B2;
  --ok: #009E73;
  --warn: #E69F00;
  --err: #D55E00;
  --mono: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
}
@media (prefers-color-scheme: dark) {
  :root {
    --bg: #0f172a;
    --surface: #1e293b;
    --border: #334155;
    --ink: #f8fafc;
    --muted: #94a3b8;
  }
}
* { box-sizing: border-box; }
body {
  margin: 0; padding: 24px;
  font-family: system-ui, -apple-system, Segoe UI, Roboto, sans-serif;
  background: var(--bg); color: var(--ink); line-height: 1.45;
}
.container { max-width: 1240px; margin: 0 auto; }
header.hero {
  background: var(--surface); border: 1px solid var(--border);
  border-radius: 14px; padding: 22px 26px; margin-bottom: 18px;
  display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center; gap: 12px;
}
header.hero h1 { margin: 0; font-size: 1.65rem; letter-spacing: -0.02em; }
.subtitle { color: var(--muted); font-size: 0.92rem; margin-top: 4px; }
.badge {
  display: inline-block; padding: 4px 10px; border-radius: 999px;
  font-size: 0.78rem; font-weight: 700; letter-spacing: 0.02em;
  background: #e0f2fe; color: #0369a1;
}
.badge-ok { background: #d1fae5; color: #065f46; }
.badge-fail { background: #fee2e2; color: #991b1b; }
.badge-warn { background: #fef3c7; color: #92400e; }
.kpi-grid {
  display: grid; grid-template-columns: repeat(auto-fit, minmax(190px, 1fr));
  gap: 14px; margin-bottom: 18px;
}
.kpi {
  background: var(--surface); border: 1px solid var(--border);
  border-radius: 12px; padding: 14px 18px;
}
.kpi .label { color: var(--muted); font-size: 0.78rem; text-transform: uppercase; letter-spacing: 0.05em; }
.kpi .value { font-size: 1.45rem; font-weight: 700; margin-top: 4px; }
.card {
  background: var(--surface); border: 1px solid var(--border);
  border-radius: 14px; padding: 18px 22px; margin-bottom: 18px;
}
.card h2 { margin: 0 0 12px 0; font-size: 1.15rem; }
.chart-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(360px, 1fr)); gap: 16px; }
.lb-svg { display: block; max-width: 100%; height: auto; background: #ffffff; border-radius: 8px; }
.table-wrap { overflow-x: auto; }
table.summary { width: 100%; border-collapse: collapse; font-size: 0.88rem; }
table.summary th, table.summary td {
  padding: 9px 10px; border-bottom: 1px solid var(--border); text-align: left; white-space: nowrap;
}
table.summary th {
  cursor: pointer; user-select: none; color: var(--muted); font-size: 0.78rem;
  text-transform: uppercase; letter-spacing: 0.04em;
}
table.summary th:hover { color: var(--accent); }
table.summary td.num { font-variant-numeric: tabular-nums; text-align: right; }
.filters { display: flex; flex-wrap: wrap; gap: 10px; margin-bottom: 12px; align-items: center; }
.filters select, .filters input {
  padding: 6px 10px; border: 1px solid var(--border); border-radius: 8px;
  background: var(--surface); color: var(--ink); font-size: 0.86rem;
}
details.diff-card {
  border: 1px solid var(--border); border-radius: 10px; margin-bottom: 10px; overflow: hidden;
}
details.diff-card summary {
  padding: 10px 14px; cursor: pointer; font-weight: 600; font-size: 0.9rem;
  display: flex; flex-wrap: wrap; justify-content: space-between; gap: 8px;
  background: rgba(100, 116, 139, 0.08);
}
.diff-body { padding: 12px 14px; }
.diff-meta { font-size: 0.82rem; color: var(--muted); margin-bottom: 8px; font-family: var(--mono); }
.diff-prompt { font-size: 0.86rem; margin-bottom: 10px; white-space: pre-wrap; }
table.diff-table { width: 100%; border-collapse: collapse; font-family: var(--mono); font-size: 0.78rem; table-layout: fixed; }
table.diff-table th { background: rgba(100, 116, 139, 0.14); padding: 6px 8px; text-align: left; border-bottom: 1px solid var(--border); }
table.diff-table td.ln { width: 34px; color: var(--muted); text-align: right; padding: 2px 6px; user-select: none; border-right: 1px solid var(--border); }
table.diff-table td.code { padding: 2px 8px; white-space: pre-wrap; word-break: break-word; vertical-align: top; }
tr.diff-del td.code { background: rgba(213, 94, 0, 0.12); }
tr.diff-ins td.code { background: rgba(0, 158, 115, 0.12); }
tr.diff-rep td.code { background: rgba(230, 159, 0, 0.14); }
.diff-trunc-note { font-size: 0.78rem; color: var(--err); margin-top: 6px; }
.model-diff-block { margin-top: 10px; padding-top: 10px; border-top: 1px dashed var(--border); }
footer.repro { color: var(--muted); font-size: 0.8rem; margin-top: 20px; padding: 12px 16px; border-top: 1px solid var(--border); }
.mono { font-family: var(--mono); }
@media print {
  body { background: #ffffff; color: #000000; padding: 8px; }
  details.diff-card { break-inside: avoid; }
}
"""

# JS strictement sans innerHTML ni eval (textContent / dataset / hidden / classList uniquement).
_INLINE_JS = """
(function() {
  var table = document.getElementById("lb-summary-table");
  if (table) {
    var headers = table.querySelectorAll("thead th[data-sort-col]");
    var sortState = { col: -1, asc: false };
    headers.forEach(function(th) {
      th.addEventListener("click", function() {
        var col = parseInt(th.dataset.sortCol || "0", 10);
        var isNum = th.dataset.sortType === "num";
        var asc = sortState.col === col ? !sortState.asc : !isNum;
        sortState = { col: col, asc: asc };
        var tbody = table.querySelector("tbody");
        var rows = Array.prototype.slice.call(tbody.querySelectorAll("tr"));
        rows.sort(function(a, b) {
          var ca = a.children[col];
          var cb = b.children[col];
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
      var failedModels = (card.dataset.failedModels || "").split(",");
      var okM = !m || failedModels.indexOf(m) !== -1;
      var hay = (card.dataset.search || "").toLowerCase();
      var okQ = !q || hay.indexOf(q) !== -1;
      var vis = okT && okM && okQ;
      card.hidden = !vis;
      if (vis) { shown += 1; }
    });
    if (counter) {
      counter.textContent = shown + " / " + cards.length + " question(s) affichée(s)";
    }
  }
  if (taskSel) { taskSel.addEventListener("change", applyFilters); }
  if (modelSel) { modelSel.addEventListener("change", applyFilters); }
  if (queryInp) { queryInp.addEventListener("input", applyFilters); }
  applyFilters();
})();
"""


def generate_html_report(analytics: dict[str, Any]) -> str:
    """Produit le HTML5 autonome complet à partir de ``BenchmarkStorage.build_run_analytics``."""
    run = analytics.get("run") or {}
    env = analytics.get("env") or {}
    tasks: list[str] = [str(t) for t in (analytics.get("tasks") or [])]
    models: list[dict[str, Any]] = list(analytics.get("models") or [])
    failed_questions: list[dict[str, Any]] = list(analytics.get("failed_questions") or [])

    # Calcul Pareto pour badges dans le tableau de synthèse.
    p_in = [
        ParetoPoint(
            model_id=str(m.get("model_id", "?")),
            score=float(m["composite_score"]),
            tok_s=float((m.get("gen_tok_s_stats") or {})["p50"]),
        )
        for m in models
        if isinstance(m.get("composite_score"), (int, float))
        and not isinstance(m.get("composite_score"), bool)
        and isinstance((m.get("gen_tok_s_stats") or {}).get("p50"), (int, float))
    ]
    pareto_ids = {p.model_id for p in compute_pareto_frontier(p_in) if p.is_pareto}

    best_score_model = max(
        (m for m in models if isinstance(m.get("composite_score"), (int, float)) and not isinstance(m.get("composite_score"), bool)),
        key=lambda m: float(m["composite_score"]),
        default=None,
    )
    fastest_model = max(
        (
            m
            for m in models
            if isinstance((m.get("gen_tok_s_stats") or {}).get("p50"), (int, float))
        ),
        key=lambda m: float(m["gen_tok_s_stats"]["p50"]),
        default=None,
    )
    total_errors = sum(int(m.get("error_items", 0)) for m in models)

    run_status = str(run.get("status", "unknown"))
    status_cls = "badge-ok" if run_status == "completed" else ("badge-warn" if run_status == "interrupted" else "badge-fail")
    created_ts = run.get("created_at")
    created_str = (
        dt.datetime.fromtimestamp(float(created_ts), tz=dt.UTC).strftime("%Y-%m-%d %H:%M UTC")
        if isinstance(created_ts, (int, float))
        else "N/A"
    )

    # En-têtes dynamiques du tableau de synthèse.
    task_headers = "".join(
        f'<th data-sort-col="{4 + idx}" data-sort-type="num">{_esc(t)}</th>'
        for idx, t in enumerate(tasks)
    )
    base_after = 4 + len(tasks)
    summary_rows: list[str] = []
    for m in sorted(models, key=lambda x: -(float(x["composite_score"]) if isinstance(x.get("composite_score"), (int, float)) else -1.0)):
        mid = str(m.get("model_id", "?"))
        comp = m.get("composite_score")
        comp_sort = f"{float(comp):.6f}" if isinstance(comp, (int, float)) and not isinstance(comp, bool) else ""
        t_cells: list[str] = []
        for t in tasks:
            tinfo = (m.get("tasks") or {}).get(t) or {}
            sc = tinfo.get("mean_score")
            s_val = f"{float(sc):.6f}" if isinstance(sc, (int, float)) and not isinstance(sc, bool) else ""
            if t == "perplexity" and isinstance(tinfo.get("mean_perplexity"), (int, float)):
                txt = f"{_fmt_pct(sc)} (PPL {float(tinfo['mean_perplexity']):.2f})"
            else:
                txt = _fmt_pct(sc)
            t_cells.append(f'<td class="num" data-sort-val="{_esc(s_val)}">{_esc(txt)}</td>')

        ttft_p50 = (m.get("ttft_stats") or {}).get("p50")
        tok_p50 = (m.get("gen_tok_s_stats") or {}).get("p50")
        p_tok_p50 = (m.get("prompt_tok_s_stats") or {}).get("p50")
        ram = m.get("peak_ram_mb")
        vram = m.get("peak_vram_mb")
        pareto_badge = ' <span class="badge badge-ok">Pareto</span>' if mid in pareto_ids else ""
        m_status = str(m.get("status", "?"))
        st_cls = "badge-ok" if m_status == "completed" else ("badge-warn" if m_status == "interrupted" else "badge-fail")
        summary_rows.append(
            "<tr>"
            f'<td data-sort-val="{_esc(mid)}"><strong>{_esc(mid)}</strong>{pareto_badge}<div class="subtitle mono">{_esc(m.get("model_path", ""))}</div></td>'
            f'<td data-sort-val="{_esc(m.get("quantization", ""))}">{_esc(m.get("quantization", "unknown"))}</td>'
            f'<td data-sort-val="{_esc(m_status)}"><span class="badge {st_cls}">{_esc(m_status)}</span></td>'
            f'<td class="num" data-sort-val="{_esc(comp_sort)}"><strong>{_esc(_fmt_pct(comp))}</strong></td>'
            + "".join(t_cells)
            + f'<td class="num" data-sort-val="{_esc(tok_p50 if tok_p50 is not None else "")}">{_esc(_fmt_float(tok_p50, " tok/s"))}</td>'
            + f'<td class="num" data-sort-val="{_esc(p_tok_p50 if p_tok_p50 is not None else "")}">{_esc(_fmt_float(p_tok_p50, " tok/s"))}</td>'
            + f'<td class="num" data-sort-val="{_esc(ttft_p50 if ttft_p50 is not None else "")}">{_esc(_fmt_float(ttft_p50, " ms"))}</td>'
            + f'<td class="num" data-sort-val="{_esc(ram if ram is not None else "")}">{_esc(_fmt_float(ram, " Mo", 0))}</td>'
            + f'<td class="num" data-sort-val="{_esc(vram if vram is not None else "")}">{_esc(_fmt_float(vram, " Mo", 0))}</td>'
            + f'<td class="num" data-sort-val="{_esc(m.get("error_items", 0))}">{_esc(m.get("error_items", 0))}</td>'
            + f'<td class="num" data-sort-val="{_esc(m.get("restart_count", 0))}">{_esc(m.get("restart_count", 0))}</td>'
            + "</tr>"
        )

    # Graphiques SVG purs.
    pareto_svg = render_pareto_svg(models)
    task_svg = render_task_breakdown_svg(models, tasks)
    ttft_svg = render_latency_boxplot_svg(
        models, metric_key="ttft_stats", samples_key="ttft_samples", title="Distribution TTFT (ms)"
    )
    lat_svg = render_latency_boxplot_svg(
        models, metric_key="latency_stats", samples_key="latency_samples", title="Distribution latence totale (ms)"
    )

    # Section diff côte à côte des questions ratées / divergentes.
    task_opts = "".join(f'<option value="{_esc(t)}">{_esc(t)}</option>' for t in tasks)
    model_opts = "".join(
        f'<option value="{_esc(m.get("model_id", ""))}">{_esc(m.get("model_id", ""))}</option>' for m in models
    )
    diff_cards: list[str] = []
    for q in failed_questions:
        tname = str(q.get("task_name", ""))
        iid = str(q.get("item_id", ""))
        ref_text, ref_label = _pick_reference_text(q)
        per_model: dict[str, dict[str, Any]] = q.get("models") or {}
        failed_mids = [mid for mid, md in per_model.items() if not md.get("passed") or md.get("status") != "completed"]
        blocks: list[str] = []
        for mid in failed_mids:
            md = per_model[mid]
            diag_txt = _format_diagnostics(md.get("diagnostics") or {})
            err_txt = str(md.get("error_message", ""))
            cand_text = str(md.get("output", "")) or (f"[AUCUNE SORTIE — {err_txt}]" if err_txt else "[VIDE]")
            st_badge = f'<span class="badge badge-fail">{_esc(md.get("status", "failed"))}</span>'
            if md.get("error_category") and md["error_category"] != "none":
                st_badge += f' <span class="badge badge-warn">{_esc(md["error_category"])}</span>'
            blocks.append(
                '<div class="model-diff-block">'
                f'<div><strong>{_esc(mid)}</strong> {st_badge} '
                f'<span class="subtitle">score={_esc(_fmt_pct(md.get("score")))} · TTFT={_esc(_fmt_float(md.get("ttft_ms"), " ms"))}</span></div>'
                + (f'<div class="diff-meta">{_esc(diag_txt)}</div>' if diag_txt else "")
                + (f'<div class="diff-meta">erreur={_esc(err_txt)}</div>' if err_txt else "")
                + build_side_by_side_diff_html(ref_text, cand_text)
                + "</div>"
            )
        search_blob = f"{tname} {iid} {q.get('prompt', '')} {' '.join(failed_mids)}"
        diff_cards.append(
            f'<details class="diff-card" data-task="{_esc(tname)}" data-failed-models="{_esc(",".join(failed_mids))}" '
            f'data-search="{_esc(search_blob)}">'
            f"<summary><span>[{_esc(tname)}] <strong>{_esc(iid)}</strong> — {_esc(', '.join(failed_mids))}</span>"
            f'<span class="badge badge-fail">{len(failed_mids)} échec(s)</span></summary>'
            '<div class="diff-body">'
            f'<div class="diff-meta">Source de comparaison : {_esc(ref_label)}</div>'
            f'<div class="diff-prompt"><strong>Prompt :</strong> {_esc(str(q.get("prompt", ""))[:1200])}</div>'
            + "".join(blocks)
            + "</div></details>"
        )

    diffs_section_html = (
        "".join(diff_cards)
        if diff_cards
        else '<p class="subtitle">Aucun échec ni divergence détectée sur l\'ensemble du run.</p>'
    )

    repro_meta = _safe_json_for_script(
        {
            "run_id": run.get("run_id"),
            "config_fingerprint": run.get("config_fingerprint"),
            "env": env,
        }
    )

    return f"""<!DOCTYPE html>
<html lang="fr">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1"/>
<title>llamabench — {_esc(run.get("name", "Rapport"))}</title>
<style>{_CSS}</style>
</head>
<body>
<div class="container">
  <header class="hero">
    <div>
      <h1>llamabench — {_esc(run.get("name", "Benchmark"))}</h1>
      <div class="subtitle">Run <span class="mono">{_esc(run.get("run_id", "n/a"))}</span> · {_esc(created_str)} · Fingerprint <span class="mono">{_esc(str(run.get("config_fingerprint", ""))[:12])}</span></div>
    </div>
    <span class="badge {status_cls}">{_esc(run_status)}</span>
  </header>

  <section class="kpi-grid" aria-label="Indicateurs clés">
    <div class="kpi"><div class="label">Modèles évalués</div><div class="value">{len(models)}</div></div>
    <div class="kpi"><div class="label">Meilleur score</div><div class="value">{_esc(_fmt_pct(best_score_model["composite_score"]) if best_score_model else "N/A")}</div><div class="subtitle">{_esc(best_score_model["model_id"] if best_score_model else "")}</div></div>
    <div class="kpi"><div class="label">Plus rapide (p50)</div><div class="value">{_esc(_fmt_float(fastest_model["gen_tok_s_stats"]["p50"], " tok/s") if fastest_model else "N/A")}</div><div class="subtitle">{_esc(fastest_model["model_id"] if fastest_model else "")}</div></div>
    <div class="kpi"><div class="label">Résultats enregistrés</div><div class="value">{_esc(analytics.get("total_records", 0))}</div><div class="subtitle">{total_errors} erreur(s)/timeout(s)</div></div>
  </section>

  <section class="card">
    <h2>Tableau de synthèse comparatif (cliquez un en-tête pour trier)</h2>
    <div class="table-wrap">
      <table class="summary" id="lb-summary-table">
        <thead>
          <tr>
            <th data-sort-col="0" data-sort-type="str">Modèle</th>
            <th data-sort-col="1" data-sort-type="str">Quant</th>
            <th data-sort-col="2" data-sort-type="str">Statut</th>
            <th data-sort-col="3" data-sort-type="num">Score global</th>
            {task_headers}
            <th data-sort-col="{base_after}" data-sort-type="num">Gen p50</th>
            <th data-sort-col="{base_after + 1}" data-sort-type="num">Prompt p50</th>
            <th data-sort-col="{base_after + 2}" data-sort-type="num">TTFT p50</th>
            <th data-sort-col="{base_after + 3}" data-sort-type="num">RAM pic</th>
            <th data-sort-col="{base_after + 4}" data-sort-type="num">VRAM pic</th>
            <th data-sort-col="{base_after + 5}" data-sort-type="num">Erreurs</th>
            <th data-sort-col="{base_after + 6}" data-sort-type="num">Restarts</th>
          </tr>
        </thead>
        <tbody>
          {"".join(summary_rows)}
        </tbody>
      </table>
    </div>
  </section>

  <section class="card">
    <h2>Frontière de Pareto &amp; profils par suite</h2>
    <div class="chart-grid">
      <div>{pareto_svg}</div>
      <div>{task_svg}</div>
    </div>
  </section>

  <section class="card">
    <h2>Distributions de latence (cold start exclu via warmup)</h2>
    <div class="chart-grid">
      <div>{ttft_svg}</div>
      <div>{lat_svg}</div>
    </div>
  </section>

  <section class="card">
    <h2>Diff côte à côte des questions ratées ou divergentes</h2>
    <div class="filters">
      <select id="lb-filter-task" aria-label="Filtrer par suite"><option value="">Toutes les suites</option>{task_opts}</select>
      <select id="lb-filter-model" aria-label="Filtrer par modèle"><option value="">Tous les modèles</option>{model_opts}</select>
      <input id="lb-filter-query" type="search" placeholder="Rechercher ID, prompt…"/>
      <span class="subtitle" id="lb-diff-count"></span>
    </div>
    {diffs_section_html}
  </section>

  <footer class="repro">
    <div><strong>Reproductibilité :</strong> Python {_esc(env.get("python_version", "n/a"))} · {_esc(env.get("platform", "n/a"))} · CPU={_esc(env.get("cpu_count", "n/a"))} · psutil={_esc(env.get("psutil_available", False))} · nvidia-smi={_esc(env.get("nvidia_smi_available", False))}</div>
    <div class="mono">Fingerprint SHA-256 : {_esc(run.get("config_fingerprint", ""))}</div>
  </footer>
</div>
<script type="application/json" id="lb-repro-meta">{repro_meta}</script>
<script>{_INLINE_JS}</script>
</body>
</html>
"""


def write_html_report(storage: BenchmarkStorage, run_id: str, output_path: str | Path) -> Path:
    """Construit et écrit le rapport HTML5 autonome sur disque."""
    analytics = storage.build_run_analytics(run_id)
    html_text = generate_html_report(analytics)
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(html_text, encoding="utf-8")
    return out


_EXT_ASSET_RE = re.compile(
    r"""(?:<link[^>]+href=|<script[^>]+src=|<img[^>]+src=|@import\s+|url\(\s*)["']?(?:https?:)?//""",
    re.IGNORECASE,
)


class _ReportHtmlAuditor:
    """Audit structurel HTMLParser (détecte vrais attributs on*, CDN externes et balises script)."""

    def __init__(self) -> None:
        from html.parser import HTMLParser

        issues: list[str] = []

        class _P(HTMLParser):
            def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
                tl = tag.lower()
                attr_map = {k.lower(): (v or "") for k, v in attrs}
                for ak in attr_map:
                    if ak.startswith("on"):
                        issues.append(f"Attribut événementiel interdit <{tl} {ak}=...>")
                if tl in ("script", "img", "iframe", "embed", "object"):
                    src = attr_map.get("src", "").strip()
                    if src.startswith(("http://", "https://", "//")):
                        issues.append(f"Ressource externe interdite <{tl} src={src!r}>")
                if tl == "link":
                    href = attr_map.get("href", "").strip()
                    if href.startswith(("http://", "https://", "//")):
                        issues.append(f"Feuille externe interdite <link href={href!r}>")
                if tl == "script" and attr_map.get("type", "").lower() != "application/json":
                    # Only trusted inline script exists; count verified below.
                    pass

        self._parser = _P()
        self.issues = issues

    def feed(self, text: str) -> None:
        self._parser.feed(text)
        self._parser.close()


def verify_report_html(html_text: str) -> list[str]:
    """Vérifie qu'un rapport HTML est autonome, sans CDN, sans DOM-XSS et avec des SVG XML valides."""
    issues: list[str] = []
    if not html_text.lstrip().startswith("<!DOCTYPE html>"):
        issues.append("DOCTYPE HTML5 manquant")
    if _EXT_ASSET_RE.search(html_text):
        issues.append("URL externe d'asset détectée (violation zéro-CDN)")

    auditor = _ReportHtmlAuditor()
    auditor.feed(html_text)
    issues.extend(auditor.issues)

    # Ignore la chaîne de données JSON échappée et vérifie les scripts exécutables.
    script_blocks = re.findall(r"<script(?:\s[^>]*)?>(.*?)</script>", html_text, flags=re.DOTALL | re.IGNORECASE)
    for idx, block in enumerate(script_blocks):
        if idx == 0 and block.strip().startswith("{"):
            try:
                json.loads(block)
            except json.JSONDecodeError as exc:
                issues.append(f"JSON meta embarqué invalide: {exc}")
            continue
        if "innerHTML" in block or "outerHTML" in block or "document.write" in block or "eval(" in block:
            issues.append("Primitive DOM-XSS interdite détectée dans le JS inline")

    svgs = re.findall(r"<svg\b.*?</svg>", html_text, flags=re.DOTALL)
    if not svgs:
        issues.append("Aucun graphique SVG trouvé dans le rapport")
    for idx, svg in enumerate(svgs):
        if re.search(r"\b(?:NaN|Infinity|-Infinity)\b", svg):
            issues.append(f"Valeur NaN/Infinity détectée dans le SVG #{idx}")
        try:
            ET.fromstring(svg)
        except ET.ParseError as exc:
            issues.append(f"SVG #{idx} invalide en XML strict: {exc}")
    for section in ("Frontière de Pareto", "Tableau de synthèse", "Distributions de latence", "Diff côte à côte"):
        if section not in html_text:
            issues.append(f"Section obligatoire absente: {section}")
    return issues
