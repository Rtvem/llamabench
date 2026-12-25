//! Agrégation cohérente des scores par suite et perplexité corpus pondérée par tokens.

use crate::json::JsonValue;
use crate::types::json_opt_f64;
use std::collections::BTreeMap;

#[derive(Debug, Clone)]
pub struct TaskSummary {
    pub task_name: String,
    pub total_items: usize,
    pub completed_items: usize,
    pub passed_items: usize,
    pub error_items: usize,
    pub timeout_items: usize,
    pub truncated_items: usize,
    pub mean_score: Option<f64>,
    pub pass_rate: Option<f64>,
    pub mean_perplexity: Option<f64>,
}

impl TaskSummary {
    pub fn to_json(&self) -> JsonValue {
        let mut m = BTreeMap::new();
        m.insert(
            "total_items".into(),
            JsonValue::Int(self.total_items as i64),
        );
        m.insert(
            "completed_items".into(),
            JsonValue::Int(self.completed_items as i64),
        );
        m.insert(
            "passed_items".into(),
            JsonValue::Int(self.passed_items as i64),
        );
        m.insert(
            "error_items".into(),
            JsonValue::Int(self.error_items as i64),
        );
        m.insert(
            "timeout_items".into(),
            JsonValue::Int(self.timeout_items as i64),
        );
        m.insert(
            "truncated_items".into(),
            JsonValue::Int(self.truncated_items as i64),
        );
        m.insert("mean_score".into(), json_opt_f64(self.mean_score));
        m.insert("pass_rate".into(), json_opt_f64(self.pass_rate));
        m.insert("mean_perplexity".into(), json_opt_f64(self.mean_perplexity));
        JsonValue::Object(m)
    }
}

/// Agrège des lignes empruntées `&JsonValue` (zéro clone).
pub fn summarize_task_row_refs(task_name: &str, rows: &[&JsonValue]) -> TaskSummary {
    if rows.is_empty() {
        return TaskSummary {
            task_name: task_name.to_string(),
            total_items: 0,
            completed_items: 0,
            passed_items: 0,
            error_items: 0,
            timeout_items: 0,
            truncated_items: 0,
            mean_score: None,
            pass_rate: None,
            mean_perplexity: None,
        };
    }
    let total = rows.len();
    let mut completed = 0usize;
    let mut passed = 0usize;
    let mut errors = 0usize;
    let mut timeouts = 0usize;
    let mut truncated = 0usize;
    let mut score_sum = 0.0f64;
    let mut score_cnt = 0usize;
    let mut nll_sum = 0.0f64;
    let mut tok_sum = 0u64;
    let mut ppl_sum = 0.0f64;
    let mut ppl_cnt = 0usize;

    let is_ppl = task_name == "perplexity";
    for &r in rows {
        match r.get("status").and_then(JsonValue::as_str).unwrap_or("") {
            "completed" => completed += 1,
            "error" => errors += 1,
            "timeout" => timeouts += 1,
            "truncated" => truncated += 1,
            _ => {}
        }
        if r.get("passed").and_then(JsonValue::as_bool) == Some(true) {
            passed += 1;
        }
        if let Some(sc) = r.get("score").and_then(JsonValue::as_f64) {
            if sc.is_finite() {
                score_sum += sc;
                score_cnt += 1;
            }
        }
        if is_ppl {
            if let Some(diags) = r.get("diagnostics") {
                if let (Some(nll), Some(tok)) = (
                    diags.get("nll_sum").and_then(JsonValue::as_f64),
                    diags.get("scored_tokens").and_then(JsonValue::as_i64),
                ) {
                    if nll.is_finite() && nll >= 0.0 && tok > 0 {
                        nll_sum += nll;
                        tok_sum += tok as u64;
                    }
                }
                if let Some(pv) = diags.get("perplexity").and_then(JsonValue::as_f64) {
                    if pv.is_finite() {
                        ppl_sum += pv;
                        ppl_cnt += 1;
                    }
                }
            }
        }
    }

    let mean_score = if score_cnt > 0 {
        Some(score_sum / score_cnt as f64)
    } else {
        None
    };
    let mean_perplexity = if is_ppl {
        if tok_sum > 0 {
            Some((nll_sum / tok_sum as f64).min(700.0).exp())
        } else if ppl_cnt > 0 {
            Some(ppl_sum / ppl_cnt as f64)
        } else {
            None
        }
    } else {
        None
    };

    TaskSummary {
        task_name: task_name.to_string(),
        total_items: total,
        completed_items: completed,
        passed_items: passed,
        error_items: errors,
        timeout_items: timeouts,
        truncated_items: truncated,
        mean_score,
        pass_rate: Some(passed as f64 / total as f64),
        mean_perplexity,
    }
}

pub fn summarize_task_rows(task_name: &str, rows: &[JsonValue]) -> TaskSummary {
    let refs: Vec<&JsonValue> = rows.iter().collect();
    summarize_task_row_refs(task_name, &refs)
}

pub fn compute_composite_score(summaries: &BTreeMap<String, TaskSummary>) -> Option<f64> {
    let vals: Vec<f64> = summaries
        .values()
        .filter(|ts| ts.total_items > 0)
        .filter_map(|ts| ts.mean_score)
        .filter(|v| v.is_finite())
        .collect();
    if vals.is_empty() {
        None
    } else {
        Some(vals.iter().sum::<f64>() / vals.len() as f64)
    }
}
