//! Suite C : perplexité / logprobs exacte pondérée par tokens, accélérée par kernel SSE2 ASM `lb_simd_sum_neg_logprobs`.

use crate::json::JsonValue;
use crate::sys_asm::simd_sum_neg_logprobs;
use crate::types::{
    ErrorCategory, EvaluationResult, InferenceRunner, ItemStatus, TaskItem, TimingMetrics,
};
use std::collections::BTreeMap;

pub const MAX_NLL_EXP: f64 = 700.0;

#[derive(Debug, Clone, PartialEq)]
pub struct PerplexityStats {
    pub nll_sum: f64,
    pub token_count: usize,
    pub mean_nll: f64,
    pub perplexity: f64,
    pub normalized_score: f64,
}

/// Valide les logprobs puis somme `-min(0.0, lp)` via le kernel SSE2 ASM x86_64.
pub fn validate_and_sum_logprobs(
    logprobs: &[Option<f64>],
    skip_first: usize,
) -> Result<(f64, usize), String> {
    if logprobs.is_empty() {
        return Err("Liste token_logprobs vide".into());
    }
    let mut valid_lps: Vec<f64> = Vec::with_capacity(logprobs.len());
    for (idx, val) in logprobs.iter().enumerate() {
        if idx < skip_first {
            continue;
        }
        match val {
            None => {
                if idx == 0 {
                    continue;
                }
                return Err(format!("logprob manquant (None) à l'index {idx}"));
            }
            Some(fval) => {
                if !fval.is_finite() {
                    return Err(format!("logprob non fini ({fval:?}) à l'index {idx}"));
                }
                if *fval > 1e-6 {
                    return Err(format!(
                        "logprob positif impossible ({fval}) à l'index {idx}"
                    ));
                }
                valid_lps.push(*fval);
            }
        }
    }
    if valid_lps.is_empty() {
        return Err("Aucun token évaluable (0 logprob valide)".into());
    }
    let nll_sum = simd_sum_neg_logprobs(&valid_lps);
    Ok((nll_sum, valid_lps.len()))
}

pub fn compute_weighted_perplexity(pairs: &[(f64, usize)]) -> Result<PerplexityStats, String> {
    let mut total_nll = 0.0f64;
    let mut total_tokens = 0usize;
    for &(nll_sum, count) in pairs {
        if !nll_sum.is_finite() || nll_sum < 0.0 {
            return Err(format!("NLL invalide: {nll_sum}"));
        }
        total_nll += nll_sum;
        total_tokens += count;
    }
    if total_tokens == 0 {
        return Err("Total de tokens nul pour calcul de perplexité".into());
    }
    let mean_nll = total_nll / total_tokens as f64;
    let ppl = mean_nll.min(MAX_NLL_EXP).exp();
    let norm_score = (1.0 / (1.0 + ppl.max(1.0).ln())).clamp(0.0, 1.0);
    Ok(PerplexityStats {
        nll_sum: total_nll,
        token_count: total_tokens,
        mean_nll,
        perplexity: ppl,
        normalized_score: norm_score,
    })
}

pub fn plan_sliding_windows(
    text: &str,
    window_chars: usize,
    stride_chars: usize,
) -> Result<Vec<(String, usize)>, String> {
    if stride_chars == 0 || window_chars == 0 || stride_chars > window_chars {
        return Err("window_chars doit être >= stride_chars > 0".into());
    }
    let chars: Vec<char> = text.chars().collect();
    if chars.len() <= window_chars {
        return Ok(vec![(text.to_string(), 0)]);
    }
    let mut out = Vec::new();
    let mut start = 0usize;
    let mut prev_end = 0usize;
    while start < chars.len() {
        let end = (start + window_chars).min(chars.len());
        let chunk: String = chars[start..end].iter().collect();
        let overlap = if out.is_empty() {
            0
        } else {
            prev_end.saturating_sub(start)
        };
        out.push((chunk, overlap));
        if end >= chars.len() {
            break;
        }
        prev_end = end;
        start += stride_chars;
    }
    Ok(out)
}

fn tokens_covering_overlap(tokens: &[String], overlap_chars: usize) -> usize {
    if overlap_chars == 0 {
        return 0;
    }
    let mut seen = 0usize;
    for (idx, tok) in tokens.iter().enumerate() {
        seen += tok.chars().count();
        if seen >= overlap_chars {
            return idx + 1;
        }
    }
    tokens.len()
}

pub fn evaluate_item(
    runner: &mut dyn InferenceRunner,
    item: &TaskItem,
    window_chars: usize,
    stride_chars: usize,
    use_native_endpoint: bool,
) -> EvaluationResult {
    let windows = match plan_sliding_windows(&item.prompt, window_chars, stride_chars) {
        Ok(w) => w,
        Err(e) => {
            return EvaluationResult {
                item_id: item.item_id.clone(),
                task_name: "perplexity".into(),
                prompt: item.prompt.clone(),
                expected: "valid_window".into(),
                output: String::new(),
                passed: false,
                score: 0.0,
                status: ItemStatus::Error,
                error_category: ErrorCategory::Internal,
                error_message: e,
                timings: TimingMetrics::default(),
                diagnostics: BTreeMap::new(),
            };
        }
    };

    let mut pairs = Vec::with_capacity(windows.len());
    let mut total_ms = 0.0f64;
    let mut total_prompt_tok = 0u64;
    let mut last_src = "client_monotonic_asm".to_string();
    let mut last_p_tps: Option<f64> = None;

    for (w_idx, (chunk, overlap)) in windows.iter().enumerate() {
        let resp = runner.completion_logprobs(chunk, Some(&item.item_id), use_native_endpoint);
        if let Some(ms) = resp.timings.total_ms {
            total_ms += ms;
        }
        total_prompt_tok += resp.timings.prompt_tokens;
        last_src = resp.timings.timing_source.clone();
        if resp.timings.prompt_tok_s.is_some() {
            last_p_tps = resp.timings.prompt_tok_s;
        }

        if resp.status != ItemStatus::Completed {
            let mut d = BTreeMap::new();
            d.insert("window_index".into(), JsonValue::Int(w_idx as i64));
            d.insert(
                "mismatch_reason".into(),
                JsonValue::Str(format!("runner_{}", resp.error_category.as_str())),
            );
            return EvaluationResult {
                item_id: item.item_id.clone(),
                task_name: "perplexity".into(),
                prompt: item.prompt.clone(),
                expected: "finite_logprobs".into(),
                output: String::new(),
                passed: false,
                score: 0.0,
                status: resp.status,
                error_category: resp.error_category,
                error_message: resp.error_message,
                timings: resp.timings,
                diagnostics: d,
            };
        }
        if !resp.tokens.is_empty() && resp.tokens.len() != resp.token_logprobs.len() {
            let mut d = BTreeMap::new();
            d.insert(
                "mismatch_reason".into(),
                JsonValue::Str("truncated_logprobs".into()),
            );
            return EvaluationResult {
                item_id: item.item_id.clone(),
                task_name: "perplexity".into(),
                prompt: item.prompt.clone(),
                expected: "matching_tokens_logprobs".into(),
                output: String::new(),
                passed: false,
                score: 0.0,
                status: ItemStatus::Error,
                error_category: ErrorCategory::BadLogprobs,
                error_message: format!(
                    "Longueur incohérente tokens ({}) vs logprobs ({})",
                    resp.tokens.len(),
                    resp.token_logprobs.len()
                ),
                timings: resp.timings,
                diagnostics: d,
            };
        }
        let skip_n = if w_idx > 0 {
            tokens_covering_overlap(&resp.tokens, *overlap)
        } else {
            0
        };
        match validate_and_sum_logprobs(&resp.token_logprobs, skip_n) {
            Ok(pair) => pairs.push(pair),
            Err(e) => {
                let mut d = BTreeMap::new();
                d.insert(
                    "mismatch_reason".into(),
                    JsonValue::Str("invalid_logprobs".into()),
                );
                return EvaluationResult {
                    item_id: item.item_id.clone(),
                    task_name: "perplexity".into(),
                    prompt: item.prompt.clone(),
                    expected: "valid_logprobs".into(),
                    output: String::new(),
                    passed: false,
                    score: 0.0,
                    status: ItemStatus::Error,
                    error_category: ErrorCategory::BadLogprobs,
                    error_message: e,
                    timings: resp.timings,
                    diagnostics: d,
                };
            }
        }
    }

    let stats = match compute_weighted_perplexity(&pairs) {
        Ok(s) => s,
        Err(e) => {
            return EvaluationResult {
                item_id: item.item_id.clone(),
                task_name: "perplexity".into(),
                prompt: item.prompt.clone(),
                expected: "valid_perplexity".into(),
                output: String::new(),
                passed: false,
                score: 0.0,
                status: ItemStatus::Error,
                error_category: ErrorCategory::BadLogprobs,
                error_message: e,
                timings: TimingMetrics::default(),
                diagnostics: BTreeMap::new(),
            };
        }
    };

    let mut diags = BTreeMap::new();
    diags.insert(
        "perplexity".into(),
        JsonValue::Float((stats.perplexity * 1e6).round() / 1e6),
    );
    diags.insert(
        "mean_nll".into(),
        JsonValue::Float((stats.mean_nll * 1e6).round() / 1e6),
    );
    diags.insert(
        "nll_sum".into(),
        JsonValue::Float((stats.nll_sum * 1e6).round() / 1e6),
    );
    diags.insert(
        "scored_tokens".into(),
        JsonValue::Int(stats.token_count as i64),
    );
    diags.insert("windows".into(), JsonValue::Int(windows.len() as i64));
    if let Some(dom) = item.metadata.get("domain") {
        diags.insert("domain".into(), dom.clone());
    }

    EvaluationResult {
        item_id: item.item_id.clone(),
        task_name: "perplexity".into(),
        prompt: item.prompt.clone(),
        expected: "low_perplexity".into(),
        output: format!(
            "PPL={:.4} (NLL={:.4}, tokens={})",
            stats.perplexity, stats.mean_nll, stats.token_count
        ),
        passed: true,
        score: stats.normalized_score,
        status: ItemStatus::Completed,
        error_category: ErrorCategory::None,
        error_message: String::new(),
        timings: TimingMetrics {
            ttft_ms: Some(total_ms),
            total_ms: Some(total_ms),
            prompt_eval_ms: Some(total_ms),
            prompt_tokens: total_prompt_tok,
            prompt_tok_s: last_p_tps,
            timing_source: last_src,
            ..TimingMetrics::default()
        },
        diagnostics: diags,
    }
}
