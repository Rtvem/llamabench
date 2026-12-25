//! Registre des 4 suites d'évaluation intégrées et chargeur JSONL strict (détection NUL SSE2 + SHA-256).

pub mod code_gen;
pub mod format_compliance;
pub mod math_reasoning;
pub mod perplexity;
pub mod scoring;

use crate::json::{self, JsonValue};
use crate::sha256::sha256_hex;
use crate::sys_asm::simd_has_nul;
use crate::types::{
    EvaluationResult, InferenceRunner, RuntimeConfig, SamplingParams, TaskItem, TaskSelection,
};
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::Path;

pub const BUILTIN_MATH_JSONL: &str = include_str!("../../data/math_reasoning.jsonl");
pub const BUILTIN_CODE_JSONL: &str = include_str!("../../data/code_gen.jsonl");
pub const BUILTIN_PERPLEXITY_JSONL: &str = include_str!("../../data/perplexity_corpus.jsonl");
pub const BUILTIN_FORMAT_JSONL: &str = include_str!("../../data/format_compliance.jsonl");

pub const BUILTIN_TASKS: &[&str] = &[
    "math_reasoning",
    "code_gen",
    "perplexity",
    "format_compliance",
];

pub fn parse_jsonl_str(
    content: &str,
    source_label: &str,
    task_name: &str,
    max_items: Option<usize>,
) -> Result<(Vec<TaskItem>, String), String> {
    let raw_bytes = content.as_bytes();
    if simd_has_nul(raw_bytes) {
        return Err(format!("Octet NUL détecté dans {source_label}"));
    }
    let hash = sha256_hex(raw_bytes);
    let text = content.strip_prefix('\u{feff}').unwrap_or(content);
    let mut items = Vec::new();
    let mut seen_ids = BTreeSet::new();

    for (idx, raw_line) in text.lines().enumerate() {
        let line_no = idx + 1;
        let line = raw_line.trim();
        if line.is_empty() {
            continue;
        }
        let val = json::parse_strict(line)
            .map_err(|e| format!("JSON invalide dans {source_label} ligne {line_no}: {e}"))?;
        let obj = val
            .as_object()
            .ok_or_else(|| format!("Objet JSON attendu dans {source_label} ligne {line_no}"))?;
        let item_id = obj
            .get("id")
            .and_then(JsonValue::as_str)
            .filter(|s| !s.trim().is_empty())
            .ok_or_else(|| format!("Champ 'id' invalide dans {source_label} ligne {line_no}"))?
            .to_string();
        if !seen_ids.insert(item_id.clone()) {
            return Err(format!(
                "ID dupliqué {item_id:?} dans {source_label} ligne {line_no}"
            ));
        }
        let prompt = obj
            .get("prompt")
            .and_then(JsonValue::as_str)
            .filter(|s| !s.is_empty())
            .ok_or_else(|| {
                format!("Champ 'prompt' manquant/invalide dans {source_label} ligne {line_no}")
            })?
            .to_string();
        let expected = obj.get("expected").cloned().unwrap_or(JsonValue::Null);
        let metadata = match obj.get("metadata") {
            Some(JsonValue::Object(m)) => m.clone(),
            Some(_) => {
                return Err(format!(
                    "Champ 'metadata' doit être un objet dans {source_label} ligne {line_no}"
                ));
            }
            None => BTreeMap::new(),
        };
        items.push(TaskItem {
            item_id,
            task_name: task_name.to_string(),
            prompt,
            expected,
            metadata,
        });
    }
    if items.is_empty() {
        return Err(format!("Jeu de données vide: {source_label}"));
    }
    if let Some(lim) = max_items {
        items.truncate(lim);
    }
    Ok((items, hash))
}

pub fn load_jsonl_dataset(
    path: &Path,
    task_name: &str,
    max_items: Option<usize>,
) -> Result<(Vec<TaskItem>, String), String> {
    if !path.is_file() {
        return Err(format!(
            "Jeu de données introuvable pour {task_name}: {}",
            path.display()
        ));
    }
    let bytes = fs::read(path).map_err(|e| format!("Lecture {}: {e}", path.display()))?;
    if simd_has_nul(&bytes) {
        return Err(format!("Octet NUL détecté dans {}", path.display()));
    }
    let text = String::from_utf8(bytes)
        .map_err(|e| format!("Encodage UTF-8 invalide dans {}: {e}", path.display()))?;
    parse_jsonl_str(&text, &path.display().to_string(), task_name, max_items)
}

pub fn load_task_items(selection: &TaskSelection) -> Result<(Vec<TaskItem>, String), String> {
    if let Some(ref dp) = selection.dataset_path {
        return load_jsonl_dataset(Path::new(dp), &selection.name, selection.max_items);
    }
    let (builtin, label) = match selection.name.as_str() {
        "math_reasoning" => (BUILTIN_MATH_JSONL, "data/math_reasoning.jsonl"),
        "code_gen" => (BUILTIN_CODE_JSONL, "data/code_gen.jsonl"),
        "perplexity" => (BUILTIN_PERPLEXITY_JSONL, "data/perplexity_corpus.jsonl"),
        "format_compliance" => (BUILTIN_FORMAT_JSONL, "data/format_compliance.jsonl"),
        other => return Err(format!("Tâche inconnue: {other:?}")),
    };
    parse_jsonl_str(builtin, label, &selection.name, selection.max_items)
}

pub fn evaluate_task_item(
    task_name: &str,
    runner: &mut dyn InferenceRunner,
    item: &TaskItem,
    sampling: &SamplingParams,
    selection: &TaskSelection,
    runtime: &RuntimeConfig,
    use_native_logprobs: bool,
) -> EvaluationResult {
    match task_name {
        "math_reasoning" => math_reasoning::evaluate_item(runner, item, sampling),
        "code_gen" => code_gen::evaluate_item(
            runner,
            item,
            sampling,
            runtime.code_timeout_s,
            runtime.code_memory_limit_mb,
        ),
        "perplexity" => perplexity::evaluate_item(
            runner,
            item,
            runtime.perplexity_window,
            runtime.perplexity_stride,
            use_native_logprobs,
        ),
        "format_compliance" => {
            format_compliance::evaluate_item(runner, item, sampling, selection.strict_format)
        }
        other => EvaluationResult {
            item_id: item.item_id.clone(),
            task_name: other.to_string(),
            prompt: item.prompt.clone(),
            expected: String::new(),
            output: String::new(),
            passed: false,
            score: 0.0,
            status: crate::types::ItemStatus::Error,
            error_category: crate::types::ErrorCategory::Internal,
            error_message: format!("Tâche inconnue: {other}"),
            timings: crate::types::TimingMetrics::default(),
            diagnostics: BTreeMap::new(),
        },
    }
}
