//! Chargement YAML/TOML, validation stricte, interpolation `${VAR}`, fingerprint SHA-256 et commandes llama.cpp.

use crate::json::JsonValue;
use crate::sha256::sha256_hex;
use crate::sys_asm::simd_has_nul;
use crate::toml_lite::load_toml;
use crate::types::{
    BackendType, BenchmarkManifest, LoraAdapter, ModelConfig, RuntimeConfig, SamplingParams,
    TaskSelection,
};
use crate::yaml::load_yaml;
use std::collections::{BTreeMap, BTreeSet};
use std::env;
use std::fs;
use std::path::Path;

pub const DEFAULT_TASKS: &[&str] = &[
    "math_reasoning",
    "code_gen",
    "perplexity",
    "format_compliance",
];

const RESERVED_SERVER_FLAGS: &[&str] = &[
    "-m",
    "--model",
    "--host",
    "--port",
    "--lora",
    "--lora-scaled",
    "-c",
    "--ctx-size",
    "-ngl",
    "--n-gpu-layers",
    "-t",
    "--threads",
];

pub fn interpolate_env_str(
    value: &str,
    env_map: &BTreeMap<String, String>,
    depth: usize,
) -> Result<String, String> {
    if depth > 8 {
        return Err(format!(
            "Récursion excessive lors de l'interpolation env de {value:?}"
        ));
    }
    let bytes = value.as_bytes();
    let mut out = String::with_capacity(value.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'$' {
            if i + 1 < bytes.len() && bytes[i + 1] == b'$' {
                out.push('$');
                i += 2;
                continue;
            }
            if i + 1 < bytes.len() && bytes[i + 1] == b'{' {
                let start = i + 2;
                let Some(rel_end) = value[start..].find('}') else {
                    return Err(format!(
                        "Syntaxe d'interpolation env invalide dans {value:?}"
                    ));
                };
                let expr = &value[start..start + rel_end];
                let (var_name, default_opt) = if let Some(sep) = expr.find(":-") {
                    (&expr[..sep], Some(&expr[sep + 2..]))
                } else {
                    (expr, None)
                };
                if var_name.is_empty()
                    || !var_name
                        .bytes()
                        .next()
                        .is_some_and(|b| b.is_ascii_alphabetic() || b == b'_')
                    || !var_name
                        .bytes()
                        .all(|b| b.is_ascii_alphanumeric() || b == b'_')
                {
                    return Err(format!("Nom de variable env invalide: {var_name:?}"));
                }
                if let Some(val) = env_map.get(var_name) {
                    if val.contains("${") || val.contains("$$") {
                        out.push_str(&interpolate_env_str(val, env_map, depth + 1)?);
                    } else {
                        out.push_str(val);
                    }
                } else if let Some(def) = default_opt {
                    out.push_str(def);
                } else {
                    return Err(format!("Variable d'environnement manquante: {var_name}"));
                }
                i = start + rel_end + 1;
                continue;
            }
        }
        let ch = value[i..].chars().next().expect("valid utf8");
        out.push(ch);
        i += ch.len_utf8();
    }
    Ok(out)
}

fn interpolate_json(
    val: &JsonValue,
    env_map: &BTreeMap<String, String>,
) -> Result<JsonValue, String> {
    match val {
        JsonValue::Str(s) => Ok(JsonValue::Str(interpolate_env_str(s, env_map, 0)?)),
        JsonValue::Array(arr) => {
            let mut out = Vec::with_capacity(arr.len());
            for item in arr {
                out.push(interpolate_json(item, env_map)?);
            }
            Ok(JsonValue::Array(out))
        }
        JsonValue::Object(map) => {
            let mut out = BTreeMap::new();
            for (k, v) in map {
                out.insert(k.clone(), interpolate_json(v, env_map)?);
            }
            Ok(JsonValue::Object(out))
        }
        other => Ok(other.clone()),
    }
}

fn merge_maps(
    base: &BTreeMap<String, JsonValue>,
    over: &BTreeMap<String, JsonValue>,
) -> BTreeMap<String, JsonValue> {
    let mut out = base.clone();
    for (k, v) in over {
        match (out.get(k), v) {
            (Some(JsonValue::Object(bm)), JsonValue::Object(om)) => {
                out.insert(k.clone(), JsonValue::Object(merge_maps(bm, om)));
            }
            _ => {
                out.insert(k.clone(), v.clone());
            }
        }
    }
    out
}

fn req_obj<'a>(val: &'a JsonValue, ctx: &str) -> Result<&'a BTreeMap<String, JsonValue>, String> {
    val.as_object()
        .ok_or_else(|| format!("{ctx} doit être un objet"))
}

fn req_str(val: &JsonValue, ctx: &str) -> Result<String, String> {
    let s = val
        .as_str()
        .ok_or_else(|| format!("{ctx} doit être une chaîne"))?;
    if simd_has_nul(s.as_bytes()) {
        return Err(format!("{ctx} contient un octet NUL interdit"));
    }
    if s.trim().is_empty() {
        return Err(format!("{ctx} ne peut pas être vide"));
    }
    Ok(s.to_string())
}

fn req_bool(val: &JsonValue, ctx: &str) -> Result<bool, String> {
    val.as_bool()
        .ok_or_else(|| format!("{ctx} doit être un booléen"))
}

fn req_strict_i64(
    val: &JsonValue,
    ctx: &str,
    min: Option<i64>,
    max: Option<i64>,
) -> Result<i64, String> {
    let i = match val {
        JsonValue::Int(x) => *x,
        _ => return Err(format!("{ctx} doit être un entier strict")),
    };
    if let Some(lo) = min {
        if i < lo {
            return Err(format!("{ctx} doit être >= {lo}, reçu {i}"));
        }
    }
    if let Some(hi) = max {
        if i > hi {
            return Err(format!("{ctx} doit être <= {hi}, reçu {i}"));
        }
    }
    Ok(i)
}

fn req_finite_f64(val: &JsonValue, ctx: &str) -> Result<f64, String> {
    let f = match val {
        JsonValue::Int(i) => *i as f64,
        JsonValue::Float(x) => *x,
        _ => return Err(format!("{ctx} doit être numérique (non bool)")),
    };
    if !f.is_finite() {
        return Err(format!("{ctx} doit être un nombre fini"));
    }
    Ok(f)
}

fn req_str_list(val: &JsonValue, ctx: &str) -> Result<Vec<String>, String> {
    let arr = val
        .as_array()
        .ok_or_else(|| format!("{ctx} doit être une liste"))?;
    let mut out = Vec::with_capacity(arr.len());
    for (i, item) in arr.iter().enumerate() {
        let s = req_str(item, &format!("{ctx}[{i}]"))?;
        if s.contains('\0') || s.contains('\n') || s.contains('\r') {
            return Err(format!(
                "{ctx}[{i}] contient un caractère de contrôle interdit"
            ));
        }
        out.push(s);
    }
    Ok(out)
}

fn reject_unknown_keys(
    map: &BTreeMap<String, JsonValue>,
    allowed: &[&str],
    ctx: &str,
) -> Result<(), String> {
    for k in map.keys() {
        if !allowed.contains(&k.as_str()) {
            return Err(format!("Clé inconnue dans {ctx}: {k:?}"));
        }
    }
    Ok(())
}

fn validate_llama_flags(flags: &[String], model_id: &str) -> Result<(), String> {
    for (idx, flag) in flags.iter().enumerate() {
        if flag.contains('\0') || flag.contains('\n') || flag.contains('\r') {
            return Err(format!(
                "llama_flags[{idx}] invalide pour {model_id}: caractère de contrôle"
            ));
        }
        if flag.contains(';') || flag.contains('|') || flag.contains('`') || flag.contains("$(") {
            return Err(format!(
                "llama_flags[{idx}] suspect pour {model_id}: métacaractère shell interdit ({flag:?})"
            ));
        }
        let name = flag.split('=').next().unwrap_or("");
        if RESERVED_SERVER_FLAGS.contains(&name) {
            return Err(format!(
                "Flag réservé {name:?} interdit dans llama_flags pour {model_id}"
            ));
        }
    }
    Ok(())
}

fn parse_sampling(raw: Option<&JsonValue>, ctx: &str) -> Result<SamplingParams, String> {
    let Some(v) = raw else {
        return Ok(SamplingParams::default());
    };
    let map = req_obj(v, ctx)?;
    reject_unknown_keys(
        map,
        &[
            "temperature",
            "top_p",
            "top_k",
            "seed",
            "max_tokens",
            "stop",
        ],
        ctx,
    )?;
    let mut sp = SamplingParams::default();
    if let Some(x) = map.get("temperature") {
        sp.temperature = req_finite_f64(x, &format!("{ctx}.temperature"))?;
    }
    if let Some(x) = map.get("top_p") {
        sp.top_p = req_finite_f64(x, &format!("{ctx}.top_p"))?;
    }
    if let Some(x) = map.get("top_k") {
        if !x.is_null() {
            sp.top_k = Some(req_strict_i64(
                x,
                &format!("{ctx}.top_k"),
                Some(0),
                Some(100_000),
            )?);
        }
    }
    if let Some(x) = map.get("seed") {
        sp.seed = req_strict_i64(x, &format!("{ctx}.seed"), Some(0), None)? as u64;
    }
    if let Some(x) = map.get("max_tokens") {
        sp.max_tokens =
            req_strict_i64(x, &format!("{ctx}.max_tokens"), Some(1), Some(1_048_576))? as u64;
    }
    if let Some(x) = map.get("stop") {
        sp.stop = req_str_list(x, &format!("{ctx}.stop"))?;
    }
    sp.validate()?;
    Ok(sp)
}

fn parse_runtime(raw: Option<&JsonValue>, ctx: &str) -> Result<RuntimeConfig, String> {
    let Some(v) = raw else {
        return Ok(RuntimeConfig::default());
    };
    let map = req_obj(v, ctx)?;
    let allowed = [
        "host",
        "port",
        "ctx_size",
        "n_gpu_layers",
        "threads",
        "startup_timeout_s",
        "request_timeout_s",
        "stream_idle_timeout_s",
        "shutdown_timeout_s",
        "warmup_requests",
        "max_retries",
        "max_server_restarts",
        "health_poll_interval_s",
        "max_response_bytes",
        "perplexity_stride",
        "perplexity_window",
        "code_timeout_s",
        "code_memory_limit_mb",
    ];
    reject_unknown_keys(map, &allowed, ctx)?;
    let mut rt = RuntimeConfig::default();
    if let Some(x) = map.get("host") {
        rt.host = req_str(x, &format!("{ctx}.host"))?;
    }
    if let Some(x) = map.get("port") {
        if !x.is_null() {
            rt.port = Some(req_strict_i64(x, &format!("{ctx}.port"), Some(1), Some(65535))? as u16);
        }
    }
    if let Some(x) = map.get("ctx_size") {
        rt.ctx_size =
            req_strict_i64(x, &format!("{ctx}.ctx_size"), Some(64), Some(1_048_576))? as u32;
    }
    if let Some(x) = map.get("n_gpu_layers") {
        rt.n_gpu_layers =
            req_strict_i64(x, &format!("{ctx}.n_gpu_layers"), Some(-1), Some(1000))? as i32;
    }
    if let Some(x) = map.get("threads") {
        if !x.is_null() {
            rt.threads =
                Some(req_strict_i64(x, &format!("{ctx}.threads"), Some(1), Some(1024))? as u32);
        }
    }
    if let Some(x) = map.get("startup_timeout_s") {
        rt.startup_timeout_s = req_finite_f64(x, &format!("{ctx}.startup_timeout_s"))?;
    }
    if let Some(x) = map.get("request_timeout_s") {
        rt.request_timeout_s = req_finite_f64(x, &format!("{ctx}.request_timeout_s"))?;
    }
    if let Some(x) = map.get("stream_idle_timeout_s") {
        rt.stream_idle_timeout_s = req_finite_f64(x, &format!("{ctx}.stream_idle_timeout_s"))?;
    }
    if let Some(x) = map.get("shutdown_timeout_s") {
        rt.shutdown_timeout_s = req_finite_f64(x, &format!("{ctx}.shutdown_timeout_s"))?;
    }
    if let Some(x) = map.get("warmup_requests") {
        rt.warmup_requests =
            req_strict_i64(x, &format!("{ctx}.warmup_requests"), Some(0), Some(20))? as u32;
    }
    if let Some(x) = map.get("max_retries") {
        rt.max_retries =
            req_strict_i64(x, &format!("{ctx}.max_retries"), Some(0), Some(20))? as u32;
    }
    if let Some(x) = map.get("max_server_restarts") {
        rt.max_server_restarts =
            req_strict_i64(x, &format!("{ctx}.max_server_restarts"), Some(0), Some(10))? as u32;
    }
    if let Some(x) = map.get("health_poll_interval_s") {
        rt.health_poll_interval_s = req_finite_f64(x, &format!("{ctx}.health_poll_interval_s"))?;
    }
    if let Some(x) = map.get("max_response_bytes") {
        rt.max_response_bytes = req_strict_i64(
            x,
            &format!("{ctx}.max_response_bytes"),
            Some(1024),
            Some(256 * 1024 * 1024),
        )? as usize;
    }
    if let Some(x) = map.get("perplexity_stride") {
        rt.perplexity_stride =
            req_strict_i64(x, &format!("{ctx}.perplexity_stride"), Some(1), Some(65536))? as usize;
    }
    if let Some(x) = map.get("perplexity_window") {
        rt.perplexity_window =
            req_strict_i64(x, &format!("{ctx}.perplexity_window"), Some(2), Some(65536))? as usize;
    }
    if let Some(x) = map.get("code_timeout_s") {
        rt.code_timeout_s = req_finite_f64(x, &format!("{ctx}.code_timeout_s"))?;
    }
    if let Some(x) = map.get("code_memory_limit_mb") {
        rt.code_memory_limit_mb = req_strict_i64(
            x,
            &format!("{ctx}.code_memory_limit_mb"),
            Some(64),
            Some(16384),
        )? as u32;
    }
    rt.validate()?;
    Ok(rt)
}

fn parse_loras(map: &BTreeMap<String, JsonValue>, ctx: &str) -> Result<Vec<LoraAdapter>, String> {
    let mut out = Vec::new();
    if let Some(lp) = map.get("lora_path") {
        if !lp.is_null() {
            let path = req_str(lp, &format!("{ctx}.lora_path"))?;
            let scale = match map.get("lora_scale") {
                Some(sv) => req_finite_f64(sv, &format!("{ctx}.lora_scale"))?,
                None => 1.0,
            };
            let adapter = LoraAdapter { path, scale };
            adapter.validate()?;
            out.push(adapter);
        }
    }
    if let Some(lv) = map.get("loras") {
        if !lv.is_null() {
            let arr = lv
                .as_array()
                .ok_or_else(|| format!("{ctx}.loras doit être une liste"))?;
            for (i, entry) in arr.iter().enumerate() {
                if let Some(s) = entry.as_str() {
                    let adapter = LoraAdapter {
                        path: s.to_string(),
                        scale: 1.0,
                    };
                    adapter.validate()?;
                    out.push(adapter);
                } else {
                    let em = req_obj(entry, &format!("{ctx}.loras[{i}]"))?;
                    reject_unknown_keys(em, &["path", "scale"], &format!("{ctx}.loras[{i}]"))?;
                    let path = req_str(
                        em.get("path")
                            .ok_or_else(|| format!("{ctx}.loras[{i}].path manquant"))?,
                        &format!("{ctx}.loras[{i}].path"),
                    )?;
                    let scale = match em.get("scale") {
                        Some(sv) => req_finite_f64(sv, &format!("{ctx}.loras[{i}].scale"))?,
                        None => 1.0,
                    };
                    let adapter = LoraAdapter { path, scale };
                    adapter.validate()?;
                    out.push(adapter);
                }
            }
        }
    }
    Ok(out)
}

fn parse_tasks(raw: Option<&JsonValue>) -> Result<Vec<TaskSelection>, String> {
    let Some(v) = raw else {
        return Ok(DEFAULT_TASKS
            .iter()
            .map(|t| TaskSelection {
                name: (*t).to_string(),
                dataset_path: None,
                max_items: None,
                strict_format: true,
            })
            .collect());
    };
    let arr = v
        .as_array()
        .ok_or_else(|| "tasks doit être une liste non vide".to_string())?;
    if arr.is_empty() {
        return Err("tasks doit être une liste non vide".into());
    }
    let mut seen = BTreeSet::new();
    let mut out = Vec::with_capacity(arr.len());
    for (i, entry) in arr.iter().enumerate() {
        let sel = if let Some(s) = entry.as_str() {
            if s.trim().is_empty() {
                return Err(format!("tasks[{i}] vide"));
            }
            TaskSelection {
                name: s.to_string(),
                dataset_path: None,
                max_items: None,
                strict_format: true,
            }
        } else {
            let m = req_obj(entry, &format!("tasks[{i}]"))?;
            reject_unknown_keys(
                m,
                &["name", "dataset_path", "max_items", "strict_format"],
                &format!("tasks[{i}]"),
            )?;
            let name = req_str(
                m.get("name")
                    .ok_or_else(|| format!("tasks[{i}].name manquant"))?,
                &format!("tasks[{i}].name"),
            )?;
            let dataset_path = match m.get("dataset_path") {
                Some(dp) if !dp.is_null() => {
                    Some(req_str(dp, &format!("tasks[{i}].dataset_path"))?)
                }
                _ => None,
            };
            let max_items = match m.get("max_items") {
                Some(mi) if !mi.is_null() => Some(req_strict_i64(
                    mi,
                    &format!("tasks[{i}].max_items"),
                    Some(1),
                    Some(100_000),
                )? as usize),
                _ => None,
            };
            let strict_format = match m.get("strict_format") {
                Some(sf) => req_bool(sf, &format!("tasks[{i}].strict_format"))?,
                None => true,
            };
            TaskSelection {
                name,
                dataset_path,
                max_items,
                strict_format,
            }
        };
        if !seen.insert(sel.name.clone()) {
            return Err(format!("Tâche dupliquée: {:?}", sel.name));
        }
        if !DEFAULT_TASKS.contains(&sel.name.as_str()) && sel.dataset_path.is_none() {
            return Err(format!("Tâche inconnue sans dataset_path: {:?}", sel.name));
        }
        out.push(sel);
    }
    Ok(out)
}

pub fn compute_config_fingerprint(manifest: &BenchmarkManifest) -> String {
    let mut canonical = BTreeMap::new();
    canonical.insert("name".into(), JsonValue::Str(manifest.name.clone()));
    canonical.insert(
        "models".into(),
        JsonValue::Array(manifest.models.iter().map(ModelConfig::to_json).collect()),
    );
    canonical.insert(
        "tasks".into(),
        JsonValue::Array(manifest.tasks.iter().map(TaskSelection::to_json).collect()),
    );
    let payload = JsonValue::Object(canonical).to_json_string();
    sha256_hex(payload.as_bytes())
}

pub fn parse_manifest_json(
    raw: &JsonValue,
    env_map: &BTreeMap<String, String>,
    source_path: Option<String>,
) -> Result<BenchmarkManifest, String> {
    let interp = interpolate_json(raw, env_map)?;
    let root = req_obj(&interp, "manifest")?;
    reject_unknown_keys(
        root,
        &[
            "name",
            "db_path",
            "report_path",
            "defaults",
            "models",
            "tasks",
        ],
        "manifest",
    )?;
    let name = match root.get("name") {
        Some(v) => req_str(v, "name")?,
        None => "llamabench-run".to_string(),
    };
    let db_path = match root.get("db_path") {
        Some(v) => req_str(v, "db_path")?,
        None => "reports/llamabench.sqlite".to_string(),
    };
    let report_path = match root.get("report_path") {
        Some(v) => req_str(v, "report_path")?,
        None => "reports/llamabench_report.html".to_string(),
    };
    let defaults = match root.get("defaults") {
        Some(v) => req_obj(v, "defaults")?.clone(),
        None => BTreeMap::new(),
    };
    let tasks = parse_tasks(root.get("tasks"))?;
    let raw_models = root
        .get("models")
        .and_then(JsonValue::as_array)
        .ok_or_else(|| "models doit être une liste non vide".to_string())?;
    if raw_models.is_empty() {
        return Err("models doit être une liste non vide".into());
    }

    let allowed_model = [
        "id",
        "model_path",
        "backend",
        "binary_path",
        "quantization",
        "lora_path",
        "lora_scale",
        "loras",
        "llama_flags",
        "mock_profile",
        "mock_args",
        "sampling",
        "runtime",
        "metadata",
    ];
    let mut seen_ids = BTreeSet::new();
    let mut models = Vec::with_capacity(raw_models.len());

    for (idx, entry) in raw_models.iter().enumerate() {
        let em = req_obj(entry, &format!("models[{idx}]"))?;
        let merged = merge_maps(&defaults, em);
        reject_unknown_keys(&merged, &allowed_model, &format!("models[{idx}]"))?;

        let id = req_str(
            merged
                .get("id")
                .ok_or_else(|| format!("models[{idx}].id manquant"))?,
            &format!("models[{idx}].id"),
        )?;
        if id.contains('\n') || id.contains('\r') {
            return Err(format!("model id invalide: {id:?}"));
        }
        if !seen_ids.insert(id.clone()) {
            return Err(format!("ID de modèle dupliqué: {id:?}"));
        }
        let model_path = req_str(
            merged
                .get("model_path")
                .ok_or_else(|| format!("models[{idx}].model_path manquant"))?,
            &format!("models[{idx}].model_path"),
        )?;
        if model_path.contains('\n') || model_path.contains('\r') {
            return Err(format!("model_path invalide pour {id}"));
        }
        let backend_s = match merged.get("backend") {
            Some(v) => req_str(v, &format!("models[{idx}].backend"))?,
            None => "mock".to_string(),
        };
        let backend = BackendType::parse(&backend_s)?;
        let binary_path = match merged.get("binary_path") {
            Some(v) if !v.is_null() => Some(req_str(v, &format!("models[{idx}].binary_path"))?),
            _ => None,
        };
        let quantization = match merged.get("quantization") {
            Some(v) => req_str(v, &format!("models[{idx}].quantization"))?,
            None => "unknown".to_string(),
        };
        let loras = parse_loras(&merged, &format!("models[{idx}]"))?;
        let llama_flags = match merged.get("llama_flags") {
            Some(v) => req_str_list(v, &format!("models[{idx}].llama_flags"))?,
            None => Vec::new(),
        };
        validate_llama_flags(&llama_flags, &id)?;
        let mock_profile = match merged.get("mock_profile") {
            Some(v) => req_str(v, &format!("models[{idx}].mock_profile"))?,
            None => "q6_balanced".to_string(),
        };
        let mock_args = match merged.get("mock_args") {
            Some(v) => req_str_list(v, &format!("models[{idx}].mock_args"))?,
            None => Vec::new(),
        };
        let sampling = parse_sampling(merged.get("sampling"), &format!("models[{idx}].sampling"))?;
        let runtime = parse_runtime(merged.get("runtime"), &format!("models[{idx}].runtime"))?;
        let mut metadata = BTreeMap::new();
        if let Some(mv) = merged.get("metadata") {
            let mm = req_obj(mv, &format!("models[{idx}].metadata"))?;
            for (k, v) in mm {
                let s = match v {
                    JsonValue::Str(sv) => sv.clone(),
                    other => other.to_json_string(),
                };
                metadata.insert(k.clone(), s);
            }
        }
        models.push(ModelConfig {
            id,
            model_path,
            backend,
            binary_path,
            quantization,
            loras,
            llama_flags,
            mock_profile,
            mock_args,
            sampling,
            runtime,
            metadata,
        });
    }

    let mut manifest = BenchmarkManifest {
        name,
        models,
        tasks,
        db_path,
        report_path,
        config_fingerprint: String::new(),
        source_path,
    };
    manifest.config_fingerprint = compute_config_fingerprint(&manifest);
    Ok(manifest)
}

pub fn load_manifest_with_env(
    path: &Path,
    env_map: &BTreeMap<String, String>,
) -> Result<BenchmarkManifest, String> {
    if !path.is_file() {
        return Err(format!("Manifeste introuvable: {}", path.display()));
    }
    let bytes =
        fs::read(path).map_err(|e| format!("Lecture impossible {}: {e}", path.display()))?;
    if simd_has_nul(&bytes) {
        return Err(format!("Octet NUL détecté dans {}", path.display()));
    }
    let text = String::from_utf8(bytes)
        .map_err(|e| format!("Encodage UTF-8 invalide dans {}: {e}", path.display()))?;
    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    let parsed = match ext.as_str() {
        "yaml" | "yml" => load_yaml(&text).map_err(|e| e.to_string())?,
        "toml" => load_toml(&text).map_err(|e| e.to_string())?,
        _ => {
            return Err(format!(
                "Extension non supportée {ext:?} (attendu .yaml/.yml/.toml)"
            ));
        }
    };
    parse_manifest_json(&parsed, env_map, Some(path.display().to_string()))
}

pub fn load_manifest(path: &Path) -> Result<BenchmarkManifest, String> {
    let env_map: BTreeMap<String, String> = env::vars().collect();
    load_manifest_with_env(path, &env_map)
}

pub fn build_llama_server_cmd(
    model: &ModelConfig,
    host: &str,
    port: u16,
    binary: Option<&str>,
) -> Vec<String> {
    let exe = binary
        .or(model.binary_path.as_deref())
        .unwrap_or("llama-server");
    let mut cmd = vec![
        exe.to_string(),
        "--model".into(),
        model.model_path.clone(),
        "--host".into(),
        host.to_string(),
        "--port".into(),
        port.to_string(),
        "--ctx-size".into(),
        model.runtime.ctx_size.to_string(),
        "--n-gpu-layers".into(),
        model.runtime.n_gpu_layers.to_string(),
    ];
    if let Some(t) = model.runtime.threads {
        cmd.push("--threads".into());
        cmd.push(t.to_string());
    }
    for lora in &model.loras {
        if (lora.scale - 1.0).abs() < 1e-12 {
            cmd.push("--lora".into());
            cmd.push(lora.path.clone());
        } else {
            cmd.push("--lora-scaled".into());
            cmd.push(lora.path.clone());
            cmd.push(format!("{}", lora.scale));
        }
    }
    cmd.extend(model.llama_flags.iter().cloned());
    cmd
}

pub fn build_llama_cli_cmd(
    model: &ModelConfig,
    prompt: &str,
    sampling: Option<&SamplingParams>,
    binary: Option<&str>,
) -> Vec<String> {
    let exe = binary
        .or(model.binary_path.as_deref())
        .unwrap_or("llama-cli");
    let sp = sampling.unwrap_or(&model.sampling);
    let mut cmd = vec![
        exe.to_string(),
        "--model".into(),
        model.model_path.clone(),
        "--ctx-size".into(),
        model.runtime.ctx_size.to_string(),
        "--n-gpu-layers".into(),
        model.runtime.n_gpu_layers.to_string(),
        "--temp".into(),
        format!("{}", sp.temperature),
        "--top-p".into(),
        format!("{}", sp.top_p),
        "--seed".into(),
        sp.seed.to_string(),
        "-n".into(),
        sp.max_tokens.to_string(),
        "--no-display-prompt".into(),
        "-p".into(),
        prompt.to_string(),
    ];
    if let Some(k) = sp.top_k {
        cmd.push("--top-k".into());
        cmd.push(k.to_string());
    }
    if let Some(t) = model.runtime.threads {
        cmd.push("--threads".into());
        cmd.push(t.to_string());
    }
    for lora in &model.loras {
        if (lora.scale - 1.0).abs() < 1e-12 {
            cmd.push("--lora".into());
            cmd.push(lora.path.clone());
        } else {
            cmd.push("--lora-scaled".into());
            cmd.push(lora.path.clone());
            cmd.push(format!("{}", lora.scale));
        }
    }
    cmd.extend(model.llama_flags.iter().cloned());
    cmd
}
