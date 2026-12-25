//! Interface ligne de commande `llamabench` (validate, run, report, status, export, mock-server).

use crate::config::load_manifest;
use crate::json::JsonValue;
use crate::mock_server::run_mock_server_cli;
use crate::orchestrator::{run_benchmark, RunOptions};
use crate::report::write_html_report;
use crate::storage::BenchmarkStorage;
use crate::tasks::load_task_items;
use crate::types::RunStatus;
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};

fn split_csv(val: &str) -> Option<BTreeSet<String>> {
    let set: BTreeSet<String> = val
        .split(',')
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(String::from)
        .collect();
    if set.is_empty() {
        None
    } else {
        Some(set)
    }
}

fn csv_escape(s: &str) -> String {
    if s.contains([',', '"', '\n', '\r']) {
        format!("\"{}\"", s.replace('"', "\"\""))
    } else {
        s.to_string()
    }
}

fn cmd_validate(args: &[String]) -> i32 {
    if args.len() != 1 || args[0].starts_with('-') {
        eprintln!("Usage: llamabench validate <manifest>");
        return 2;
    }
    let manifest = match load_manifest(Path::new(&args[0])) {
        Ok(m) => m,
        Err(e) => {
            eprintln!("ERREUR validation: {e}");
            return 1;
        }
    };
    for sel in &manifest.tasks {
        if let Err(e) = load_task_items(sel) {
            eprintln!("ERREUR validation dataset: {e}");
            return 1;
        }
    }
    let mut out = BTreeMap::new();
    out.insert("valid".into(), JsonValue::Bool(true));
    out.insert("name".into(), JsonValue::Str(manifest.name));
    out.insert(
        "config_fingerprint".into(),
        JsonValue::Str(manifest.config_fingerprint),
    );
    out.insert(
        "models".into(),
        JsonValue::Array(
            manifest
                .models
                .iter()
                .map(|m| JsonValue::Str(m.id.clone()))
                .collect(),
        ),
    );
    out.insert(
        "tasks".into(),
        JsonValue::Array(
            manifest
                .tasks
                .iter()
                .map(|t| JsonValue::Str(t.name.clone()))
                .collect(),
        ),
    );
    println!("{}", JsonValue::Object(out).to_json_pretty());
    0
}

fn cmd_run(args: &[String]) -> i32 {
    if args.is_empty() || args[0].starts_with('-') {
        eprintln!("Usage: llamabench run <manifest> [options]");
        return 2;
    }
    let manifest_path = PathBuf::from(&args[0]);
    let mut db_override: Option<PathBuf> = None;
    let mut report_override: Option<PathBuf> = None;
    let mut no_report = false;
    let mut opts = RunOptions::default();

    let mut i = 1;
    while i < args.len() {
        let f = args[i].as_str();
        let next = |i: &mut usize| -> Result<String, i32> {
            *i += 1;
            args.get(*i).cloned().ok_or_else(|| {
                eprintln!("Argument manquant pour {f}");
                2
            })
        };
        match f {
            "--db" => match next(&mut i) {
                Ok(v) => db_override = Some(PathBuf::from(v)),
                Err(c) => return c,
            },
            "--report" => match next(&mut i) {
                Ok(v) => report_override = Some(PathBuf::from(v)),
                Err(c) => return c,
            },
            "--resume" => opts.resume = true,
            "--run-id" => match next(&mut i) {
                Ok(v) => opts.run_id = Some(v),
                Err(c) => return c,
            },
            "--retry-errors" => opts.retry_errors = true,
            "--force-resume" => opts.force_resume = true,
            "--models" => match next(&mut i) {
                Ok(v) => opts.model_filter = split_csv(&v),
                Err(c) => return c,
            },
            "--tasks" => match next(&mut i) {
                Ok(v) => opts.task_filter = split_csv(&v),
                Err(c) => return c,
            },
            "--max-items" => match next(&mut i) {
                Ok(v) => match v.parse::<usize>() {
                    Ok(n) if n >= 1 => opts.max_items_override = Some(n),
                    _ => {
                        eprintln!("--max-items invalide: {v}");
                        return 2;
                    }
                },
                Err(c) => return c,
            },
            "--no-report" => no_report = true,
            "--no-vram" => opts.poll_vram = false,
            "--quiet" => opts.quiet = true,
            "--native-logprobs" => opts.use_native_logprobs = true,
            other => {
                eprintln!("Option inconnue pour run: {other}");
                return 2;
            }
        }
        i += 1;
    }

    let manifest = match load_manifest(&manifest_path) {
        Ok(m) => m,
        Err(e) => {
            eprintln!("ERREUR manifeste: {e}");
            return 1;
        }
    };
    let db_path = db_override.unwrap_or_else(|| PathBuf::from(&manifest.db_path));
    let report_path = report_override.unwrap_or_else(|| PathBuf::from(&manifest.report_path));

    let storage = match BenchmarkStorage::open(&db_path) {
        Ok(s) => s,
        Err(e) => {
            eprintln!("ERREUR SQLite: {e}");
            return 1;
        }
    };
    let outcome = match run_benchmark(&manifest, &storage, &opts) {
        Ok(o) => o,
        Err(e) => {
            eprintln!("ERREUR exécution: {e}");
            return 1;
        }
    };
    if !no_report && outcome.status != RunStatus::Interrupted {
        if let Err(e) = write_html_report(&storage, &outcome.run_id, &report_path) {
            eprintln!("ERREUR rapport HTML: {e}");
            return 1;
        }
        if !opts.quiet {
            eprintln!(
                "[llamabench] Rapport HTML généré: {}",
                report_path.display()
            );
        }
    }

    let mut summary = BTreeMap::new();
    summary.insert("run_id".into(), JsonValue::Str(outcome.run_id));
    summary.insert(
        "status".into(),
        JsonValue::Str(outcome.status.as_str().into()),
    );
    summary.insert("resumed".into(), JsonValue::Bool(outcome.resumed));
    summary.insert(
        "models_completed".into(),
        JsonValue::Int(outcome.models_completed as i64),
    );
    summary.insert(
        "models_failed".into(),
        JsonValue::Int(outcome.models_failed as i64),
    );
    summary.insert(
        "items_executed".into(),
        JsonValue::Int(outcome.items_executed as i64),
    );
    summary.insert(
        "items_skipped".into(),
        JsonValue::Int(outcome.items_skipped as i64),
    );
    summary.insert(
        "warnings".into(),
        JsonValue::Array(outcome.warnings.into_iter().map(JsonValue::Str).collect()),
    );
    summary.insert(
        "db_path".into(),
        JsonValue::Str(db_path.display().to_string()),
    );
    summary.insert(
        "report_path".into(),
        if no_report {
            JsonValue::Null
        } else {
            JsonValue::Str(report_path.display().to_string())
        },
    );
    println!("{}", JsonValue::Object(summary).to_json_pretty());

    match outcome.status {
        RunStatus::Interrupted => 130,
        RunStatus::Failed => 1,
        _ => 0,
    }
}

fn cmd_report(args: &[String]) -> i32 {
    let mut db: Option<PathBuf> = None;
    let mut run_id: Option<String> = None;
    let mut out: Option<PathBuf> = None;
    let mut i = 0;
    while i < args.len() {
        let f = args[i].as_str();
        let next = |i: &mut usize| -> Result<String, i32> {
            *i += 1;
            args.get(*i).cloned().ok_or_else(|| {
                eprintln!("Valeur manquante pour {f}");
                2
            })
        };
        match f {
            "--db" => match next(&mut i) {
                Ok(v) => db = Some(PathBuf::from(v)),
                Err(c) => return c,
            },
            "--run-id" => match next(&mut i) {
                Ok(v) => run_id = Some(v),
                Err(c) => return c,
            },
            "--output" | "--out" => match next(&mut i) {
                Ok(v) => out = Some(PathBuf::from(v)),
                Err(c) => return c,
            },
            other => {
                eprintln!("Option inconnue: {other}");
                return 2;
            }
        }
        i += 1;
    }
    let (Some(db_path), Some(out_path)) = (db, out) else {
        eprintln!("Usage: llamabench report --db <path> --out <html_path> [--run-id <id>]");
        return 2;
    };
    if !db_path.is_file() {
        eprintln!("ERREUR: base SQLite introuvable: {}", db_path.display());
        return 1;
    }
    let storage = match BenchmarkStorage::open(&db_path) {
        Ok(s) => s,
        Err(e) => {
            eprintln!("ERREUR SQLite: {e}");
            return 1;
        }
    };
    let rid = match run_id {
        Some(r) => r,
        None => match storage.find_resumable_run(None) {
            Ok(Some(r)) => r,
            _ => {
                eprintln!("ERREUR: aucun run trouvé");
                return 1;
            }
        },
    };
    if let Err(e) = write_html_report(&storage, &rid, &out_path) {
        eprintln!("ERREUR rapport: {e}");
        return 1;
    }
    println!("Rapport HTML écrit dans {}", out_path.display());
    0
}

fn cmd_status(args: &[String]) -> i32 {
    let mut db: Option<PathBuf> = None;
    let mut limit = 20usize;
    let mut i = 0;
    while i < args.len() {
        let f = args[i].as_str();
        let next = |i: &mut usize| -> Result<String, i32> {
            *i += 1;
            args.get(*i).cloned().ok_or_else(|| {
                eprintln!("Valeur manquante pour {f}");
                2
            })
        };
        match f {
            "--db" => match next(&mut i) {
                Ok(v) => db = Some(PathBuf::from(v)),
                Err(c) => return c,
            },
            "--limit" => match next(&mut i) {
                Ok(v) => limit = v.parse().unwrap_or(20),
                Err(c) => return c,
            },
            other => {
                eprintln!("Option inconnue: {other}");
                return 2;
            }
        }
        i += 1;
    }
    let Some(db_path) = db else {
        eprintln!("Usage: llamabench status --db <path> [--limit N]");
        return 2;
    };
    if !db_path.is_file() {
        eprintln!("ERREUR: base SQLite introuvable: {}", db_path.display());
        return 1;
    }
    let storage = match BenchmarkStorage::open(&db_path) {
        Ok(s) => s,
        Err(e) => {
            eprintln!("ERREUR SQLite: {e}");
            return 1;
        }
    };
    let runs = match storage.list_runs(limit) {
        Ok(r) => r,
        Err(e) => {
            eprintln!("ERREUR: {e}");
            return 1;
        }
    };
    let mut out = Vec::new();
    for r in runs {
        if let Some(mut m) = r.as_object().cloned() {
            let rid = m.get("run_id").and_then(JsonValue::as_str).unwrap_or("");
            let cnt = storage.count_items(rid).unwrap_or(0);
            m.insert("item_results_count".into(), JsonValue::Int(cnt as i64));
            out.push(JsonValue::Object(m));
        }
    }
    println!("{}", JsonValue::Array(out).to_json_pretty());
    0
}

fn cmd_export(args: &[String]) -> i32 {
    let mut db: Option<PathBuf> = None;
    let mut run_id: Option<String> = None;
    let mut fmt_s: Option<String> = None;
    let mut out: Option<PathBuf> = None;
    let mut i = 0;
    while i < args.len() {
        let f = args[i].as_str();
        let next = |i: &mut usize| -> Result<String, i32> {
            *i += 1;
            args.get(*i).cloned().ok_or_else(|| {
                eprintln!("Valeur manquante pour {f}");
                2
            })
        };
        match f {
            "--db" => match next(&mut i) {
                Ok(v) => db = Some(PathBuf::from(v)),
                Err(c) => return c,
            },
            "--run-id" => match next(&mut i) {
                Ok(v) => run_id = Some(v),
                Err(c) => return c,
            },
            "--format" => match next(&mut i) {
                Ok(v) => fmt_s = Some(v),
                Err(c) => return c,
            },
            "--output" | "--out" => match next(&mut i) {
                Ok(v) => out = Some(PathBuf::from(v)),
                Err(c) => return c,
            },
            other => {
                eprintln!("Option inconnue: {other}");
                return 2;
            }
        }
        i += 1;
    }
    let (Some(db_path), Some(format), Some(out_path)) = (db, fmt_s, out) else {
        eprintln!("Usage: llamabench export --db <path> --format json|csv --out <path>");
        return 2;
    };
    if format != "json" && format != "csv" {
        eprintln!("Format invalide: {format} (attendu json ou csv)");
        return 2;
    }
    if !db_path.is_file() {
        eprintln!("ERREUR: base SQLite introuvable: {}", db_path.display());
        return 1;
    }
    if let Some(parent) = out_path.parent() {
        if !parent.as_os_str().is_empty() {
            let _ = fs::create_dir_all(parent);
        }
    }
    let storage = match BenchmarkStorage::open(&db_path) {
        Ok(s) => s,
        Err(e) => {
            eprintln!("ERREUR SQLite: {e}");
            return 1;
        }
    };
    let rid = match run_id {
        Some(r) => r,
        None => match storage.find_resumable_run(None) {
            Ok(Some(r)) => r,
            _ => {
                eprintln!("ERREUR: aucun run trouvé");
                return 1;
            }
        },
    };
    if format == "json" {
        let analytics = match storage.build_run_analytics(&rid) {
            Ok(a) => a,
            Err(e) => {
                eprintln!("ERREUR export: {e}");
                return 1;
            }
        };
        if let Err(e) = fs::write(&out_path, analytics.to_json_pretty()) {
            eprintln!("ERREUR écriture: {e}");
            return 1;
        }
    } else {
        let rows = match storage.get_item_rows(&rid, None) {
            Ok(r) => r,
            Err(e) => {
                eprintln!("ERREUR export: {e}");
                return 1;
            }
        };
        let fields = [
            "run_id",
            "model_id",
            "task_name",
            "item_id",
            "passed",
            "score",
            "status",
            "error_category",
            "ttft_ms",
            "total_ms",
            "gen_tok_s",
            "prompt_tok_s",
            "attempt",
        ];
        let mut csv = fields.join(",");
        csv.push('\n');
        for row in rows {
            let vals: Vec<String> = fields
                .iter()
                .map(|k| match row.get(k) {
                    Some(JsonValue::Str(s)) => csv_escape(s),
                    Some(JsonValue::Bool(b)) => b.to_string(),
                    Some(JsonValue::Int(i)) => i.to_string(),
                    Some(JsonValue::Float(f)) => f.to_string(),
                    _ => String::new(),
                })
                .collect();
            csv.push_str(&vals.join(","));
            csv.push('\n');
        }
        if let Err(e) = fs::write(&out_path, csv) {
            eprintln!("ERREUR écriture: {e}");
            return 1;
        }
    }
    println!("Export {format} écrit dans {}", out_path.display());
    0
}

pub fn run_cli(args: &[String]) -> i32 {
    if args.is_empty() {
        eprintln!("Usage: llamabench <validate|run|report|status|export|mock-server> ...");
        return 2;
    }
    match args[0].as_str() {
        "validate" => cmd_validate(&args[1..]),
        "run" => cmd_run(&args[1..]),
        "report" => cmd_report(&args[1..]),
        "status" => cmd_status(&args[1..]),
        "export" => cmd_export(&args[1..]),
        "mock-server" => run_mock_server_cli(&args[1..]),
        "-h" | "--help" | "help" => {
            println!(
                "llamabench v{} (Rust + x86_64 Assembly, zéro crate externe)",
                env!("CARGO_PKG_VERSION")
            );
            println!("Commandes: validate, run, report, status, export, mock-server");
            0
        }
        other => {
            eprintln!("Commande inconnue: {other}");
            2
        }
    }
}
