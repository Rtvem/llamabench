//! Orchestrateur séquentiel anti-contamination avec reprise incrémentale, auto-restart et SIGINT/SIGTERM ASM.

use crate::metrics::describe_env;
use crate::runner::{LlamaCliRunner, LlamaServerRunner};
use crate::storage::{make_error_result, BenchmarkStorage};
use crate::sys_asm::{install_stop_signal_handlers, stop_requested};
use crate::tasks::{evaluate_task_item, load_task_items};
use crate::types::{
    BackendType, BenchmarkManifest, ErrorCategory, ItemStatus, ModelConfig, RunStatus, TaskItem,
    TaskSelection,
};
use std::collections::{BTreeMap, BTreeSet};

#[derive(Debug, Clone)]
pub struct RunOptions {
    pub resume: bool,
    pub run_id: Option<String>,
    pub retry_errors: bool,
    pub force_resume: bool,
    pub model_filter: Option<BTreeSet<String>>,
    pub task_filter: Option<BTreeSet<String>>,
    pub max_items_override: Option<usize>,
    pub poll_vram: bool,
    pub quiet: bool,
    pub use_native_logprobs: bool,
}

impl Default for RunOptions {
    fn default() -> Self {
        Self {
            resume: false,
            run_id: None,
            retry_errors: false,
            force_resume: false,
            model_filter: None,
            task_filter: None,
            max_items_override: None,
            poll_vram: true,
            quiet: false,
            use_native_logprobs: false,
        }
    }
}

#[derive(Debug, Clone)]
pub struct OrchestratorOutcome {
    pub run_id: String,
    pub status: RunStatus,
    pub resumed: bool,
    pub warnings: Vec<String>,
    pub models_completed: usize,
    pub models_failed: usize,
    pub items_executed: usize,
    pub items_skipped: usize,
}

fn select_models_and_tasks(
    manifest: &BenchmarkManifest,
    opts: &RunOptions,
) -> Result<(Vec<ModelConfig>, Vec<TaskSelection>), String> {
    let models = if let Some(ref mf) = opts.model_filter {
        let avail: BTreeSet<&str> = manifest.models.iter().map(|m| m.id.as_str()).collect();
        for want in mf {
            if !avail.contains(want.as_str()) {
                return Err(format!("Modèle inconnu: {want:?}"));
            }
        }
        manifest
            .models
            .iter()
            .filter(|m| mf.contains(&m.id))
            .cloned()
            .collect()
    } else {
        manifest.models.clone()
    };

    let tasks_raw = if let Some(ref tf) = opts.task_filter {
        let avail: BTreeSet<&str> = manifest.tasks.iter().map(|t| t.name.as_str()).collect();
        for want in tf {
            if !avail.contains(want.as_str()) {
                return Err(format!("Tâche inconnue: {want:?}"));
            }
        }
        manifest
            .tasks
            .iter()
            .filter(|t| tf.contains(&t.name))
            .cloned()
            .collect()
    } else {
        manifest.tasks.clone()
    };

    let tasks = tasks_raw
        .into_iter()
        .map(|mut t| {
            if let Some(lim) = opts.max_items_override {
                t.max_items = Some(lim);
            }
            t
        })
        .collect();
    Ok((models, tasks))
}

pub fn run_benchmark(
    manifest: &BenchmarkManifest,
    storage: &BenchmarkStorage,
    opts: &RunOptions,
) -> Result<OrchestratorOutcome, String> {
    let log = |msg: &str| {
        if !opts.quiet {
            eprintln!("[llamabench] {msg}");
        }
    };

    let (models, task_selections) = select_models_and_tasks(manifest, opts)?;
    let mut loaded_tasks: Vec<(TaskSelection, Vec<TaskItem>)> = Vec::new();
    let mut dataset_hashes = BTreeMap::new();
    for sel in task_selections {
        let (items, hash) = load_task_items(&sel)?;
        dataset_hashes.insert(sel.name.clone(), hash);
        loaded_tasks.push((sel, items));
    }

    let (active_run_id, resumed, warnings) = if opts.resume {
        let target = match &opts.run_id {
            Some(rid) => rid.clone(),
            None => storage
                .find_resumable_run(Some(&manifest.name))?
                .or(storage.find_resumable_run(None)?)
                .ok_or_else(|| "Aucun run existant à reprendre dans SQLite".to_string())?,
        };
        let warns = storage.verify_resume_compatibility(
            &target,
            manifest,
            &dataset_hashes,
            opts.force_resume,
        )?;
        let recovered = storage.recover_stale_model_runs(&target)?;
        if recovered > 0 {
            log(&format!(
                "Reprise {target}: {recovered} model_run(s) récupéré(s)."
            ));
        }
        storage.update_run_status(&target, RunStatus::Running)?;
        (target, true, warns)
    } else {
        let rid = storage.create_run(manifest, &describe_env(), opts.run_id.as_deref())?;
        (rid, false, Vec::new())
    };

    install_stop_signal_handlers();

    let mut models_completed = 0usize;
    let mut models_failed = 0usize;
    let mut items_executed = 0usize;
    let mut items_skipped = 0usize;

    for model in &models {
        if stop_requested() {
            break;
        }
        let already_done = if resumed {
            storage.get_completed_item_keys(&active_run_id, &model.id, opts.retry_errors)?
        } else {
            BTreeSet::new()
        };
        let pending_count: usize = loaded_tasks
            .iter()
            .flat_map(|(sel, items)| {
                items
                    .iter()
                    .filter(|it| !already_done.contains(&(sel.name.clone(), it.item_id.clone())))
            })
            .count();

        if pending_count == 0 && resumed {
            log(&format!(
                "[{}] déjà complet ({} items), ignoré.",
                model.id,
                already_done.len()
            ));
            models_completed += 1;
            items_skipped += already_done.len();
            continue;
        }

        items_skipped += already_done.len();
        storage.start_model_run(&active_run_id, model, &dataset_hashes)?;
        log(&format!(
            "[{}] démarrage ({}, {pending_count} items à évaluer)...",
            model.id,
            model.backend.as_str()
        ));

        if model.backend == BackendType::LlamaCli {
            let mut cli_runner = LlamaCliRunner::new(model.clone());
            let mut m_status = RunStatus::Completed;
            for (sel, items) in &loaded_tasks {
                if stop_requested() {
                    m_status = RunStatus::Interrupted;
                    break;
                }
                for item in items {
                    if stop_requested() {
                        m_status = RunStatus::Interrupted;
                        break;
                    }
                    if already_done.contains(&(sel.name.clone(), item.item_id.clone())) {
                        continue;
                    }
                    let ev = evaluate_task_item(
                        &sel.name,
                        &mut cli_runner,
                        item,
                        &model.sampling,
                        sel,
                        &model.runtime,
                        opts.use_native_logprobs,
                    );
                    storage.upsert_item_result(&active_run_id, &model.id, &ev)?;
                    items_executed += 1;
                }
            }
            storage.finish_model_run(
                &active_run_id,
                &model.id,
                m_status,
                None,
                &[],
                &crate::types::ResourceSnapshot::default(),
                0,
                "",
            )?;
            if m_status == RunStatus::Completed {
                models_completed += 1;
            }
            if m_status == RunStatus::Interrupted {
                break;
            }
            continue;
        }

        let mut runner = LlamaServerRunner::new(model.clone(), opts.poll_vram);
        let mut model_status = RunStatus::Completed;
        let mut model_error = String::new();

        if let Err(e) = runner.start() {
            model_status = RunStatus::Failed;
            model_error = e.clone();
            log(&format!("[{}] échec démarrage: {e}", model.id));
        } else {
            if model.runtime.warmup_requests > 0 && !stop_requested() {
                let warm = runner.warmup(Some(model.runtime.warmup_requests));
                log(&format!(
                    "[{}] warmup ({} req) exclu des métriques.",
                    model.id,
                    warm.len()
                ));
            }
            let mut restarts_left = model.runtime.max_server_restarts;
            'task_loop: for (sel, items) in &loaded_tasks {
                if stop_requested() {
                    model_status = RunStatus::Interrupted;
                    break;
                }
                for item in items {
                    if stop_requested() {
                        model_status = RunStatus::Interrupted;
                        break 'task_loop;
                    }
                    if already_done.contains(&(sel.name.clone(), item.item_id.clone())) {
                        continue;
                    }
                    let mut ev = evaluate_task_item(
                        &sel.name,
                        &mut runner,
                        item,
                        &model.sampling,
                        sel,
                        &model.runtime,
                        opts.use_native_logprobs,
                    );
                    if stop_requested() {
                        model_status = RunStatus::Interrupted;
                        break 'task_loop;
                    }
                    if (ev.error_category == ErrorCategory::ServerCrash
                        || (!runner.is_running() && ev.status != ItemStatus::Completed))
                        && restarts_left > 0
                    {
                        restarts_left -= 1;
                        log(&format!(
                            "[{}] crash serveur détecté sur {}, auto-restart...",
                            model.id, item.item_id
                        ));
                        match runner.restart() {
                            Ok(()) => {
                                ev = evaluate_task_item(
                                    &sel.name,
                                    &mut runner,
                                    item,
                                    &model.sampling,
                                    sel,
                                    &model.runtime,
                                    opts.use_native_logprobs,
                                );
                            }
                            Err(re) => {
                                model_error = format!("Échec auto-restart: {re}");
                                let fail_ev = make_error_result(
                                    &sel.name,
                                    &item.item_id,
                                    &item.prompt,
                                    &ev.expected,
                                    ErrorCategory::ServerCrash,
                                    &model_error,
                                );
                                storage.upsert_item_result(&active_run_id, &model.id, &fail_ev)?;
                                items_executed += 1;
                                model_status = RunStatus::Failed;
                                break 'task_loop;
                            }
                        }
                    }
                    storage.upsert_item_result(&active_run_id, &model.id, &ev)?;
                    items_executed += 1;
                }
            }
        }

        let snap = runner.stop();
        storage.finish_model_run(
            &active_run_id,
            &model.id,
            model_status,
            runner.startup_ms,
            &runner.warmup_ms,
            &snap,
            runner.restart_count,
            &model_error,
        )?;
        if model_status == RunStatus::Completed {
            models_completed += 1;
        } else if model_status == RunStatus::Failed {
            models_failed += 1;
        }
        if model_status == RunStatus::Interrupted {
            break;
        }
    }

    let final_status = if stop_requested() {
        log(&format!(
            "Exécution interrompue proprement. Reprendre avec: llamabench run <manifest> --db {} --resume --run-id {active_run_id}",
            storage.db_path.display()
        ));
        RunStatus::Interrupted
    } else if models_completed == 0 && models_failed > 0 {
        RunStatus::Failed
    } else {
        RunStatus::Completed
    };

    storage.update_run_status(&active_run_id, final_status)?;
    storage.checkpoint();

    Ok(OrchestratorOutcome {
        run_id: active_run_id,
        status: final_status,
        resumed,
        warnings,
        models_completed,
        models_failed,
        items_executed,
        items_skipped,
    })
}
