"""Orchestrateur séquentiel anti-contamination avec reprise incrémentale, auto-restart et gestion SIGINT/SIGTERM."""

from __future__ import annotations

import asyncio
import contextlib
import signal
import sys
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from llamabench.metrics import describe_env
from llamabench.runner import LlamaCliRunner, LlamaServerRunner, RunnerStartupError
from llamabench.storage import BenchmarkStorage, make_error_result
from llamabench.tasks import BaseTask, build_task
from llamabench.types import (
    BackendType,
    BenchmarkManifest,
    ErrorCategory,
    ItemStatus,
    ModelConfig,
    RunStatus,
    TaskItem,
    TaskSelection,
)


@dataclass(frozen=True, slots=True)
class OrchestratorOutcome:
    run_id: str
    status: RunStatus
    resumed: bool
    warnings: tuple[str, ...]
    models_completed: int
    models_failed: int
    items_executed: int
    items_skipped: int


def _install_signal_handlers(stop_event: asyncio.Event) -> list[tuple[int, Any]]:
    previous: list[tuple[int, Any]] = []
    loop = asyncio.get_running_loop()

    def _on_signal(sig: int) -> None:
        stop_event.set()
        del sig

    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            old = signal.getsignal(sig)
            previous.append((sig, old))
            loop.add_signal_handler(sig, _on_signal, sig)
        except (NotImplementedError, RuntimeError, ValueError):
            pass
    return previous


def _restore_signal_handlers(previous: list[tuple[int, Any]]) -> None:
    loop = asyncio.get_running_loop()
    for sig, old in previous:
        with contextlib.suppress(NotImplementedError, RuntimeError, ValueError):
            loop.remove_signal_handler(sig)
        with contextlib.suppress(OSError, ValueError):
            if old is not None:
                signal.signal(sig, old)


def _select_models_and_tasks(
    manifest: BenchmarkManifest,
    *,
    model_filter: set[str] | None,
    task_filter: set[str] | None,
    max_items_override: int | None,
) -> tuple[list[ModelConfig], list[TaskSelection]]:
    if model_filter is not None:
        available = {m.id for m in manifest.models}
        missing = model_filter - available
        if missing:
            raise ValueError(f"Modèle(s) inconnu(s): {sorted(missing)} (disponibles: {sorted(available)})")
        models = [m for m in manifest.models if m.id in model_filter]
    else:
        models = list(manifest.models)

    if task_filter is not None:
        available_t = {t.name for t in manifest.tasks}
        missing_t = task_filter - available_t
        if missing_t:
            raise ValueError(f"Tâche(s) inconnue(s): {sorted(missing_t)} (disponibles: {sorted(available_t)})")
        raw_tasks = [t for t in manifest.tasks if t.name in task_filter]
    else:
        raw_tasks = list(manifest.tasks)

    tasks: list[TaskSelection] = []
    for t in raw_tasks:
        if max_items_override is not None:
            tasks.append(
                TaskSelection(
                    name=t.name,
                    dataset_path=t.dataset_path,
                    max_items=max_items_override,
                    strict_format=t.strict_format,
                )
            )
        else:
            tasks.append(t)
    return models, tasks


def _configure_task_for_model(task_obj: BaseTask, model: ModelConfig) -> BaseTask:
    from llamabench.tasks.code_gen import CodeGenTask
    from llamabench.tasks.perplexity import PerplexityTask

    if isinstance(task_obj, CodeGenTask):
        return CodeGenTask(
            timeout_s=model.runtime.code_timeout_s,
            memory_limit_mb=model.runtime.code_memory_limit_mb,
        )
    if isinstance(task_obj, PerplexityTask):
        return PerplexityTask(
            window_chars=model.runtime.perplexity_window,
            stride_chars=model.runtime.perplexity_stride,
            use_native_endpoint=task_obj.use_native_endpoint,
        )
    return task_obj


async def _eval_with_cancel(
    task_obj: BaseTask,
    runner: Any,
    item: TaskItem,
    *,
    model: ModelConfig,
    selection: TaskSelection,
    stop_event: asyncio.Event,
) -> Any:
    """Exécute evaluate_item tout en annulant immédiatement si SIGINT/SIGTERM survient."""
    eval_task = asyncio.create_task(
        task_obj.evaluate_item(runner, item, sampling=model.sampling, selection=selection)
    )
    stop_task = asyncio.create_task(stop_event.wait())
    try:
        done, pending = await asyncio.wait({eval_task, stop_task}, return_when=asyncio.FIRST_COMPLETED)
        if stop_task in done and eval_task in pending:
            eval_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await eval_task
            raise asyncio.CancelledError("Interrompu par signal")
        return eval_task.result()
    finally:
        if not stop_task.done():
            stop_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await stop_task
        if not eval_task.done():
            eval_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await eval_task


async def run_benchmark(
    manifest: BenchmarkManifest,
    storage: BenchmarkStorage,
    *,
    resume: bool = False,
    run_id: str | None = None,
    retry_errors: bool = False,
    force_resume: bool = False,
    model_filter: set[str] | None = None,
    task_filter: set[str] | None = None,
    max_items_override: int | None = None,
    poll_vram: bool = True,
    progress_cb: Callable[[str], None] | None = None,
) -> OrchestratorOutcome:
    """Exécute la campagne modèle par modèle de façon séquentielle et résiliente."""

    def _log(msg: str) -> None:
        if progress_cb is not None:
            progress_cb(msg)

    models, task_selections = _select_models_and_tasks(
        manifest,
        model_filter=model_filter,
        task_filter=task_filter,
        max_items_override=max_items_override,
    )

    loaded_tasks: list[tuple[TaskSelection, BaseTask, list[TaskItem], str]] = []
    dataset_hashes: dict[str, str] = {}
    for sel in task_selections:
        task_obj = build_task(sel.name)
        items, ds_hash = task_obj.load_items(sel)
        loaded_tasks.append((sel, task_obj, items, ds_hash))
        dataset_hashes[sel.name] = ds_hash

    resumed = False
    warnings: list[str] = []
    if resume:
        target_rid = run_id
        if target_rid is None:
            found = storage.find_resumable_run(name=manifest.name)
            if found is None:
                found = storage.find_resumable_run(name=None)
            if found is None:
                raise ValueError("Aucun run existant à reprendre dans la base SQLite.")
            target_rid = str(found["run_id"])
        warnings = storage.verify_resume_compatibility(
            target_rid, manifest, dataset_hashes=dataset_hashes, force=force_resume
        )
        recovered = storage.recover_stale_model_runs(target_rid)
        if recovered:
            _log(f"Reprise {target_rid}: {recovered} model_run(s) récupéré(s) après arrêt brutal.")
        storage.update_run_status(target_rid, RunStatus.RUNNING)
        active_run_id = target_rid
        resumed = True
    else:
        active_run_id = storage.create_run(manifest, env_info=describe_env(), run_id=run_id)

    stop_event = asyncio.Event()
    prev_handlers = _install_signal_handlers(stop_event)

    models_completed = 0
    models_failed = 0
    items_executed = 0
    items_skipped = 0

    try:
        for model in models:
            if stop_event.is_set():
                break
            already_done = (
                storage.get_completed_item_keys(active_run_id, model.id, retry_errors=retry_errors)
                if resumed
                else set()
            )
            pending_count = sum(
                1
                for sel, _task, items, _h in loaded_tasks
                for it in items
                if (sel.name, it.item_id) not in already_done
            )
            if pending_count == 0 and resumed:
                _log(f"[{model.id}] déjà complet ({len(already_done)} items), ignoré.")
                models_completed += 1
                items_skipped += len(already_done)
                continue

            items_skipped += len(already_done)
            storage.start_model_run(active_run_id, model, dataset_hashes=dataset_hashes)
            _log(f"[{model.id}] démarrage ({model.backend.value}, {pending_count} items à évaluer)...")

            if model.backend == BackendType.LLAMA_CLI:
                cli_runner = LlamaCliRunner(model)
                model_err = ""
                try:
                    for sel, base_task, items, _h in loaded_tasks:
                        task_obj = _configure_task_for_model(base_task, model)
                        for item in items:
                            if stop_event.is_set():
                                break
                            if (sel.name, item.item_id) in already_done:
                                continue
                            try:
                                ev = await _eval_with_cancel(
                                    task_obj, cli_runner, item, model=model, selection=sel, stop_event=stop_event
                                )
                            except asyncio.CancelledError:
                                break
                            storage.upsert_item_result(active_run_id, model.id, ev)
                            items_executed += 1
                    st = RunStatus.INTERRUPTED if stop_event.is_set() else RunStatus.COMPLETED
                except Exception as exc:
                    st = RunStatus.FAILED
                    model_err = str(exc)
                storage.finish_model_run(active_run_id, model.id, st, error_message=model_err)
                if st == RunStatus.COMPLETED:
                    models_completed += 1
                elif st == RunStatus.FAILED:
                    models_failed += 1
                continue

            runner = LlamaServerRunner(model, poll_vram=poll_vram)
            model_status = RunStatus.COMPLETED
            model_error = ""
            try:
                await runner.start()
                if model.runtime.warmup_requests > 0 and not stop_event.is_set():
                    warm = await runner.warmup(count=model.runtime.warmup_requests)
                    _log(f"[{model.id}] warmup ({len(warm)} req) exclu des métriques.")

                restarts_left = model.runtime.max_server_restarts
                for sel, base_task, items, _h in loaded_tasks:
                    if stop_event.is_set():
                        model_status = RunStatus.INTERRUPTED
                        break
                    task_obj = _configure_task_for_model(base_task, model)
                    for item in items:
                        if stop_event.is_set():
                            model_status = RunStatus.INTERRUPTED
                            break
                        if (sel.name, item.item_id) in already_done:
                            continue
                        try:
                            ev = await _eval_with_cancel(
                                task_obj, runner, item, model=model, selection=sel, stop_event=stop_event
                            )
                        except asyncio.CancelledError:
                            model_status = RunStatus.INTERRUPTED
                            break
                        except Exception as exc:
                            ev = make_error_result(
                                sel.name,
                                item.item_id,
                                item.prompt,
                                str(item.expected or ""),
                                ErrorCategory.INTERNAL,
                                f"Erreur interne évaluateur: {exc}",
                            )

                        # Si le serveur a crashé en plein run et qu'il reste un budget de redémarrage, relancer proprement.
                        if (
                            ev.error_category == ErrorCategory.SERVER_CRASH
                            or (not runner.is_running and ev.status != ItemStatus.COMPLETED)
                        ) and restarts_left > 0 and not stop_event.is_set():
                            restarts_left -= 1
                            _log(f"[{model.id}] crash serveur détecté sur {item.item_id}, auto-restart...")
                            try:
                                await runner.restart()
                                ev = await _eval_with_cancel(
                                    task_obj, runner, item, model=model, selection=sel, stop_event=stop_event
                                )
                            except asyncio.CancelledError:
                                model_status = RunStatus.INTERRUPTED
                                break
                            except RunnerStartupError as r_exc:
                                model_error = f"Échec auto-restart: {r_exc}"
                                storage.upsert_item_result(active_run_id, model.id, ev)
                                items_executed += 1
                                model_status = RunStatus.FAILED
                                break

                        storage.upsert_item_result(active_run_id, model.id, ev)
                        items_executed += 1
                    if model_status == RunStatus.FAILED:
                        break
            except RunnerStartupError as exc:
                model_status = RunStatus.FAILED
                model_error = str(exc)
                _log(f"[{model.id}] échec démarrage: {exc}")
            except asyncio.CancelledError:
                model_status = RunStatus.INTERRUPTED
                model_error = "Annulé par signal"
            finally:
                snap = await runner.stop()
                storage.finish_model_run(
                    active_run_id,
                    model.id,
                    model_status,
                    startup_ms=runner.startup_ms,
                    warmup_ms=runner.warmup_ms,
                    resources=snap,
                    restart_count=runner.restart_count,
                    error_message=model_error,
                )

            if model_status == RunStatus.COMPLETED:
                models_completed += 1
            elif model_status == RunStatus.FAILED:
                models_failed += 1
            if model_status == RunStatus.INTERRUPTED:
                break

        if stop_event.is_set():
            final_status = RunStatus.INTERRUPTED
            _log(
                f"Exécution interrompue proprement. Reprendre avec: "
                f"python3 -m llamabench run <manifest> --db {storage.db_path} --resume --run-id {active_run_id}"
            )
        elif models_completed == 0 and models_failed > 0:
            final_status = RunStatus.FAILED
        else:
            final_status = RunStatus.COMPLETED
        storage.update_run_status(active_run_id, final_status)
        storage.checkpoint()
        return OrchestratorOutcome(
            run_id=active_run_id,
            status=final_status,
            resumed=resumed,
            warnings=tuple(warnings),
            models_completed=models_completed,
            models_failed=models_failed,
            items_executed=items_executed,
            items_skipped=items_skipped,
        )
    except BaseException:
        storage.update_run_status(active_run_id, RunStatus.INTERRUPTED)
        storage.checkpoint()
        raise
    finally:
        _restore_signal_handlers(prev_handlers)


def default_progress_printer(line: str) -> None:
    sys.stderr.write(f"[llamabench] {line}\n")
    sys.stderr.flush()
