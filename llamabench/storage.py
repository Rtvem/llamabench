"""Persistance SQLite incrémentale (WAL + BEGIN IMMEDIATE + retry jitter + reprise après crash)."""

from __future__ import annotations

import json
import os
import random
import sqlite3
import threading
import time
import uuid
from collections.abc import Callable
from pathlib import Path
from typing import Any, TypeVar

from llamabench.metrics import compute_distribution_stats
from llamabench.tasks.scoring import compute_composite_score, summarize_task_rows
from llamabench.types import (
    BenchmarkManifest,
    ErrorCategory,
    EvaluationResult,
    ItemStatus,
    ModelConfig,
    ResourceSnapshot,
    RunStatus,
    sanitize_json_value,
)

T = TypeVar("T")

SCHEMA_VERSION = 1

_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS schema_migrations (
    version INTEGER PRIMARY KEY,
    applied_at REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS runs (
    run_id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    config_fingerprint TEXT NOT NULL,
    manifest_json TEXT NOT NULL,
    env_json TEXT NOT NULL,
    status TEXT NOT NULL,
    created_at REAL NOT NULL,
    updated_at REAL NOT NULL,
    finished_at REAL
);

CREATE TABLE IF NOT EXISTS model_runs (
    run_id TEXT NOT NULL,
    model_id TEXT NOT NULL,
    model_config_json TEXT NOT NULL,
    model_fingerprint TEXT NOT NULL,
    dataset_hashes_json TEXT NOT NULL,
    status TEXT NOT NULL,
    worker_pid INTEGER,
    startup_ms REAL,
    warmup_ms_json TEXT NOT NULL DEFAULT '[]',
    peak_ram_mb REAL,
    peak_vram_mb REAL,
    ram_source TEXT NOT NULL DEFAULT 'unavailable',
    vram_source TEXT NOT NULL DEFAULT 'unavailable',
    restart_count INTEGER NOT NULL DEFAULT 0,
    error_message TEXT NOT NULL DEFAULT '',
    started_at REAL NOT NULL,
    updated_at REAL NOT NULL,
    finished_at REAL,
    PRIMARY KEY (run_id, model_id),
    FOREIGN KEY (run_id) REFERENCES runs(run_id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS item_results (
    run_id TEXT NOT NULL,
    model_id TEXT NOT NULL,
    task_name TEXT NOT NULL,
    item_id TEXT NOT NULL,
    prompt TEXT NOT NULL,
    expected TEXT NOT NULL,
    output TEXT NOT NULL,
    passed INTEGER NOT NULL,
    score REAL NOT NULL,
    status TEXT NOT NULL,
    error_category TEXT NOT NULL,
    error_message TEXT NOT NULL,
    ttft_ms REAL,
    total_ms REAL,
    prompt_eval_ms REAL,
    generation_ms REAL,
    prompt_tokens INTEGER NOT NULL DEFAULT 0,
    completion_tokens INTEGER NOT NULL DEFAULT 0,
    prompt_tok_s REAL,
    gen_tok_s REAL,
    itl_json TEXT NOT NULL DEFAULT '[]',
    timing_source TEXT NOT NULL DEFAULT 'client_monotonic',
    diagnostics_json TEXT NOT NULL DEFAULT '{}',
    attempt INTEGER NOT NULL DEFAULT 1,
    created_at REAL NOT NULL,
    updated_at REAL NOT NULL,
    PRIMARY KEY (run_id, model_id, task_name, item_id),
    FOREIGN KEY (run_id, model_id) REFERENCES model_runs(run_id, model_id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_item_results_run_task ON item_results(run_id, task_name, item_id);
CREATE INDEX IF NOT EXISTS idx_item_results_status ON item_results(run_id, model_id, status);
"""


class StorageError(RuntimeError):
    """Erreur de persistance ou de cohérence de reprise SQLite."""


class ResumeDriftError(StorageError):
    """Levée lorsque la configuration ou les datasets divergent lors d'un ``--resume``."""


def _model_fingerprint(model: ModelConfig) -> str:
    import hashlib

    raw = json.dumps(model.to_dict(), sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _safe_text(text: str, *, max_chars: int = 100_000) -> str:
    cleaned = text.encode("utf-8", errors="replace").decode("utf-8", errors="replace")
    if len(cleaned) > max_chars:
        return cleaned[:max_chars] + "\n...[TRONQUÉ]"
    return cleaned


class BenchmarkStorage:
    """Gestionnaire SQLite thread-safe et multi-processus pour runs incrémentaux."""

    def __init__(self, db_path: str | Path, *, busy_timeout_ms: int = 15_000) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._busy_timeout_ms = busy_timeout_ms
        self._write_lock = threading.RLock()
        self._conn = sqlite3.connect(
            str(self.db_path),
            timeout=busy_timeout_ms / 1000.0,
            isolation_level=None,  # Autocommit explicite + BEGIN IMMEDIATE pour zéro race condition.
            check_same_thread=False,
        )
        self._conn.row_factory = sqlite3.Row
        self._configure_connection()
        self._init_schema()

    def _configure_connection(self) -> None:
        cur = self._conn.cursor()
        try:
            cur.execute(f"PRAGMA busy_timeout = {int(self._busy_timeout_ms)}")
            cur.execute("PRAGMA foreign_keys = ON")
            cur.execute("PRAGMA synchronous = NORMAL")
            # WAL peut retourner busy sous forte contention initiale -> retry borné.
            for attempt in range(10):
                try:
                    cur.execute("PRAGMA journal_mode = WAL")
                    break
                except sqlite3.OperationalError as exc:
                    if "locked" in str(exc).lower() or "busy" in str(exc).lower():
                        time.sleep(0.02 * (attempt + 1) + random.uniform(0, 0.02))
                        continue
                    raise
        finally:
            cur.close()

    def _run_write_tx(self, fn: Callable[[sqlite3.Cursor], T]) -> T:
        """Exécute une transaction d'écriture atomique ``BEGIN IMMEDIATE`` avec retry backoff jitter."""
        with self._write_lock:
            last_exc: sqlite3.OperationalError | None = None
            for attempt in range(12):
                cur = self._conn.cursor()
                try:
                    cur.execute("BEGIN IMMEDIATE")
                    result = fn(cur)
                    cur.execute("COMMIT")
                    return result
                except sqlite3.OperationalError as exc:
                    msg = str(exc).lower()
                    if cur.connection.in_transaction:
                        cur.execute("ROLLBACK")
                    if "locked" in msg or "busy" in msg:
                        last_exc = exc
                        delay = min(0.5, 0.015 * (1.6**attempt)) + random.uniform(0.0, 0.02)
                        time.sleep(delay)
                        continue
                    raise
                except Exception:
                    if cur.connection.in_transaction:
                        cur.execute("ROLLBACK")
                    raise
                finally:
                    cur.close()
            raise StorageError(f"Contention SQLite persistante après 12 tentatives: {last_exc}")

    def _init_schema(self) -> None:
        def _apply(cur: sqlite3.Cursor) -> None:
            for statement in _SCHEMA_SQL.strip().split(";"):
                stmt = statement.strip()
                if stmt:
                    cur.execute(stmt)
            row = cur.execute("SELECT version FROM schema_migrations WHERE version = ?", (SCHEMA_VERSION,)).fetchone()
            if row is None:
                cur.execute(
                    "INSERT INTO schema_migrations (version, applied_at) VALUES (?, ?)",
                    (SCHEMA_VERSION, time.time()),
                )

        self._run_write_tx(_apply)

    def integrity_check(self) -> str:
        cur = self._conn.execute("PRAGMA integrity_check")
        try:
            row = cur.fetchone()
            return str(row[0]) if row is not None else "unknown"
        finally:
            cur.close()

    def checkpoint(self) -> None:
        """Force un checkpoint WAL propre (PASSIVE ou TRUNCATE si possible)."""
        with self._write_lock:
            try:
                cur = self._conn.execute("PRAGMA wal_checkpoint(PASSIVE)")
                cur.close()
            except sqlite3.OperationalError:
                pass

    def close(self) -> None:
        self.checkpoint()
        with self._write_lock:
            self._conn.close()

    def __enter__(self) -> BenchmarkStorage:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def create_run(
        self,
        manifest: BenchmarkManifest,
        *,
        env_info: dict[str, Any] | None = None,
        run_id: str | None = None,
    ) -> str:
        rid = run_id or uuid.uuid4().hex[:16]
        now = time.time()
        manifest_json = json.dumps(sanitize_json_value(manifest.to_dict()), ensure_ascii=False, allow_nan=False)
        env_json = json.dumps(sanitize_json_value(env_info or {}), ensure_ascii=False, allow_nan=False)

        def _insert(cur: sqlite3.Cursor) -> None:
            cur.execute(
                """
                INSERT INTO runs (run_id, name, config_fingerprint, manifest_json, env_json, status, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (rid, manifest.name, manifest.config_fingerprint, manifest_json, env_json, RunStatus.RUNNING.value, now, now),
            )

        self._run_write_tx(_insert)
        return rid

    def update_run_status(self, run_id: str, status: RunStatus) -> None:
        now = time.time()
        finished_at = now if status in (RunStatus.COMPLETED, RunStatus.FAILED) else None

        def _upd(cur: sqlite3.Cursor) -> None:
            cur.execute(
                "UPDATE runs SET status = ?, updated_at = ?, finished_at = COALESCE(?, finished_at) WHERE run_id = ?",
                (status.value, now, finished_at, run_id),
            )

        self._run_write_tx(_upd)

    def find_resumable_run(self, *, name: str | None = None) -> dict[str, Any] | None:
        query = "SELECT * FROM runs"
        params: tuple[Any, ...] = ()
        if name is not None:
            query += " WHERE name = ?"
            params = (name,)
        query += " ORDER BY created_at DESC LIMIT 1"
        row = self._conn.execute(query, params).fetchone()
        return dict(row) if row is not None else None

    def get_run(self, run_id: str) -> dict[str, Any] | None:
        row = self._conn.execute("SELECT * FROM runs WHERE run_id = ?", (run_id,)).fetchone()
        return dict(row) if row is not None else None

    def get_latest_run_id(self) -> str | None:
        row = self._conn.execute("SELECT run_id FROM runs ORDER BY created_at DESC LIMIT 1").fetchone()
        return str(row["run_id"]) if row is not None else None

    def list_runs(self, limit: int = 20) -> list[dict[str, Any]]:
        rows = self._conn.execute(
            "SELECT run_id, name, status, config_fingerprint, created_at, updated_at, finished_at FROM runs ORDER BY created_at DESC LIMIT ?",
            (limit,),
        ).fetchall()
        return [dict(r) for r in rows]

    def verify_resume_compatibility(
        self,
        run_id: str,
        manifest: BenchmarkManifest,
        *,
        dataset_hashes: dict[str, str],
        force: bool = False,
    ) -> list[str]:
        """Vérifie qu'un ``--resume`` ne mélange pas des configs ou datasets divergents."""
        warnings: list[str] = []
        run_row = self.get_run(run_id)
        if run_row is None:
            raise StorageError(f"Run introuvable pour reprise: {run_id}")

        if run_row["config_fingerprint"] != manifest.config_fingerprint:
            msg = f"Drift de manifeste détecté (DB={run_row['config_fingerprint'][:12]} != actuel={manifest.config_fingerprint[:12]})"
            if not force:
                raise ResumeDriftError(msg + ". Utilisez --force-resume pour forcer.")
            warnings.append(msg)

        for model in manifest.models:
            mrow = self._conn.execute(
                "SELECT model_fingerprint, dataset_hashes_json FROM model_runs WHERE run_id = ? AND model_id = ?",
                (run_id, model.id),
            ).fetchone()
            if mrow is None:
                continue
            cur_mfp = _model_fingerprint(model)
            if str(mrow["model_fingerprint"]) != cur_mfp:
                msg = f"Drift de config sur le modèle {model.id!r}"
                if not force:
                    raise ResumeDriftError(msg + ". Utilisez --force-resume pour forcer.")
                warnings.append(msg)
            old_ds = json.loads(str(mrow["dataset_hashes_json"]))
            for task_name, h in dataset_hashes.items():
                if task_name in old_ds and old_ds[task_name] != h:
                    msg = f"Drift de dataset sur {task_name!r} pour modèle {model.id!r}"
                    if not force:
                        raise ResumeDriftError(msg + ". Utilisez --force-resume pour forcer.")
                    warnings.append(msg)
        return warnings

    def recover_stale_model_runs(self, run_id: str) -> int:
        """Marque ``interrupted`` tout ``model_run`` bloqué en ``running`` après un crash brutal."""
        now = time.time()

        def _fix(cur: sqlite3.Cursor) -> int:
            cur.execute(
                """
                UPDATE model_runs
                SET status = ?, updated_at = ?, error_message = CASE
                    WHEN error_message = '' THEN 'Récupéré après arrêt brutal'
                    ELSE error_message
                END
                WHERE run_id = ? AND status = ?
                """,
                (RunStatus.INTERRUPTED.value, now, run_id, RunStatus.RUNNING.value),
            )
            return int(cur.rowcount)

        return self._run_write_tx(_fix)

    def start_model_run(
        self,
        run_id: str,
        model: ModelConfig,
        *,
        dataset_hashes: dict[str, str],
    ) -> None:
        now = time.time()
        m_json = json.dumps(sanitize_json_value(model.to_dict()), ensure_ascii=False, allow_nan=False)
        m_fp = _model_fingerprint(model)
        ds_json = json.dumps(dataset_hashes, sort_keys=True, ensure_ascii=True)

        def _upsert(cur: sqlite3.Cursor) -> None:
            cur.execute(
                """
                INSERT INTO model_runs (
                    run_id, model_id, model_config_json, model_fingerprint, dataset_hashes_json,
                    status, worker_pid, started_at, updated_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(run_id, model_id) DO UPDATE SET
                    status = excluded.status,
                    worker_pid = excluded.worker_pid,
                    updated_at = excluded.updated_at,
                    error_message = ''
                """,
                (run_id, model.id, m_json, m_fp, ds_json, RunStatus.RUNNING.value, os.getpid(), now, now),
            )

        self._run_write_tx(_upsert)

    def finish_model_run(
        self,
        run_id: str,
        model_id: str,
        status: RunStatus,
        *,
        startup_ms: float | None = None,
        warmup_ms: list[float] | None = None,
        resources: ResourceSnapshot | None = None,
        restart_count: int = 0,
        error_message: str = "",
    ) -> None:
        now = time.time()
        res = resources or ResourceSnapshot()
        warm_json = json.dumps(sanitize_json_value(warmup_ms or []), allow_nan=False)
        fin = now if status in (RunStatus.COMPLETED, RunStatus.FAILED, RunStatus.INTERRUPTED) else None

        def _upd(cur: sqlite3.Cursor) -> None:
            cur.execute(
                """
                UPDATE model_runs SET
                    status = ?,
                    startup_ms = COALESCE(?, startup_ms),
                    warmup_ms_json = CASE WHEN ? != '[]' THEN ? ELSE warmup_ms_json END,
                    peak_ram_mb = COALESCE(?, peak_ram_mb),
                    peak_vram_mb = COALESCE(?, peak_vram_mb),
                    ram_source = CASE WHEN ? != 'unavailable' THEN ? ELSE ram_source END,
                    vram_source = CASE WHEN ? != 'unavailable' THEN ? ELSE vram_source END,
                    restart_count = MAX(restart_count, ?),
                    error_message = ?,
                    updated_at = ?,
                    finished_at = COALESCE(?, finished_at)
                WHERE run_id = ? AND model_id = ?
                """,
                (
                    status.value,
                    startup_ms,
                    warm_json,
                    warm_json,
                    res.peak_ram_mb,
                    res.peak_vram_mb,
                    res.ram_source,
                    res.ram_source,
                    res.vram_source,
                    res.vram_source,
                    int(restart_count),
                    _safe_text(error_message, max_chars=4000),
                    now,
                    fin,
                    run_id,
                    model_id,
                ),
            )

        self._run_write_tx(_upd)

    def upsert_item_result(self, run_id: str, model_id: str, result: EvaluationResult) -> None:
        """Persiste atomiquement le résultat d'un item avec incrément ``attempt`` sur ré-exécution."""
        now = time.time()
        t = result.timings
        itl_json = json.dumps(sanitize_json_value(list(t.inter_token_latencies_ms)), allow_nan=False)
        diag_json = json.dumps(sanitize_json_value(result.diagnostics), ensure_ascii=False, allow_nan=False)

        def _upsert(cur: sqlite3.Cursor) -> None:
            cur.execute(
                """
                INSERT INTO item_results (
                    run_id, model_id, task_name, item_id, prompt, expected, output,
                    passed, score, status, error_category, error_message,
                    ttft_ms, total_ms, prompt_eval_ms, generation_ms,
                    prompt_tokens, completion_tokens, prompt_tok_s, gen_tok_s,
                    itl_json, timing_source, diagnostics_json, attempt, created_at, updated_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 1, ?, ?)
                ON CONFLICT(run_id, model_id, task_name, item_id) DO UPDATE SET
                    output = excluded.output,
                    passed = excluded.passed,
                    score = excluded.score,
                    status = excluded.status,
                    error_category = excluded.error_category,
                    error_message = excluded.error_message,
                    ttft_ms = excluded.ttft_ms,
                    total_ms = excluded.total_ms,
                    prompt_eval_ms = excluded.prompt_eval_ms,
                    generation_ms = excluded.generation_ms,
                    prompt_tokens = excluded.prompt_tokens,
                    completion_tokens = excluded.completion_tokens,
                    prompt_tok_s = excluded.prompt_tok_s,
                    gen_tok_s = excluded.gen_tok_s,
                    itl_json = excluded.itl_json,
                    timing_source = excluded.timing_source,
                    diagnostics_json = excluded.diagnostics_json,
                    attempt = item_results.attempt + 1,
                    updated_at = excluded.updated_at
                """,
                (
                    run_id,
                    model_id,
                    result.task_name,
                    result.item_id,
                    _safe_text(result.prompt),
                    _safe_text(result.expected),
                    _safe_text(result.output),
                    1 if result.passed else 0,
                    float(result.score),
                    result.status.value,
                    result.error_category.value,
                    _safe_text(result.error_message, max_chars=4000),
                    t.ttft_ms,
                    t.total_ms,
                    t.prompt_eval_ms,
                    t.generation_ms,
                    int(t.prompt_tokens),
                    int(t.completion_tokens),
                    t.prompt_tok_s,
                    t.gen_tok_s,
                    itl_json,
                    t.timing_source,
                    diag_json,
                    now,
                    now,
                ),
            )

        self._run_write_tx(_upsert)

    def get_completed_item_keys(
        self,
        run_id: str,
        model_id: str,
        *,
        retry_errors: bool = False,
    ) -> set[tuple[str, str]]:
        """Retourne l'ensemble ``(task_name, item_id)`` à ne pas relancer lors d'une reprise."""
        if retry_errors:
            rows = self._conn.execute(
                "SELECT task_name, item_id FROM item_results WHERE run_id = ? AND model_id = ? AND status = ?",
                (run_id, model_id, ItemStatus.COMPLETED.value),
            ).fetchall()
        else:
            rows = self._conn.execute(
                "SELECT task_name, item_id FROM item_results WHERE run_id = ? AND model_id = ?",
                (run_id, model_id),
            ).fetchall()
        return {(str(r["task_name"]), str(r["item_id"])) for r in rows}

    def get_item_rows(self, run_id: str, *, model_id: str | None = None) -> list[dict[str, Any]]:
        if model_id is not None:
            rows = self._conn.execute(
                "SELECT * FROM item_results WHERE run_id = ? AND model_id = ? ORDER BY task_name, item_id",
                (run_id, model_id),
            ).fetchall()
        else:
            rows = self._conn.execute(
                "SELECT * FROM item_results WHERE run_id = ? ORDER BY model_id, task_name, item_id",
                (run_id,),
            ).fetchall()
        out: list[dict[str, Any]] = []
        for r in rows:
            d = dict(r)
            try:
                d["diagnostics"] = json.loads(str(d["diagnostics_json"]))
            except json.JSONDecodeError:
                d["diagnostics"] = {}
            try:
                d["itl_ms"] = json.loads(str(d["itl_json"]))
            except json.JSONDecodeError:
                d["itl_ms"] = []
            d["passed"] = bool(d["passed"])
            out.append(d)
        return out

    def get_model_runs(self, run_id: str) -> list[dict[str, Any]]:
        rows = self._conn.execute(
            "SELECT * FROM model_runs WHERE run_id = ? ORDER BY started_at ASC, model_id ASC",
            (run_id,),
        ).fetchall()
        out: list[dict[str, Any]] = []
        for r in rows:
            d = dict(r)
            d["model_config"] = json.loads(str(d["model_config_json"]))
            d["warmup_ms"] = json.loads(str(d["warmup_ms_json"]))
            out.append(d)
        return out

    def build_run_analytics(self, run_id: str) -> dict[str, Any]:
        """Construit la synthèse analytique complète d'un run pour le rapport HTML et le CLI."""
        run_row = self.get_run(run_id)
        if run_row is None:
            raise StorageError(f"Run introuvable: {run_id}")
        manifest = json.loads(str(run_row["manifest_json"]))
        env_info = json.loads(str(run_row["env_json"]))
        model_runs = self.get_model_runs(run_id)
        all_items = self.get_item_rows(run_id)

        items_by_model: dict[str, list[dict[str, Any]]] = {}
        tasks_seen: list[str] = []
        for row in all_items:
            items_by_model.setdefault(str(row["model_id"]), []).append(row)
            tname = str(row["task_name"])
            if tname not in tasks_seen:
                tasks_seen.append(tname)

        models_summary: list[dict[str, Any]] = []
        for mr in model_runs:
            mid = str(mr["model_id"])
            m_items = items_by_model.get(mid, [])
            m_cfg = mr["model_config"]
            by_task: dict[str, list[dict[str, Any]]] = {}
            for it in m_items:
                by_task.setdefault(str(it["task_name"]), []).append(it)
            task_summaries = {t: summarize_task_rows(t, by_task.get(t, [])) for t in tasks_seen}
            composite = compute_composite_score(task_summaries)

            ttft_vals = [it["ttft_ms"] for it in m_items if it.get("status") == "completed"]
            total_vals = [it["total_ms"] for it in m_items if it.get("status") == "completed"]
            gen_tps_vals = [it["gen_tok_s"] for it in m_items if it.get("status") == "completed" and it.get("gen_tok_s") is not None]
            prompt_tps_vals = [it["prompt_tok_s"] for it in m_items if it.get("status") == "completed" and it.get("prompt_tok_s") is not None]

            total_count = len(m_items)
            completed_count = sum(1 for it in m_items if it.get("status") == "completed")
            error_count = sum(1 for it in m_items if it.get("status") in ("error", "timeout", "truncated"))
            passed_count = sum(1 for it in m_items if it.get("passed"))

            models_summary.append(
                {
                    "model_id": mid,
                    "quantization": m_cfg.get("quantization", "unknown"),
                    "model_path": m_cfg.get("model_path", ""),
                    "loras": m_cfg.get("loras", []),
                    "backend": m_cfg.get("backend", "mock"),
                    "status": mr["status"],
                    "startup_ms": mr["startup_ms"],
                    "warmup_ms": mr["warmup_ms"],
                    "peak_ram_mb": mr["peak_ram_mb"],
                    "peak_vram_mb": mr["peak_vram_mb"],
                    "ram_source": mr["ram_source"],
                    "vram_source": mr["vram_source"],
                    "restart_count": mr["restart_count"],
                    "error_message": mr["error_message"],
                    "total_items": total_count,
                    "completed_items": completed_count,
                    "passed_items": passed_count,
                    "error_items": error_count,
                    "composite_score": composite,
                    "ttft_stats": compute_distribution_stats(ttft_vals).to_dict(),
                    "latency_stats": compute_distribution_stats(total_vals).to_dict(),
                    "gen_tok_s_stats": compute_distribution_stats(gen_tps_vals).to_dict(),
                    "prompt_tok_s_stats": compute_distribution_stats(prompt_tps_vals).to_dict(),
                    "ttft_samples": [float(v) for v in ttft_vals if v is not None],
                    "latency_samples": [float(v) for v in total_vals if v is not None],
                    "tasks": {
                        t: {
                            "total_items": ts.total_items,
                            "completed_items": ts.completed_items,
                            "passed_items": ts.passed_items,
                            "error_items": ts.error_items,
                            "timeout_items": ts.timeout_items,
                            "truncated_items": ts.truncated_items,
                            "mean_score": ts.mean_score,
                            "pass_rate": ts.pass_rate,
                            "mean_perplexity": ts.mean_perplexity,
                        }
                        for t, ts in task_summaries.items()
                    },
                }
            )

        # Questions où au moins un modèle a échoué ou divergé.
        grouped_items: dict[tuple[str, str], dict[str, dict[str, Any]]] = {}
        for it in all_items:
            key = (str(it["task_name"]), str(it["item_id"]))
            grouped_items.setdefault(key, {})[str(it["model_id"])] = it
        failed_questions: list[dict[str, Any]] = []
        for (tname, iid), per_model in sorted(grouped_items.items()):
            any_fail = any(not m["passed"] or m["status"] != "completed" for m in per_model.values())
            if not any_fail:
                continue
            sample = next(iter(per_model.values()))
            failed_questions.append(
                {
                    "task_name": tname,
                    "item_id": iid,
                    "prompt": sample["prompt"],
                    "expected": sample["expected"],
                    "models": {
                        mid: {
                            "output": m["output"],
                            "passed": m["passed"],
                            "score": m["score"],
                            "status": m["status"],
                            "error_category": m["error_category"],
                            "error_message": m["error_message"],
                            "ttft_ms": m["ttft_ms"],
                            "total_ms": m["total_ms"],
                            "diagnostics": m["diagnostics"],
                        }
                        for mid, m in per_model.items()
                    },
                }
            )

        return {
            "run": {
                "run_id": run_row["run_id"],
                "name": run_row["name"],
                "status": run_row["status"],
                "config_fingerprint": run_row["config_fingerprint"],
                "created_at": run_row["created_at"],
                "updated_at": run_row["updated_at"],
                "finished_at": run_row["finished_at"],
            },
            "manifest": manifest,
            "env": env_info,
            "tasks": tasks_seen,
            "models": models_summary,
            "failed_questions": failed_questions,
            "total_records": len(all_items),
        }

    def count_items(self, run_id: str) -> int:
        row = self._conn.execute("SELECT COUNT(*) FROM item_results WHERE run_id = ?", (run_id,)).fetchone()
        return int(row[0]) if row is not None else 0

    def delete_error_items(self, run_id: str, model_id: str) -> int:
        def _del(cur: sqlite3.Cursor) -> int:
            cur.execute(
                "DELETE FROM item_results WHERE run_id = ? AND model_id = ? AND status != ?",
                (run_id, model_id, ItemStatus.COMPLETED.value),
            )
            return int(cur.rowcount)

        return self._run_write_tx(_del)


def make_error_result(
    task_name: str,
    item_id: str,
    prompt: str,
    expected: str,
    category: ErrorCategory,
    message: str,
    *,
    status: ItemStatus = ItemStatus.ERROR,
) -> EvaluationResult:
    """Helper pour construire un résultat d'erreur persistant."""
    return EvaluationResult(
        item_id=item_id,
        task_name=task_name,
        prompt=prompt,
        expected=expected,
        output="",
        passed=False,
        score=0.0,
        status=status,
        error_category=category,
        error_message=message,
    )
