"""Interface ligne de commande ``llamabench`` (run, report, validate, status, export, mock-server)."""

from __future__ import annotations

import argparse
import asyncio
import csv
import importlib
import json
import sys
from pathlib import Path

from llamabench.config import ConfigError, load_manifest
from llamabench.mock_server import main as mock_server_main
from llamabench.orchestrator import default_progress_printer, run_benchmark
from llamabench.storage import BenchmarkStorage, ResumeDriftError, StorageError
from llamabench.tasks import DatasetError, build_task
from llamabench.types import RunStatus


def _split_csv_arg(val: str | None) -> set[str] | None:
    if not val:
        return None
    parts = {p.strip() for p in val.split(",") if p.strip()}
    return parts or None


def _cmd_validate(args: argparse.Namespace) -> int:
    try:
        manifest = load_manifest(args.manifest)
        for sel in manifest.tasks:
            task = build_task(sel.name)
            task.load_items(sel)
    except (ConfigError, DatasetError) as exc:
        sys.stderr.write(f"ERREUR validation: {exc}\n")
        return 1
    out = {
        "valid": True,
        "name": manifest.name,
        "config_fingerprint": manifest.config_fingerprint,
        "models": [m.id for m in manifest.models],
        "tasks": [t.name for t in manifest.tasks],
    }
    sys.stdout.write(json.dumps(out, indent=2, ensure_ascii=False) + "\n")
    return 0


def _cmd_run(args: argparse.Namespace) -> int:
    try:
        manifest = load_manifest(args.manifest)
    except ConfigError as exc:
        sys.stderr.write(f"ERREUR manifeste: {exc}\n")
        return 1

    db_path = Path(args.db or manifest.db_path)
    report_path = Path(args.report or manifest.report_path)
    model_filter = _split_csv_arg(args.models)
    task_filter = _split_csv_arg(args.tasks)

    try:
        with BenchmarkStorage(db_path) as storage:
            outcome = asyncio.run(
                run_benchmark(
                    manifest,
                    storage,
                    resume=bool(args.resume),
                    run_id=args.run_id,
                    retry_errors=bool(args.retry_errors),
                    force_resume=bool(args.force_resume),
                    model_filter=model_filter,
                    task_filter=task_filter,
                    max_items_override=args.max_items,
                    poll_vram=not bool(args.no_vram),
                    progress_cb=(None if args.quiet else default_progress_printer),
                )
            )
            if not args.no_report and outcome.status != RunStatus.INTERRUPTED:
                report_mod = importlib.import_module("llamabench.report")
                report_mod.write_html_report(storage, outcome.run_id, report_path)
                if not args.quiet:
                    default_progress_printer(f"Rapport HTML généré: {report_path}")
    except (ResumeDriftError, StorageError, DatasetError, ValueError) as exc:
        sys.stderr.write(f"ERREUR exécution: {exc}\n")
        return 1
    except KeyboardInterrupt:
        sys.stderr.write("Interruption clavier reçue (code 130).\n")
        return 130

    summary = {
        "run_id": outcome.run_id,
        "status": outcome.status.value,
        "resumed": outcome.resumed,
        "models_completed": outcome.models_completed,
        "models_failed": outcome.models_failed,
        "items_executed": outcome.items_executed,
        "items_skipped": outcome.items_skipped,
        "warnings": list(outcome.warnings),
        "db_path": str(db_path),
        "report_path": str(report_path) if not args.no_report else None,
    }
    sys.stdout.write(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
    if outcome.status == RunStatus.INTERRUPTED:
        return 130
    if outcome.status == RunStatus.FAILED:
        return 1
    return 0


def _cmd_report(args: argparse.Namespace) -> int:
    db_path = Path(args.db)
    if not db_path.is_file():
        sys.stderr.write(f"ERREUR: base SQLite introuvable: {db_path}\n")
        return 1
    try:
        report_mod = importlib.import_module("llamabench.report")
        with BenchmarkStorage(db_path) as storage:
            rid = args.run_id or storage.get_latest_run_id()
            if not rid:
                sys.stderr.write("ERREUR: aucun run trouvé dans la base.\n")
                return 1
            out_path = Path(args.output)
            report_mod.write_html_report(storage, rid, out_path)
    except (StorageError, ValueError) as exc:
        sys.stderr.write(f"ERREUR rapport: {exc}\n")
        return 1
    sys.stdout.write(f"Rapport HTML écrit dans {out_path}\n")
    return 0


def _cmd_status(args: argparse.Namespace) -> int:
    db_path = Path(args.db)
    if not db_path.is_file():
        sys.stderr.write(f"ERREUR: base SQLite introuvable: {db_path}\n")
        return 1
    with BenchmarkStorage(db_path) as storage:
        runs = storage.list_runs(limit=args.limit)
        payload = []
        for r in runs:
            item_count = storage.count_items(str(r["run_id"]))
            entry = dict(r)
            entry["item_results_count"] = item_count
            payload.append(entry)
    sys.stdout.write(json.dumps(payload, indent=2, ensure_ascii=False) + "\n")
    return 0


def _cmd_export(args: argparse.Namespace) -> int:
    db_path = Path(args.db)
    if not db_path.is_file():
        sys.stderr.write(f"ERREUR: base SQLite introuvable: {db_path}\n")
        return 1
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with BenchmarkStorage(db_path) as storage:
        rid = args.run_id or storage.get_latest_run_id()
        if not rid:
            sys.stderr.write("ERREUR: aucun run trouvé.\n")
            return 1
        if args.format == "json":
            analytics = storage.build_run_analytics(rid)
            out_path.write_text(json.dumps(analytics, indent=2, ensure_ascii=False), encoding="utf-8")
        else:
            rows = storage.get_item_rows(rid)
            fieldnames = [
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
            ]
            with out_path.open("w", encoding="utf-8", newline="") as fh:
                writer = csv.DictWriter(fh, fieldnames=fieldnames)
                writer.writeheader()
                for row in rows:
                    writer.writerow({k: row.get(k) for k in fieldnames})
    sys.stdout.write(f"Export {args.format} écrit dans {out_path}\n")
    return 0


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="llamabench", description="Orchestrateur CLI d'évaluation GGUF/LoRA pour llama.cpp")
    sub = p.add_subparsers(dest="command", required=True)

    pv = sub.add_parser("validate", help="Valide un manifeste YAML/TOML et ses jeux de données")
    pv.add_argument("manifest")

    pr = sub.add_parser("run", help="Exécute un benchmark (ou reprend un run existant)")
    pr.add_argument("manifest")
    pr.add_argument("--db", default=None, help="Chemin SQLite (écrase manifest.db_path)")
    pr.add_argument("--report", default=None, help="Chemin rapport HTML (écrase manifest.report_path)")
    pr.add_argument("--resume", action="store_true", help="Reprend un run interrompu")
    pr.add_argument("--run-id", default=None, help="Identifiant du run à créer ou reprendre")
    pr.add_argument("--retry-errors", action="store_true", help="Relance aussi les items en erreur/timeout/tronqués")
    pr.add_argument("--force-resume", action="store_true", help="Force la reprise malgré un drift de config/dataset")
    pr.add_argument("--models", default=None, help="Filtre CSV d'IDs modèles")
    pr.add_argument("--tasks", default=None, help="Filtre CSV de noms de tâches")
    pr.add_argument("--max-items", type=int, default=None, help="Limite le nombre d'items par tâche")
    pr.add_argument("--no-report", action="store_true", help="Désactive la génération du rapport HTML")
    pr.add_argument("--no-vram", action="store_true", help="Désactive le polling nvidia-smi")
    pr.add_argument("--quiet", action="store_true", help="Réduit les logs stderr")

    pre = sub.add_parser("report", help="Génère un rapport HTML autonome depuis une base SQLite")
    pre.add_argument("--db", required=True)
    pre.add_argument("--run-id", default=None)
    pre.add_argument("--output", "--out", dest="output", required=True)

    ps = sub.add_parser("status", help="Liste les runs stockés dans une base SQLite")
    ps.add_argument("--db", required=True)
    ps.add_argument("--limit", type=int, default=20)

    pe = sub.add_parser("export", help="Exporte un run en JSON ou CSV")
    pe.add_argument("--db", required=True)
    pe.add_argument("--run-id", default=None)
    pe.add_argument("--format", choices=("json", "csv"), required=True)
    pe.add_argument("--output", "--out", dest="output", required=True)

    sub.add_parser("mock-server", help="Lance le serveur HTTP mock OpenAI-compatible", add_help=False)
    return p


def main(argv: list[str] | None = None) -> int:
    raw = list(sys.argv[1:] if argv is None else argv)
    if raw and raw[0] == "mock-server":
        return mock_server_main(raw[1:])
    parser = _build_parser()
    try:
        args = parser.parse_args(raw)
    except SystemExit as exc:
        code = exc.code
        return int(code) if isinstance(code, int) else 2
    if args.command == "validate":
        return _cmd_validate(args)
    if args.command == "run":
        return _cmd_run(args)
    if args.command == "report":
        return _cmd_report(args)
    if args.command == "status":
        return _cmd_status(args)
    if args.command == "export":
        return _cmd_export(args)
    return 2
