"""Tests [CRITIC] de la boucle 37 : interface CLI complète et codes de sortie stricts."""

from __future__ import annotations

import csv
import json
import os
import subprocess
import sys
from pathlib import Path


def _run_cli(*args: str) -> subprocess.CompletedProcess[str]:
    root = str(Path(__file__).resolve().parent.parent)
    env = dict(os.environ)
    env["PYTHONPATH"] = root
    return subprocess.run(
        [sys.executable, "-m", "llamabench", *args],
        capture_output=True,
        text=True,
        timeout=30.0,
        env=env,
        check=False,
    )


def test_cli_validate_errors_and_exit_codes(tmp_path: Path) -> None:
    root = Path(__file__).resolve().parent.parent
    ok = _run_cli("validate", str(root / "examples" / "mock_benchmark.yaml"))
    assert ok.returncode == 0, ok.stderr
    parsed = json.loads(ok.stdout)
    assert parsed["valid"] is True and len(parsed["models"]) == 4

    missing = _run_cli("validate", str(tmp_path / "nope.yaml"))
    assert missing.returncode == 1

    bad_flag = _run_cli("--unknown-flag")
    assert bad_flag.returncode == 2

    unknown_model = _run_cli(
        "run",
        str(root / "examples" / "mock_benchmark.yaml"),
        "--db",
        str(tmp_path / "u.sqlite"),
        "--models",
        "does_not_exist",
        "--no-report",
    )
    assert unknown_model.returncode == 1


def test_cli_run_status_and_export_json_csv(tmp_path: Path) -> None:
    root = Path(__file__).resolve().parent.parent
    db = tmp_path / "cli.sqlite"
    j_out = tmp_path / "export.json"
    c_out = tmp_path / "export.csv"

    r = _run_cli(
        "run",
        str(root / "examples" / "mock_benchmark.yaml"),
        "--db",
        str(db),
        "--models",
        "q4_k_m_fast",
        "--tasks",
        "math_reasoning,format_compliance",
        "--max-items",
        "2",
        "--no-report",
        "--no-vram",
        "--quiet",
    )
    assert r.returncode == 0, r.stderr
    summary = json.loads(r.stdout)
    assert summary["status"] == "completed"
    assert summary["items_executed"] == 4

    st = _run_cli("status", "--db", str(db))
    assert st.returncode == 0
    runs = json.loads(st.stdout)
    assert len(runs) == 1 and runs[0]["item_results_count"] == 4

    ej = _run_cli("export", "--db", str(db), "--format", "json", "--out", str(j_out))
    assert ej.returncode == 0
    data = json.loads(j_out.read_text(encoding="utf-8"))
    assert data["total_records"] == 4

    ec = _run_cli("export", "--db", str(db), "--format", "csv", "--output", str(c_out))
    assert ec.returncode == 0
    with c_out.open("r", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == 4
