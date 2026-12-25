"""Tests [CRITIC] de la boucle 44 : vérification E2E d'un vrai rapport généré via CLI."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

from llamabench.report import verify_report_html


def test_report_e2e_from_cli_run(tmp_path: Path) -> None:
    root = Path(__file__).resolve().parent.parent
    db = tmp_path / "demo.sqlite"
    out_html = tmp_path / "demo_report.html"
    env = dict(os.environ)
    env["PYTHONPATH"] = str(root)
    res = subprocess.run(
        [
            sys.executable,
            "-m",
            "llamabench",
            "run",
            str(root / "examples" / "mock_benchmark.yaml"),
            "--db",
            str(db),
            "--report",
            str(out_html),
            "--models",
            "q4_k_m_fast,q8_0_accurate",
            "--max-items",
            "3",
            "--no-vram",
            "--quiet",
        ],
        capture_output=True,
        text=True,
        timeout=45.0,
        env=env,
        check=False,
    )
    assert res.returncode == 0, res.stderr
    assert out_html.is_file()
    html_text = out_html.read_text(encoding="utf-8")
    assert verify_report_html(html_text) == []
    assert "q4_k_m_fast" in html_text and "q8_0_accurate" in html_text
    assert "Pareto" in html_text
