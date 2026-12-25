"""Tests [CRITIC] de la boucle 47 : hygiène statique AST/regex de llamabench/."""

from __future__ import annotations

import ast
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent / "llamabench"


def test_static_hygiene_no_shell_true_eval_bare_except_or_todo() -> None:
    py_files = sorted(ROOT.rglob("*.py"))
    assert len(py_files) >= 12
    for fpath in py_files:
        text = fpath.read_text(encoding="utf-8")
        # Autorise eval( uniquement dans commentaires/docstrings ou le harnais string? Vérifie via AST.
        tree = ast.parse(text, filename=str(fpath))
        for node in ast.walk(tree):
            if isinstance(node, ast.ExceptHandler) and node.type is None:
                raise AssertionError(f"except: nu interdit dans {fpath}:{node.lineno}")
            if isinstance(node, ast.Call):
                for kw in node.keywords:
                    if kw.arg == "shell" and isinstance(kw.value, ast.Constant) and kw.value.value is True:
                        raise AssertionError(f"shell=True interdit dans {fpath}:{node.lineno}")
                if isinstance(node.func, ast.Name) and node.func.id == "eval":
                    raise AssertionError(f"Appel eval() interdit dans {fpath}:{node.lineno}")
        assert not re.search(r"\b(?:TODO|FIXME|XXX)\b", text), f"Marqueur TODO/FIXME résiduel dans {fpath}"
        assert "# type: ignore" not in text, f"# type: ignore inattendu dans {fpath}"
