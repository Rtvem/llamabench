"""Point d'entrée ``python -m llamabench``."""

from __future__ import annotations

import sys


def _run() -> int:
    import importlib

    try:
        cli_mod = importlib.import_module("llamabench.cli")
    except ModuleNotFoundError as exc:
        if exc.name == "llamabench.cli":
            sys.stderr.write("llamabench CLI non encore initialisée.\n")
            return 1
        raise
    result = cli_mod.main(sys.argv[1:])
    return int(result)


if __name__ == "__main__":
    raise SystemExit(_run())
