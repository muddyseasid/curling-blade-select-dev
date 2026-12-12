"""Executable module entry point for `python3 -m curling_blade_select`."""

from __future__ import annotations

import sys
from typing import Sequence

from curling_blade_select.cli import main


def run_entrypoint(argv: Sequence[str] | None = None) -> int:
    """Invoke CLI main and return exit code."""
    try:
        return main(argv)
    except ValueError as exc:
        print(f"curling_blade_select error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(run_entrypoint())
