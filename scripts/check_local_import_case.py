#!/usr/bin/env python3
"""Fail when a local import name does not match the on-disk filename case.

Catches mistakes like ``from _ale import ...`` while the file is ``_ALE.py``.
That works on case-insensitive filesystems (macOS/Windows) but breaks on
Linux — see https://github.com/Cameron-Lyons/ALE-Plots/pull/8.
"""
from __future__ import annotations

import ast
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def local_py_modules() -> dict[str, Path]:
    """Map lowercased stem -> exact path for top-level modules in the repo root."""
    return {path.stem.lower(): path for path in ROOT.glob("*.py")}


def imported_tops(path: Path) -> set[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names.update(alias.name.split(".", 1)[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            names.add(node.module.split(".", 1)[0])
    return names


def main() -> int:
    modules = local_py_modules()
    errors: list[str] = []
    for path in sorted(ROOT.glob("*.py")):
        for top in sorted(imported_tops(path)):
            match = modules.get(top.lower())
            if match is None:
                continue  # third-party / stdlib
            if match.stem != top:
                errors.append(
                    f"{path.name}: imports {top!r} but on-disk module is "
                    f"{match.name!r}. Rename the file or fix the import so "
                    f"the cases match (required on Linux)."
                )
    if errors:
        print("Local import case mismatch(es):", file=sys.stderr)
        for error in errors:
            print(f"  {error}", file=sys.stderr)
        return 1
    print("OK: local import names match on-disk filename case.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
