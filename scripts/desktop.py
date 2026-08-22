"""Desktop launcher entry point for the Omniscan3D trimmer.

Usage:
    python -m scripts.desktop
    python -m scripts.desktop /path/a.csv /path/b.csv
"""

from __future__ import annotations

import sys
from pathlib import Path


def _ensure_project_on_path() -> None:
    root = Path(__file__).resolve().parent.parent
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))


def main(argv: list[str] | None = None) -> int:
    from multiprocessing import freeze_support

    freeze_support()
    _ensure_project_on_path()
    from trimmer.launcher import main as launcher_main

    return launcher_main(argv)


if __name__ == "__main__":
    raise SystemExit(main())
