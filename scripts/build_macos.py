"""Build a double-clickable macOS .app for the Omniscan3D trimmer.

Usage:
    python -m scripts.build_macos

Writes `dist/Omniscan3D Trimmer.app`. Requires the project virtualenv with
runtime deps already installed, plus PyInstaller (`requirements-macos.txt`).
"""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SPEC = ROOT / "packaging" / "macos.spec"
APP_NAME = "Omniscan3D Trimmer.app"


def main(argv: list[str] | None = None) -> int:
    _ = argv
    if sys.platform != "darwin":
        print("error: macOS .app build is Darwin-only.", file=sys.stderr)
        return 2
    if not SPEC.is_file():
        print(f"error: missing spec: {SPEC}", file=sys.stderr)
        return 2

    try:
        import PyInstaller  # noqa: F401
    except ImportError:
        print("PyInstaller is not installed. From the project venv run:")
        print("  pip install -r requirements-macos.txt")
        return 2

    cmd = [
        sys.executable,
        "-m",
        "PyInstaller",
        "--noconfirm",
        "--clean",
        str(SPEC),
    ]
    print("Running:", " ".join(cmd))
    proc = subprocess.run(cmd, cwd=str(ROOT))
    if proc.returncode != 0:
        return proc.returncode

    app = ROOT / "dist" / APP_NAME
    if not app.is_dir():
        print(f"error: expected app bundle was not created: {app}", file=sys.stderr)
        return 1

    leftover = ROOT / "dist" / "Omniscan3D Trimmer"
    if leftover.is_dir():
        shutil.rmtree(leftover)

    codesign = shutil.which("codesign")
    if codesign:
        sign = [
            codesign,
            "--force",
            "--deep",
            "-s",
            "-",
            str(app),
        ]
        print("Ad-hoc signing:", " ".join(sign))
        subprocess.run(sign, cwd=str(ROOT), check=False)

    print()
    print(f"Built {app}")
    print("Open it with:")
    print(f"  open '{app}'")
    print()
    print("If Gatekeeper blocks it: right-click → Open, or")
    print(f"  xattr -cr '{app}'")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
