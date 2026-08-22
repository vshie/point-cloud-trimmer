"""Freeze the Omniscan3D trimmer desktop launcher for the current OS.

Usage:
    python -m scripts.build_desktop

macOS writes `dist/Omniscan3D Trimmer.app`.
Windows and Linux write the onedir folder `dist/Omniscan3D Trimmer/`.
"""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SPEC = ROOT / "packaging" / "desktop.spec"
APP_DIR_NAME = "Omniscan3D Trimmer"
APP_BUNDLE = "Omniscan3D Trimmer.app"


def main(argv: list[str] | None = None) -> int:
    _ = argv
    if not SPEC.is_file():
        print(f"error: missing spec: {SPEC}", file=sys.stderr)
        return 2

    try:
        import PyInstaller  # noqa: F401
    except ImportError:
        print("PyInstaller is not installed. From the project venv run:")
        print("  pip install -r requirements-desktop.txt")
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

    dist = ROOT / "dist"
    if sys.platform == "darwin":
        app = dist / APP_BUNDLE
        if not app.is_dir():
            print(f"error: expected app bundle was not created: {app}", file=sys.stderr)
            return 1
        leftover = dist / APP_DIR_NAME
        if leftover.is_dir():
            shutil.rmtree(leftover)
        codesign = shutil.which("codesign")
        if codesign:
            sign = [codesign, "--force", "--deep", "-s", "-", str(app)]
            print("Ad-hoc signing:", " ".join(sign))
            subprocess.run(sign, cwd=str(ROOT), check=False)
        print()
        print(f"Built {app}")
        print(f"  open '{app}'")
        print("If Gatekeeper blocks it: right-click → Open, or")
        print(f"  xattr -cr '{app}'")
        return 0

    folder = dist / APP_DIR_NAME
    exe_name = "Omniscan3D Trimmer.exe" if sys.platform == "win32" else "Omniscan3D Trimmer"
    exe = folder / exe_name
    if not exe.is_file():
        print(f"error: expected executable was not created: {exe}", file=sys.stderr)
        return 1
    print()
    print(f"Built {folder}")
    print(f"Run {exe}")
    print("Keep the whole folder together; the executable needs its sidecar files.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
