"""Per-user config directory shared by the launcher and the app."""

from __future__ import annotations

import os
import sys
from pathlib import Path

APP_NAME = "Omniscan3D Trimmer"


def config_dir() -> Path:
    if sys.platform == "darwin":
        return Path.home() / "Library" / "Application Support" / APP_NAME
    if sys.platform == "win32":
        base = os.environ.get("APPDATA") or str(Path.home() / "AppData" / "Roaming")
        return Path(base) / APP_NAME
    xdg = os.environ.get("XDG_CONFIG_HOME")
    if xdg:
        return Path(xdg) / "omniscan3d-trimmer"
    return Path.home() / ".config" / "omniscan3d-trimmer"
