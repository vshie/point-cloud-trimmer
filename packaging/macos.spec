# -*- mode: python ; coding: utf-8 -*-
"""Back-compat wrapper. Prefer `packaging/desktop.spec`."""

from pathlib import Path

_spec = Path(SPECPATH) / "desktop.spec"
exec(compile(_spec.read_text(encoding="utf-8"), str(_spec), "exec"))
