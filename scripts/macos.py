"""Back-compat alias for `python -m scripts.desktop`."""

from __future__ import annotations

from scripts.desktop import main

if __name__ == "__main__":
    raise SystemExit(main())
