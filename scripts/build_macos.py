"""Back-compat alias for `python -m scripts.build_desktop` (macOS)."""

from __future__ import annotations

import sys

from scripts.build_desktop import main


if __name__ == "__main__":
    if sys.platform != "darwin":
        print("error: macOS .app build is Darwin-only.", file=sys.stderr)
        raise SystemExit(2)
    raise SystemExit(main())
