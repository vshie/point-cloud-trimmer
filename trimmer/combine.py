"""Concatenate Omniscan3D CSVs by streaming bytes.

The trimmer loads and exports a single source file, so multiple survey CSVs
are joined into one on disk first. The first file is copied whole (header
included); later files skip their header. Files are ordered by name so
timestamped Omniscan3D stems (`YYYY-MM-DD-HH-MM`) stay chronological.

Stdlib only — the Mac launcher imports this before the heavy Dash stack.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Sequence

CHUNK = 8 * 1024 * 1024

ProgressFn = Callable[[str, float], None]


class CombineError(ValueError):
    """Raised when inputs cannot be concatenated (missing file, header mismatch)."""


@dataclass(frozen=True)
class CombineResult:
    out_path: Path
    sources: tuple[Path, ...]
    bytes_written: int
    data_lines: int
    elapsed: float
    skipped: bool  # True when a single input was used as-is.


def sort_csv_paths(paths: Sequence[Path]) -> list[Path]:
    """Order by filename so Omniscan3D timestamp stems stay chronological."""
    return sorted((Path(p) for p in paths), key=lambda p: p.name.lower())


def combined_output_path(paths: Sequence[Path]) -> Path:
    """Place `<first>_to_<last>_combined.csv` next to the first (sorted) file."""
    ordered = sort_csv_paths(paths)
    if not ordered:
        raise CombineError("No CSV files given.")
    parent = ordered[0].parent
    if len(ordered) == 1:
        return ordered[0]
    first = ordered[0].stem
    last = ordered[-1].stem
    last_part = _stem_tail_after_shared_prefix(first, last)
    name = f"{first}_to_{last_part}_combined.csv"
    out = parent / name
    # Never overwrite an input in place.
    input_set = {p.resolve() for p in ordered}
    if out.resolve() in input_set:
        out = parent / f"{first}_combined.csv"
        n = 2
        while out.resolve() in input_set:
            out = parent / f"{first}_combined_{n}.csv"
            n += 1
    return out


def _stem_tail_after_shared_prefix(first: str, last: str) -> str:
    """`2026-08-07-19-47` + `2026-08-07-20-53` → `20-53`."""
    i = 0
    for a, b in zip(first, last):
        if a != b:
            break
        i += 1
    prefix = first[:i]
    cut = max(prefix.rfind("-"), prefix.rfind("_"))
    if cut >= 0:
        prefix = prefix[: cut + 1]
    tail = last[len(prefix) :] if last.startswith(prefix) else last
    return tail or last


def _read_header(path: Path) -> str:
    with path.open("rb") as f:
        raw = f.readline()
    text = raw.decode("utf-8", errors="replace").lstrip("\ufeff")
    return text.strip()


def _ensure_trailing_newline(fh) -> None:
    pos = fh.tell()
    if pos <= 0:
        return
    fh.seek(-1, 1)
    last = fh.read(1)
    if last != b"\n":
        fh.write(b"\n")


def combine_csvs(
    paths: Sequence[Path],
    out_path: Path | None = None,
    progress: ProgressFn | None = None,
) -> CombineResult:
    """Write a single CSV with one header and the rows of every input.

    A single input is returned unchanged (`skipped=True`) so a 6 GB survey
    is not copied just to open it.
    """
    ordered = sort_csv_paths(paths)
    if not ordered:
        raise CombineError("No CSV files given.")
    for p in ordered:
        if not p.is_file():
            raise CombineError(f"CSV not found: {p}")

    header = _read_header(ordered[0])
    if not header:
        raise CombineError(f"Empty CSV (no header): {ordered[0].name}")
    for p in ordered[1:]:
        other = _read_header(p)
        if other != header:
            raise CombineError(
                f"Header mismatch between {ordered[0].name} and {p.name}.\n"
                f"  {ordered[0].name}: {header}\n"
                f"  {p.name}: {other}"
            )

    dest = Path(out_path) if out_path is not None else combined_output_path(ordered)
    t0 = time.perf_counter()

    if len(ordered) == 1:
        if progress:
            progress("Using selected CSV", 1.0)
        size = ordered[0].stat().st_size
        return CombineResult(
            out_path=ordered[0],
            sources=tuple(ordered),
            bytes_written=size,
            data_lines=-1,
            elapsed=time.perf_counter() - t0,
            skipped=True,
        )

    total_bytes = sum(p.stat().st_size for p in ordered)
    if total_bytes <= 0:
        raise CombineError("Selected CSVs are empty.")

    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(dest.name + ".partial")
    copied = 0
    data_lines = 0

    def report(label: str) -> None:
        if progress:
            frac = min(1.0, copied / total_bytes)
            progress(label, frac)

    try:
        if tmp.exists():
            tmp.unlink()
        with tmp.open("wb+") as out:
            for i, src in enumerate(ordered):
                skip_header = i > 0
                label = f"Combining {src.name} ({i + 1}/{len(ordered)})"
                report(label)
                with src.open("rb") as inp:
                    if skip_header:
                        header_line = inp.readline()
                        if not header_line:
                            continue
                    while True:
                        buf = inp.read(CHUNK)
                        if not buf:
                            break
                        out.write(buf)
                        copied += len(buf)
                        data_lines += buf.count(b"\n")
                        report(label)
                _ensure_trailing_newline(out)
        tmp.replace(dest)
    except Exception:
        try:
            if tmp.exists():
                tmp.unlink()
        except OSError:
            pass
        raise

    if progress:
        progress("Combined", 1.0)

    # Header line is counted in the first file's newlines; later files
    # skipped it, so data_lines is already the data-row count plus 1.
    if data_lines > 0:
        data_lines -= 1

    return CombineResult(
        out_path=dest,
        sources=tuple(ordered),
        bytes_written=dest.stat().st_size,
        data_lines=data_lines,
        elapsed=time.perf_counter() - t0,
        skipped=False,
    )
