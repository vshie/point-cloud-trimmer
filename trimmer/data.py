"""Module-level dataset state for the trimmer.

Only five compact arrays are held in memory plus a boolean keep-mask. The
full 15-column row table is never resident; export streams the original CSV
in record-batch chunks. See plan: bounded RAM regardless of file size.
"""

from __future__ import annotations

import csv
import threading
import time
from collections import deque
from pathlib import Path
from typing import Optional

import numpy as np
import pyarrow as pa
from pyarrow import csv as pacsv

from . import dem as dem_module

EASTING_COL = "easting (local m)"
NORTHING_COL = "northing (local m)"
# SonarView renamed the altitude column in 1.15.x and added a separate
# `altitude (m above MSL)` (often empty). The "above surface" value is the
# same signed, water-surface-relative altitude older exports called
# `altitude (m)`. Tried in order; the first one present in the header wins.
DEPTH_COL_CANDIDATES = ("altitude (m)", "altitude (m above surface)")
DEPTH_COL = DEPTH_COL_CANDIDATES[0]
POWER_COL = "power (dB)"
PING_COL = "ping number"

# Used only by the DEM/contour export, which needs globally-consistent
# coordinates (the `local m` columns use a per-run origin).
UTM_EASTING_COL = "easting (UTM m)"
UTM_NORTHING_COL = "northing (UTM m)"
PROJECTION_COL = "coordinate projection"

_F32 = pa.float32()
_I32 = pa.int32()
COLUMN_TYPES: dict[str, pa.DataType] = {
    EASTING_COL: _F32,
    NORTHING_COL: _F32,
    DEPTH_COL: _F32,
    POWER_COL: _F32,
    PING_COL: _I32,
}

HISTORY_MAXLEN = 10


def _float_or(value, default):
    try:
        if value is None or str(value).strip() == "":
            return default
        return float(value)
    except (TypeError, ValueError):
        return default


def read_header(csv_path: Path) -> list[str]:
    """Return the column names from the CSV's first line."""
    with open(csv_path, newline="", encoding="utf-8-sig") as f:
        return next(csv.reader(f), [])


def resolve_depth_col(header: list[str]) -> str:
    """Pick the altitude column this export uses (see DEPTH_COL_CANDIDATES)."""
    for name in DEPTH_COL_CANDIDATES:
        if name in header:
            return name
    raise ValueError(
        "CSV has no altitude column. Expected one of: "
        + ", ".join(repr(c) for c in DEPTH_COL_CANDIDATES)
        + ". Found: " + ", ".join(header)
    )


class Dataset:
    """In-memory state for a single loaded CSV.

    Held as a module-level singleton (`STATE`). Dash callbacks read/write
    arrays in place rather than passing payloads around.
    """

    csv_path: Path
    east: np.ndarray
    north: np.ndarray
    depth: np.ndarray
    power: np.ndarray
    ping: np.ndarray
    keep_mask: np.ndarray
    history: deque
    corridor_idx: Optional[np.ndarray]
    # Corridor-local indices that the cross-section figure last plotted. Lets
    # the lasso callback map `pointIndex` -> corridor index -> global row.
    cross_section_sample_local: Optional[np.ndarray]
    # Live state for a streaming export running on a worker thread; the Dash
    # progress-poll callback reads this. Plain dict + lock; CPython dict
    # writes are atomic per key which is good enough for UI display.
    export_state: dict
    export_lock: threading.Lock
    # Same idea, for the slow finishing filters (kNN SOR and
    # power-weighted grid median).
    filter_state: dict
    filter_lock: threading.Lock
    # Live state + result for the contour builder / writer.
    contour_state: dict
    contour_lock: threading.Lock
    # Populated by `start_contour_build`; consumed by `start_contour_write`.
    contour_result: Optional[object]
    # Cached UTM easting/northing offsets (float32 offset from a rounded origin)
    # streamed from the source CSV on first contour build. Sub-mm precision
    # over a ~1 km survey, ~230 MB for both at 28M points.
    utm_east: Optional[np.ndarray]
    utm_north: Optional[np.ndarray]
    utm_east_origin: float
    utm_north_origin: float
    epsg: Optional[int]
    n: int

    def __init__(self, csv_path: Path) -> None:
        self.csv_path = Path(csv_path)
        t0 = time.perf_counter()
        self.header = read_header(self.csv_path)
        self.depth_col = resolve_depth_col(self.header)
        col_types = dict(COLUMN_TYPES)
        col_types[self.depth_col] = col_types.pop(DEPTH_COL)
        table = pacsv.read_csv(
            str(self.csv_path),
            convert_options=pacsv.ConvertOptions(
                include_columns=list(col_types),
                column_types=col_types,
            ),
        )
        self.east = table.column(EASTING_COL).to_numpy(zero_copy_only=False)
        self.north = table.column(NORTHING_COL).to_numpy(zero_copy_only=False)
        self.depth = table.column(self.depth_col).to_numpy(zero_copy_only=False)
        self.power = table.column(POWER_COL).to_numpy(zero_copy_only=False)
        self.ping = table.column(PING_COL).to_numpy(zero_copy_only=False)
        del table
        self.n = int(self.depth.size)
        # Auto-drop positive depths at load time; the user can recover via reset.
        self.keep_mask = self.depth < 0
        self.history = deque(maxlen=HISTORY_MAXLEN)
        self.corridor_idx = None
        self.cross_section_sample_local = None
        self.export_lock = threading.Lock()
        self.export_state = self._idle_export_state()
        self.filter_lock = threading.Lock()
        self.filter_state = self._idle_filter_state()
        # Coordinate projection (for the DEM/contour export). Read from
        # the first data row so load stays cheap; mapped to an EPSG code.
        self.coordinate_projection = self._read_first_projection()
        self.epsg = dem_module.parse_utm_epsg(self.coordinate_projection)
        self.contour_lock = threading.Lock()
        self.contour_state = self._idle_contour_state()
        self.contour_result = None
        self.utm_east = None
        self.utm_north = None
        self.utm_east_origin = 0.0
        self.utm_north_origin = 0.0
        # Vertical corrections (Corrections tab). `depth_raw` is the altitude
        # as recorded; `depth` becomes a separate, corrected array the first
        # time a correction is applied. See `apply_corrections`.
        self.depth_raw = self.depth
        self.ping_groups = None
        self.heave_raw = None          # per-group sonar offsets (positive down)
        self.heave_raw_cell = None
        self.bin_heave = None
        self.tide_result = None        # TideService.series_for_log result
        self.group_tide = None         # applied per-group corrections, or None
        self.group_heave = None
        self.corrections_info: dict = {}
        self.corr_lock = threading.Lock()
        self.corr_state = self._idle_corr_state()
        self._corr_queue: list[tuple[str, dict]] = []
        self._apply_lock = threading.Lock()
        self.load_seconds = time.perf_counter() - t0

    def _read_first_projection(self) -> Optional[str]:
        """Read the `coordinate projection` value from the first data row."""
        try:
            reader = pacsv.open_csv(
                str(self.csv_path),
                convert_options=pacsv.ConvertOptions(
                    include_columns=[PROJECTION_COL],
                ),
            )
            for batch in reader:
                if batch.num_rows:
                    val = batch.column(0)[0].as_py()
                    return str(val) if val is not None else None
            return None
        except Exception:
            return None

    @staticmethod
    def _idle_export_state() -> dict:
        return {
            "phase": "idle",
            "progress": 0.0,
            "rows_processed": 0,
            "rows_written": 0,
            "rows_total": 0,
            "elapsed": 0.0,
            "out_path": None,
            "error": None,
        }

    @staticmethod
    def _idle_filter_state() -> dict:
        return {
            "phase": "idle",
            "stage": "",
            "progress": 0.0,
            "elapsed": 0.0,
            "applied": [],
            "removed": 0,
            "kept_before": 0,
            "kept_after": 0,
            "error": None,
        }

    @staticmethod
    def _idle_contour_state() -> dict:
        return {
            "phase": "idle",       # idle | running | done | error
            "job": "",             # build | write
            "stage": "",
            "progress": 0.0,
            "elapsed": 0.0,
            "result_version": 0,   # incremented each time contour_result is set
            "outputs": [],         # list of {"path": str, "format": str} on write done
            "summary": "",
            "error": None,
        }

    @staticmethod
    def _idle_corr_state() -> dict:
        return {
            "phase": "idle",       # idle | running | done | error
            "job": "",             # timing | tide | heave | bin
            "stage": "",
            "progress": 0.0,
            "elapsed": 0.0,
            "error": None,
            "version": 0,          # bumped whenever a job finishes
        }

    def is_exporting(self) -> bool:
        return self.export_state.get("phase") == "running"

    def is_filtering(self) -> bool:
        return self.filter_state.get("phase") == "running"

    def is_contouring(self) -> bool:
        return self.contour_state.get("phase") == "running"

    def is_correcting(self) -> bool:
        return self.corr_state.get("phase") == "running"

    def push_history(self) -> None:
        """Snapshot the current mask onto the undo stack (packed, ~1 bit/point)."""
        self.history.append(np.packbits(self.keep_mask))

    def undo(self) -> bool:
        if not self.history:
            return False
        packed = self.history.pop()
        self.keep_mask[:] = np.unpackbits(packed, count=self.n).astype(bool)
        return True

    def reset(self) -> None:
        """Revert to the initial post-load mask (positives dropped)."""
        self.push_history()
        self.keep_mask[:] = self.depth_raw < 0

    def replace_mask(self, new_mask: np.ndarray) -> None:
        """Replace the keep-mask, snapshotting the previous state for undo."""
        if new_mask.shape != self.keep_mask.shape:
            raise ValueError(
                f"mask shape mismatch: got {new_mask.shape}, expected {self.keep_mask.shape}"
            )
        self.push_history()
        # In-place assignment so external references to `keep_mask` stay valid.
        self.keep_mask[:] = new_mask.astype(bool, copy=False)

    @property
    def kept_count(self) -> int:
        return int(self.keep_mask.sum())

    def kept_indices(self) -> np.ndarray:
        return np.flatnonzero(self.keep_mask)

    def start_export(self, out_path: Path, chunk_rows: int = 1_000_000) -> bool:
        """Kick off a streaming export on a daemon thread.

        Returns False if another export is already running; otherwise resets
        the export state to a fresh `running` snapshot and returns True. The
        UI polls `self.export_state` for progress.
        """
        with self.export_lock:
            if self.is_exporting():
                return False
            self.export_state = {
                "phase": "running",
                "progress": 0.0,
                "rows_processed": 0,
                "rows_written": 0,
                "rows_total": self.n,
                "elapsed": 0.0,
                "out_path": str(out_path),
                "error": None,
            }
        t = threading.Thread(
            target=self._run_export,
            args=(Path(out_path), int(chunk_rows)),
            daemon=True,
            name="omniscan-export",
        )
        t.start()
        return True

    def export(self, out_path: Path, chunk_rows: int = 1_000_000) -> dict:
        """Synchronous export. Used by tests/CLI; the Dash UI uses start_export."""
        out_path = Path(out_path)
        self.export_state = {
            "phase": "running",
            "progress": 0.0,
            "rows_processed": 0,
            "rows_written": 0,
            "rows_total": self.n,
            "elapsed": 0.0,
            "out_path": str(out_path),
            "error": None,
        }
        self._run_export(out_path, chunk_rows)
        s = self.export_state
        if s.get("phase") == "error":
            raise RuntimeError(s.get("error") or "export failed")
        return {
            "out_path": s.get("out_path"),
            "rows_written": s.get("rows_written", 0),
            "rows_total": s.get("rows_total", self.n),
            "elapsed_seconds": s.get("elapsed", 0.0),
        }

    def _run_export(self, out_path: Path, chunk_rows: int) -> None:
        """Inner streaming loop. Updates `self.export_state` as it goes.

        Peak RAM is one record batch (a few hundred MB at most), independent
        of the total file size. Writes to a sibling temp file and renames
        into place only on success, so a failed export never leaves a
        half-written `_trimmed.csv`.
        """
        t0 = time.perf_counter()
        out_path = Path(out_path)
        tmp_path = out_path.with_name(out_path.name + ".partial")
        try:
            # Snapshot the mask so a concurrent UI edit can't change its
            # length under us mid-stream.
            keep_mask = np.array(self.keep_mask, copy=True)
            n_expected = int(keep_mask.size)
            corr = self._correction_snapshot()

            # block_size is in bytes; ~256 B per CSV row is a conservative upper
            # bound for this schema so chunk_rows ends up close to the target.
            reader = pacsv.open_csv(
                str(self.csv_path),
                read_options=pacsv.ReadOptions(block_size=chunk_rows * 256),
            )

            cursor = 0
            kept = 0
            first_batch = True
            with open(tmp_path, "w", newline="") as f:
                for batch in reader:
                    n = batch.num_rows
                    if cursor + n > n_expected:
                        raise RuntimeError(
                            f"Row count mismatch during export: source CSV has "
                            f"more rows than were loaded ({n_expected:,}). "
                            f"The file was probably overwritten since the app "
                            f"started — quit and relaunch against the current CSV."
                        )
                    sub = keep_mask[cursor : cursor + n]
                    # Defensive: numpy slicing should always yield exactly n
                    # here after the bounds check above; if it doesn't, surface
                    # the real cause instead of PyArrow's opaque filter error.
                    if sub.size != n:
                        raise RuntimeError(
                            f"Export mask/batch length mismatch at row "
                            f"{cursor:,}: batch={n}, mask_slice={sub.size}."
                        )
                    cursor += n
                    if sub.any():
                        filtered = batch.filter(pa.array(sub))
                        df_chunk = filtered.to_pandas(types_mapper=None)
                        if corr is not None:
                            self._add_correction_columns(
                                df_chunk, corr, cursor - n, cursor, sub
                            )
                        df_chunk.to_csv(f, index=False, header=first_batch)
                        kept += filtered.num_rows
                        first_batch = False

                    self.export_state.update(
                        {
                            "progress": min(1.0, cursor / max(n_expected, 1)),
                            "rows_processed": cursor,
                            "rows_written": kept,
                            "elapsed": time.perf_counter() - t0,
                        }
                    )

            if cursor != n_expected:
                raise RuntimeError(
                    f"Row count mismatch during export: streamed {cursor:,} rows "
                    f"but dataset has {n_expected:,}. The source CSV may have "
                    f"changed since load — quit and relaunch against the "
                    f"current file."
                )

            tmp_path.replace(out_path)
            done = {
                "phase": "done",
                "progress": 1.0,
                "rows_processed": n_expected,
                "rows_written": kept,
                "elapsed": time.perf_counter() - t0,
            }
            if corr is not None:
                done["message"] = (
                    f"wrote {kept:,} / {n_expected:,} rows to {out_path.name} "
                    f"in {self._fmt_secs(done['elapsed'])}, with "
                    f"{', '.join(corr['columns'])} added ({corr['label']})"
                )
            self.export_state.update(done)
        except Exception as e:
            try:
                if tmp_path.exists():
                    tmp_path.unlink()
            except OSError:
                pass
            self.export_state.update(
                {
                    "phase": "error",
                    "error": str(e),
                    "elapsed": time.perf_counter() - t0,
                }
            )

    # --- DEM / contour export ---------------------------------------------

    def start_dem_export(
        self,
        out_path: Path,
        cell: float,
        agg: str = "mean",
        epsg: Optional[int] = None,
        fmt: str = "asc",
        chunk_rows: int = 1_000_000,
    ) -> bool:
        """Kick off a streaming DEM export (`fmt` in {"asc", "gtiff"}).

        Shares `export_state` with the CSV export (they are mutually
        exclusive). Returns False if an export is already running.
        """
        with self.export_lock:
            if self.is_exporting():
                return False
            self.export_state = {
                "phase": "running",
                "progress": 0.0,
                "rows_processed": 0,
                "rows_written": 0,
                "rows_total": self.n,
                "elapsed": 0.0,
                "out_path": str(out_path),
                "message": None,
                "error": None,
            }
        t = threading.Thread(
            target=self._run_dem_export,
            args=(Path(out_path), float(cell), str(agg), epsg, str(fmt), int(chunk_rows)),
            daemon=True,
            name="omniscan-dem-export",
        )
        t.start()
        return True

    # Refuse grids that would blow past a sane memory budget; the accumulator
    # holds up to 16 bytes/cell, so ~50M cells is ~0.8 GB.
    _MAX_DEM_CELLS = 50_000_000

    def _dem_columns(self):
        return {
            UTM_EASTING_COL: pa.float64(),
            UTM_NORTHING_COL: pa.float64(),
            self.depth_col: pa.float32(),
        }

    def _run_dem_export(
        self,
        out_path: Path,
        cell: float,
        agg: str,
        epsg: Optional[int],
        fmt: str,
        chunk_rows: int,
    ) -> None:
        """Two streaming passes: pass 1 finds the UTM extent, pass 2 bins.

        Peak RAM is one record batch plus the grid accumulator, independent
        of the source file size.
        """
        t0 = time.perf_counter()
        try:
            col_types = self._dem_columns()
            include = list(col_types)
            corr = self._correction_snapshot()

            def z_of(batch, lo, hi, sub):
                z = batch.column(self.depth_col).to_numpy(zero_copy_only=False)[sub]
                if corr is not None:
                    z = z + self._row_offsets(corr, lo, hi)[sub]
                return z

            def _open():
                return pacsv.open_csv(
                    str(self.csv_path),
                    read_options=pacsv.ReadOptions(block_size=chunk_rows * 256),
                    convert_options=pacsv.ConvertOptions(
                        include_columns=include,
                        column_types=col_types,
                    ),
                )

            # --- Pass 1: extent over kept, finite points ---------------------
            x_min = y_min = np.inf
            x_max = y_max = -np.inf
            cursor = 0
            kept_seen = 0
            reader = _open()
            for batch in reader:
                n = batch.num_rows
                sub = self.keep_mask[cursor : cursor + n]
                cursor += n
                if sub.any():
                    x = batch.column(UTM_EASTING_COL).to_numpy(zero_copy_only=False)[sub]
                    y = batch.column(UTM_NORTHING_COL).to_numpy(zero_copy_only=False)[sub]
                    z = z_of(batch, cursor - n, cursor, sub)
                    finite = np.isfinite(x) & np.isfinite(y) & np.isfinite(z)
                    if finite.any():
                        xf, yf = x[finite], y[finite]
                        x_min = min(x_min, float(xf.min()))
                        x_max = max(x_max, float(xf.max()))
                        y_min = min(y_min, float(yf.min()))
                        y_max = max(y_max, float(yf.max()))
                        kept_seen += int(finite.sum())
                self.export_state.update(
                    {
                        "progress": 0.45 * (cursor / max(self.n, 1)),
                        "rows_processed": cursor,
                        "elapsed": time.perf_counter() - t0,
                    }
                )

            if cursor != self.n:
                raise RuntimeError(
                    f"Row count mismatch during DEM export: streamed {cursor} "
                    f"rows but dataset has {self.n}. The source CSV may have "
                    "changed since load."
                )
            if kept_seen == 0 or not np.isfinite(x_min):
                raise RuntimeError(
                    "No kept points with valid UTM coordinates to grid."
                )

            acc = dem_module.GridAccumulator(
                x_min=x_min, y_min=y_min, x_max=x_max, y_max=y_max,
                cell=cell, agg=agg,
            )
            if acc.ncells > self._MAX_DEM_CELLS:
                raise RuntimeError(
                    f"Grid would be {acc.ncols} x {acc.nrows} = {acc.ncells:,} "
                    f"cells, over the {self._MAX_DEM_CELLS:,}-cell limit. "
                    f"Increase the cell size (current: {cell:g} m)."
                )

            # --- Pass 2: accumulate ------------------------------------------
            cursor = 0
            reader = _open()
            for batch in reader:
                n = batch.num_rows
                sub = self.keep_mask[cursor : cursor + n]
                cursor += n
                if sub.any():
                    x = batch.column(UTM_EASTING_COL).to_numpy(zero_copy_only=False)[sub]
                    y = batch.column(UTM_NORTHING_COL).to_numpy(zero_copy_only=False)[sub]
                    z = z_of(batch, cursor - n, cursor, sub)
                    acc.add(x, y, z)
                self.export_state.update(
                    {
                        "progress": 0.45 + 0.5 * (cursor / max(self.n, 1)),
                        "rows_processed": cursor,
                        "elapsed": time.perf_counter() - t0,
                    }
                )

            grid = acc.result()
            self.export_state.update({"progress": 0.97, "elapsed": time.perf_counter() - t0})

            out_path = Path(out_path)
            if fmt == "gtiff":
                dem_module.write_geotiff(
                    out_path, grid, acc.xllcorner, acc.yllcorner, cell, epsg,
                )
            elif fmt == "kmz":
                dem_module.write_kmz(
                    out_path, grid, acc.xllcorner, acc.yllcorner, cell, epsg,
                )
            else:
                dem_module.write_asc(out_path, grid, acc.xllcorner, acc.yllcorner, cell)
                dem_module.write_prj(out_path.with_suffix(".prj"), epsg)

            populated = int(getattr(acc, "populated_cells", 0))
            epsg_txt = f"EPSG:{epsg}" if epsg else "no CRS"
            kind = {"gtiff": "GeoTIFF", "kmz": "KMZ"}.get(fmt, "ASCII grid")
            message = (
                f"wrote {kind} {acc.ncols}x{acc.nrows} ({agg}, {cell:g} m, {epsg_txt}), "
                f"{populated:,} filled cells -> {out_path.name} "
                f"in {self._fmt_secs(time.perf_counter() - t0)}"
            )
            self.export_state.update(
                {
                    "phase": "done",
                    "progress": 1.0,
                    "rows_processed": self.n,
                    "rows_written": populated,
                    "elapsed": time.perf_counter() - t0,
                    "message": message,
                }
            )
        except Exception as e:
            self.export_state.update(
                {
                    "phase": "error",
                    "error": str(e),
                    "elapsed": time.perf_counter() - t0,
                }
            )

    @staticmethod
    def _fmt_secs(seconds: float) -> str:
        s = max(0, int(round(seconds)))
        if s < 60:
            return f"{s}s"
        m, s = divmod(s, 60)
        return f"{m}m {s:02d}s"

    # --- Finishing filters (kNN SOR + power-weighted grid median) ---------

    def start_finishing(self, params: dict) -> bool:
        """Kick off a finishing-filter pass on a daemon thread.

        `params` is a dict with at least:
            run_pwg: bool
            run_knn: bool
            pwg_cell, pwg_k, pwg_top_pct: floats
            knn_k: int, knn_m: float, knn_chunk: int

        Returns False if a finishing run is already in flight.
        """
        with self.filter_lock:
            if self.is_filtering():
                return False
            applied: list[str] = []
            if params.get("run_pwg"):
                applied.append("pwg")
            if params.get("run_knn"):
                applied.append("knn")
            self.filter_state = {
                "phase": "running",
                "stage": "starting",
                "progress": 0.0,
                "elapsed": 0.0,
                "applied": applied,
                "removed": 0,
                "kept_before": self.kept_count,
                "kept_after": 0,
                "error": None,
            }
        t = threading.Thread(
            target=self._run_finishing,
            args=(dict(params),),
            daemon=True,
            name="omniscan-finishing",
        )
        t.start()
        return True

    def _run_finishing(self, params: dict) -> None:
        """Worker that runs the selected finishing filters in sequence.

        Operates on a *copy* of the current keep mask so the UI's `keep_mask`
        view (and any concurrent reads) stay consistent until the run
        finishes; the result is then committed via `replace_mask` (which
        pushes the previous state to the undo stack).
        """
        # Local import to keep startup snappy when no finishing is run.
        from . import filters as F

        t0 = time.perf_counter()
        try:
            subset = self.keep_mask.copy()
            applied_labels: list[str] = []

            def make_progress_cb(stage_prefix: str, overall_lo: float, overall_hi: float):
                def cb(stage: str, frac: float) -> None:
                    frac = float(max(0.0, min(1.0, frac)))
                    overall = overall_lo + (overall_hi - overall_lo) * frac
                    self.filter_state.update(
                        {
                            "stage": f"{stage_prefix}: {stage}",
                            "progress": overall,
                            "elapsed": time.perf_counter() - t0,
                        }
                    )
                return cb

            run_pwg = bool(params.get("run_pwg"))
            run_knn = bool(params.get("run_knn"))

            # Allocate progress budget across whichever filters were chosen.
            stages: list[tuple[str, tuple[float, float]]] = []
            if run_pwg and run_knn:
                # kNN dominates by a large margin; give it 85% of the bar.
                stages.append(("pwg", (0.0, 0.15)))
                stages.append(("knn", (0.15, 1.0)))
            elif run_pwg:
                stages.append(("pwg", (0.0, 1.0)))
            elif run_knn:
                stages.append(("knn", (0.0, 1.0)))
            stage_ranges = dict(stages)

            if run_pwg:
                lo, hi = stage_ranges["pwg"]
                self.filter_state.update({"stage": "power-weighted grid", "progress": lo})
                mask_pwg = F.power_weighted_grid_filter(
                    self.east, self.north, self.depth, self.power,
                    cell=float(params.get("pwg_cell", 1.0)),
                    k=float(params.get("pwg_k", 4.0)),
                    top_pct=float(params.get("pwg_top_pct", 50.0)),
                    subset_mask=subset,
                    progress=make_progress_cb("power-weighted grid", lo, hi),
                )
                subset &= mask_pwg
                applied_labels.append(
                    f"PW grid (cell={params.get('pwg_cell', 1.0):g}, "
                    f"k={params.get('pwg_k', 4.0):g}, "
                    f"top={params.get('pwg_top_pct', 50.0):g}%)"
                )

            if run_knn:
                lo, hi = stage_ranges["knn"]
                self.filter_state.update({"stage": "kNN SOR", "progress": lo})
                mask_knn = F.knn_sor(
                    self.east, self.north, self.depth,
                    k=int(params.get("knn_k", 8)),
                    m=float(params.get("knn_m", 3.0)),
                    chunk_size=int(params.get("knn_chunk", 500_000)),
                    subset_mask=subset,
                    progress=make_progress_cb("kNN SOR", lo, hi),
                )
                subset &= mask_knn
                applied_labels.append(
                    f"kNN SOR (k={int(params.get('knn_k', 8))}, "
                    f"m={float(params.get('knn_m', 3.0)):g})"
                )

            kept_before = int(self.filter_state.get("kept_before", 0))
            kept_after = int(subset.sum())
            removed = max(0, kept_before - kept_after)

            self.replace_mask(subset)

            self.filter_state.update(
                {
                    "phase": "done",
                    "stage": "done",
                    "progress": 1.0,
                    "elapsed": time.perf_counter() - t0,
                    "applied": applied_labels,
                    "removed": removed,
                    "kept_after": kept_after,
                }
            )
        except Exception as e:
            self.filter_state.update(
                {
                    "phase": "error",
                    "stage": "error",
                    "error": str(e),
                    "elapsed": time.perf_counter() - t0,
                }
            )


    # --- Contour build / write ------------------------------------------

    def start_contour_build(self, params: dict) -> bool:
        """Kick off a contour-build worker on a daemon thread.

        `params` is a dict of BuildParams field names (see contours.BuildParams).
        Returns False if a contour job is already in flight.
        """
        with self.contour_lock:
            if self.is_contouring():
                return False
            prev_version = int(self.contour_state.get("result_version", 0))
            self.contour_state = {
                "phase": "running",
                "job": "build",
                "stage": "starting",
                "progress": 0.0,
                "elapsed": 0.0,
                "result_version": prev_version,
                "outputs": [],
                "summary": "",
                "error": None,
            }
        t = threading.Thread(
            target=self._run_contour_build,
            args=(dict(params),),
            daemon=True,
            name="omniscan-contour-build",
        )
        t.start()
        return True

    def _ensure_utm(self, progress_cb) -> None:
        """Stream + cache UTM easting/northing offsets and parse the CRS."""
        from . import contours as C

        if self.utm_east is None or self.utm_north is None:
            east, north, e_o, n_o = C.load_utm_columns(
                self.csv_path, self.n, progress=progress_cb
            )
            self.utm_east = east
            self.utm_north = north
            self.utm_east_origin = float(e_o)
            self.utm_north_origin = float(n_o)
        if self.epsg is None:
            proj = C.read_projection_string(self.csv_path)
            self.epsg = int(C.parse_epsg(proj))

    def _run_contour_build(self, params: dict) -> None:
        from . import contours as C

        t0 = time.perf_counter()
        try:
            def progress(stage: str, frac: float) -> None:
                self.contour_state.update(
                    {
                        "stage": stage,
                        "progress": float(max(0.0, min(1.0, frac))),
                        "elapsed": time.perf_counter() - t0,
                    }
                )

            def sub(lo: float, hi: float, prefix: str):
                def cb(stage: str, frac: float) -> None:
                    f = float(max(0.0, min(1.0, frac)))
                    progress(f"{prefix}: {stage}", lo + (hi - lo) * f)
                return cb

            # If UTM columns haven't been streamed yet, budget 25% of the bar
            # for them; otherwise start straight into gridding at 0.
            need_utm = self.utm_east is None or self.utm_north is None
            utm_hi = 0.25 if need_utm else 0.0
            self._ensure_utm(sub(0.0, utm_hi, "load UTM"))

            build_params = C.BuildParams(**{
                k: v for k, v in params.items()
                if k in C.BuildParams.__dataclass_fields__
            })
            result = C.build(
                csv_path=self.csv_path,
                east=self.utm_east,
                north=self.utm_north,
                depth=self.depth,
                keep_mask=self.keep_mask,
                east_origin=self.utm_east_origin,
                north_origin=self.utm_north_origin,
                epsg=self.epsg or 32604,
                params=build_params,
                progress=sub(utm_hi, 1.0, "build"),
            )
            self.contour_result = result
            summary = (
                f"DEM {result.dem.ny}x{result.dem.nx} cells, "
                f"{result.n_major} major + {result.n_minor} minor contours, "
                f"area {int(result.dem.mask.sum()) * (result.dem.cell ** 2):,.0f} m^2"
            )
            with self.contour_lock:
                new_version = int(self.contour_state.get("result_version", 0)) + 1
                self.contour_state.update(
                    {
                        "phase": "done",
                        "stage": "done",
                        "progress": 1.0,
                        "elapsed": time.perf_counter() - t0,
                        "result_version": new_version,
                        "summary": summary,
                    }
                )
        except Exception as e:
            self.contour_state.update(
                {
                    "phase": "error",
                    "stage": "error",
                    "error": str(e),
                    "elapsed": time.perf_counter() - t0,
                }
            )

    def start_contour_write(self, out_dir: Path, params: dict) -> bool:
        """Kick off a contour-write worker on a daemon thread.

        `params` keys:
            format: "gpkg" | "geotiff" | "both"
            include_dem: bool
            base_name: str
            label_positive_depth: bool
            geotiff_*: GeoTiffStyle fields
        """
        if self.contour_result is None:
            return False
        with self.contour_lock:
            if self.is_contouring():
                return False
            prev_version = int(self.contour_state.get("result_version", 0))
            self.contour_state = {
                "phase": "running",
                "job": "write",
                "stage": "starting",
                "progress": 0.0,
                "elapsed": 0.0,
                "result_version": prev_version,
                "outputs": [],
                "summary": "",
                "error": None,
            }
        t = threading.Thread(
            target=self._run_contour_write,
            args=(Path(out_dir), dict(params)),
            daemon=True,
            name="omniscan-contour-write",
        )
        t.start()
        return True

    def _run_contour_write(self, out_dir: Path, params: dict) -> None:
        from . import contours as C

        t0 = time.perf_counter()
        try:
            out_dir.mkdir(parents=True, exist_ok=True)
            result = self.contour_result
            if result is None:
                raise RuntimeError("no contour result to write")

            fmt = str(params.get("format", "gpkg")).lower()
            base_name = str(params.get("base_name") or self.csv_path.stem)
            label_pos = bool(params.get("label_positive_depth", True))
            include_dem = bool(params.get("include_dem", False))

            steps: list[str] = []
            if fmt in ("gpkg", "both"):
                steps.append("gpkg")
            if fmt in ("geotiff", "tif", "both"):
                steps.append("geotiff")
            if include_dem:
                steps.append("asc")
            n_steps = max(1, len(steps))
            outputs: list[dict] = []

            def sub(step_idx: int, prefix: str):
                lo = step_idx / n_steps
                hi = (step_idx + 1) / n_steps
                def cb(stage: str, frac: float) -> None:
                    f = float(max(0.0, min(1.0, frac)))
                    self.contour_state.update(
                        {
                            "stage": f"{prefix}: {stage}",
                            "progress": lo + (hi - lo) * f,
                            "elapsed": time.perf_counter() - t0,
                        }
                    )
                return cb

            for step_idx, step in enumerate(steps):
                if step == "gpkg":
                    p = out_dir / f"{base_name}_contours.gpkg"
                    C.write_geopackage(
                        result, p,
                        label_positive_depth=label_pos,
                        progress=sub(step_idx, "gpkg"),
                    )
                    outputs.append({"path": str(p), "format": "gpkg"})
                elif step == "geotiff":
                    style = C.GeoTiffStyle(
                        resolution_m_per_px=float(params.get("geotiff_resolution", 0.10)),
                        minor_width_px=float(params.get("geotiff_minor_width", 1.0)),
                        major_width_px=float(params.get("geotiff_major_width", 2.5)),
                        label_size_px=int(params.get("geotiff_label_size", 22)),
                        label_spacing_m=float(params.get("geotiff_label_spacing", 40.0)),
                        minor_color=str(params.get("geotiff_minor_color", "#ffd800cc")),
                        major_color=str(params.get("geotiff_major_color", "#00ff00ff")),
                        label_color=str(params.get("geotiff_label_color", "#000000ff")),
                    )
                    p = out_dir / f"{base_name}_contours.tif"
                    C.write_geotiff(
                        result, p, style,
                        label_positive_depth=label_pos,
                        progress=sub(step_idx, "geotiff"),
                    )
                    outputs.append({"path": str(p), "format": "geotiff"})
                elif step == "asc":
                    p = out_dir / f"{base_name}_dem.asc"
                    C.write_ascii_dem(result.dem, result.z_smooth, p, epsg=result.epsg)
                    outputs.append({"path": str(p), "format": "asc"})

            names = ", ".join(Path(o["path"]).name for o in outputs)
            summary = f"wrote {len(outputs)} file(s): {names}"
            with self.contour_lock:
                self.contour_state.update(
                    {
                        "phase": "done",
                        "stage": "done",
                        "progress": 1.0,
                        "elapsed": time.perf_counter() - t0,
                        "outputs": outputs,
                        "summary": summary,
                    }
                )
        except Exception as e:
            self.contour_state.update(
                {
                    "phase": "error",
                    "stage": "error",
                    "error": str(e),
                    "elapsed": time.perf_counter() - t0,
                }
            )


    # --- Vertical corrections (tide + heave) ------------------------------
    #
    # Slow steps (reading ping times, fetching tides, estimating the sonar
    # heave signal, parsing a .BIN) run once on a worker thread and are
    # cached here. `apply_corrections` then turns the cached inputs plus the
    # tab's current settings into per-group offsets and rewrites `depth` in
    # well under a second, so the controls feel live.

    def start_corrections_job(self, job: str, params: Optional[dict] = None) -> None:
        """Queue one slow corrections step (timing | tide | heave | bin).

        Steps run one after another on a single worker thread, so the tab can
        ask for several (e.g. open the tab, then tick Swell) without waiting.
        """
        with self.corr_lock:
            self._corr_queue.append((job, dict(params or {})))
            if self.is_correcting():
                return
            version = int(self.corr_state.get("version", 0))
            self.corr_state = {
                **self._idle_corr_state(),
                "phase": "running",
                "job": job,
                "stage": "starting",
                "version": version,
            }
        threading.Thread(
            target=self._corr_worker, daemon=True, name="omniscan-corrections"
        ).start()

    def _corr_worker(self) -> None:
        t0 = time.perf_counter()
        while True:
            with self.corr_lock:
                if not self._corr_queue:
                    self.corr_state.update(
                        {
                            "phase": "done",
                            "stage": "done",
                            "progress": 1.0,
                            "elapsed": time.perf_counter() - t0,
                            "version": int(self.corr_state.get("version", 0)) + 1,
                        }
                    )
                    return
                job, params = self._corr_queue.pop(0)
                self.corr_state.update({"job": job, "stage": "starting", "progress": 0.0})
            try:
                self._run_corrections_job(job, params)
            except Exception as e:  # surfaced in the tab's status line
                with self.corr_lock:
                    self._corr_queue.clear()
                    self.corr_state.update(
                        {
                            "phase": "error",
                            "stage": "error",
                            "error": str(e) or e.__class__.__name__,
                            "elapsed": time.perf_counter() - t0,
                            "version": int(self.corr_state.get("version", 0)) + 1,
                        }
                    )
                return

    def _ensure_timing(self, progress) -> None:
        from . import timing

        if self.ping_groups is None:
            self.ping_groups = timing.load_ping_groups(
                self.csv_path, self.header, self.ping, progress=progress
            )

    def tide_service(self):
        from . import tides
        from .paths import config_dir

        return tides.TideService(str(config_dir() / "tides"))

    def _run_corrections_job(self, job: str, params: dict) -> None:
        from . import heave as H

        t0 = time.perf_counter()

        def progress(stage: str, frac: float) -> None:
            self.corr_state.update(
                {"stage": stage, "progress": float(frac), "elapsed": time.perf_counter() - t0}
            )

        self._ensure_timing(progress)
        g = self.ping_groups
        if job == "tide":
            if g.lat is None or g.lon is None:
                raise ValueError("This CSV has no latitude/longitude, so online tides can't be looked up.")
            progress("fetching tide data", 0.5)
            self.tide_result = self.tide_service().series_for_log(
                self.csv_path.name,
                g.lat,
                g.lon,
                g.t_start,
                g.t_end,
                prefer_measured=bool(params.get("prefer_measured", True)),
                max_station_km=float(params.get("max_station_km") or 30.0),
                refresh=bool(params.get("refresh", False)),
            )
        elif job == "heave":
            def utm_progress(stage: str, frac: float) -> None:
                progress(stage, 0.2 * frac)

            self._ensure_utm(utm_progress)
            cell = float(params.get("cell") or 1.0)
            self.heave_raw = H.ping_offsets(
                g,
                self.depth_raw,
                self.keep_mask.copy(),
                self.utm_east,
                self.utm_north,
                cell=cell,
                progress=progress,
            )
            self.heave_raw_cell = cell
        elif job == "bin":
            path = Path(str(params.get("path") or "").strip().strip('"')).expanduser()
            if not path.is_file():
                raise ValueError(f"No such file: {path}")
            self.bin_heave = H.load_bin(path, progress=progress)

    def manual_tide_times(self) -> Optional[tuple[float, float]]:
        g = self.ping_groups
        return (g.t_start, g.t_end) if g is not None else None

    def _tide_per_group(self, params: dict) -> tuple[Optional[np.ndarray], dict]:
        """Water level above the chosen datum at each group's time, plus info."""
        g = self.ping_groups
        mode = params.get("tide_mode") or "off"
        if mode == "online":
            res = self.tide_result
            if not res:
                return None, {"message": "fetching tide data..."}
            datum = str(params.get("datum") or "lat")
            offset = (res.get("datums") or {}).get(datum)
            if offset is None:
                return None, {
                    "message": f"The tide station has no {datum.upper()} datum; choose another datum."
                }
            times = np.asarray(res["times"], dtype=float)
            heights = np.asarray(res["heights"], dtype=float)
            level = np.interp(g.t, times, heights)
            station = res.get("station") or {}
            name = station.get("name") if isinstance(station, dict) else station
            dist = station.get("distance_km") if isinstance(station, dict) else None
            info = {
                "mode": "online",
                "datum": datum.upper(),
                "provider": res.get("provider"),
                "station": name,
                "station_id": station.get("id") if isinstance(station, dict) else None,
                "distance_km": dist,
                "product": res.get("product"),
                "approximate": bool(res.get("approximate")),
                "warnings": list(res.get("warnings") or []),
                "attribution": res.get("attribution"),
                "msl_above_datum": float(offset),
                "cached": bool(res.get("cached")),
                "curve_t": times,
                "curve_h": heights + float(offset),
            }
            applied = level + float(offset)
            info["range"] = (float(applied.min()), float(applied.max()))
            if times.size and (times[0] > g.t_start or times[-1] < g.t_end):
                info["warnings"].append("Tide data doesn't cover the whole survey; press Refresh.")
            return level + float(offset), info
        if mode == "manual":
            start = _float_or(params.get("manual_start"), 0.0)
            end = _float_or(params.get("manual_end"), None)
            span = g.t_end - g.t_start
            # As in pingSurvey: the end height is only used past an hour.
            use_end = end is not None and span > 3600
            if use_end:
                tide = start + (end - start) * (g.t - g.t_start) / span
            else:
                tide = np.full(g.n, start)
            warnings = []
            if span > 3600 and end is None:
                warnings.append("Survey is longer than an hour; enter the end height too.")
            info = {
                "mode": "manual",
                "datum": "chart datum",
                "curve_t": np.array([g.t_start, g.t_end]),
                "curve_h": np.array([start, end if use_end else start]),
                "range": (float(tide.min()), float(tide.max())) if tide.size else (start, start),
                "warnings": warnings,
            }
            return tide, info
        return None, {}

    def apply_corrections(self, params: dict) -> dict:
        """Recompute `depth` from the cached inputs and the tab's settings.

        params: tide_mode (off|online|manual), datum, manual_start, manual_end,
        swell (bool), band_s (lo, hi), strength (0-1), use_bin (bool).
        Returns what the tab shows: per-recording stats and plot series.
        """
        with self._apply_lock:   # two quick slider moves must not interleave writes to `depth`
            return self._apply_corrections(params)

    def _apply_corrections(self, params: dict) -> dict:
        from . import heave as H

        out: dict = {"tide": {}, "heave": {}, "stats": [], "series": []}
        g = self.ping_groups
        if g is None:
            return out
        tide, tide_info = self._tide_per_group(params)
        out["tide"] = tide_info

        heave = None
        if params.get("swell") and self.heave_raw is not None:
            band = tuple(params.get("band_s") or H.DEFAULT_BAND_S)
            bin_h = self.bin_heave if params.get("use_bin") else None
            heave, stats, series = H.filter_recordings(
                g, self.heave_raw, band, bin_heave=bin_h,
                strength=float(params.get("strength", 1.0)),
            )
            out["stats"], out["series"] = stats, series
            bin_used = bin_h is not None and any(st.bin_status == "used" for st in stats)
            out["heave"] = {
                "band_s": band,
                "strength": float(params.get("strength", 1.0)),
                "bin": self.bin_heave.name if bin_used else None,
                "cell": self.heave_raw_cell,
            }

        self.group_tide = tide
        self.group_heave = heave
        if tide is None and heave is None:
            if self.depth is not self.depth_raw:
                self.depth[:] = self.depth_raw
            self.corrections_info = {}
            return out
        offset = np.zeros(g.n)
        if tide is not None:
            offset += tide
        if heave is not None:
            offset -= heave
        if self.depth is self.depth_raw:
            self.depth = self.depth_raw.copy()
        np.add(self.depth_raw, g.expand(offset), out=self.depth)

        parts = []
        if tide is not None:
            if tide_info.get("mode") == "online":
                parts.append(
                    f"tide {tide_info.get('provider')} {tide_info.get('station')}, "
                    f"{tide_info.get('datum')}"
                )
            else:
                parts.append("tide manual")
        if heave is not None:
            parts.append("heave " + ("sonar + " + out["heave"]["bin"] if out["heave"].get("bin") else "sonar"))
        if tide is not None:
            datum = tide_info.get("datum")
            alt_col = (
                f"altitude (m above {datum})" if tide_info.get("mode") == "online"
                else "altitude (m above chart datum)"
            )
        else:
            alt_col = "altitude (m above surface, heave corrected)"
        self.corrections_info = {"label": "; ".join(parts), "alt_col": alt_col}
        # Any contour preview built from the old depths is now stale.
        self.contour_result = None
        return out

    def _correction_snapshot(self) -> Optional[dict]:
        """Copy of the applied corrections for a streaming export, or None."""
        if self.ping_groups is None or (self.group_tide is None and self.group_heave is None):
            return None
        g = self.ping_groups
        tide = None if self.group_tide is None else self.group_tide.copy()
        heave = None if self.group_heave is None else self.group_heave.copy()
        info = dict(self.corrections_info)
        cols = []
        if tide is not None:
            cols.append("tide (m)")
        if heave is not None:
            cols.append("heave (m)")
        cols.append(info.get("alt_col", "altitude (corrected)"))
        return {
            "start": g.start,
            "tide": tide,
            "heave": heave,
            "alt_col": info.get("alt_col", "altitude (corrected)"),
            "label": info.get("label", ""),
            "columns": cols,
        }

    @staticmethod
    def _snapshot_groups(corr: dict, lo: int, hi: int) -> np.ndarray:
        return np.searchsorted(corr["start"], np.arange(lo, hi), side="right") - 1

    def _row_offsets(self, corr: dict, lo: int, hi: int) -> np.ndarray:
        """tide - heave for rows [lo, hi)."""
        gi = self._snapshot_groups(corr, lo, hi)
        off = np.zeros(hi - lo)
        if corr["tide"] is not None:
            off += corr["tide"][gi]
        if corr["heave"] is not None:
            off -= corr["heave"][gi]
        return off

    def _add_correction_columns(self, df, corr: dict, lo: int, hi: int, sub: np.ndarray) -> None:
        gi = self._snapshot_groups(corr, lo, hi)[sub]
        off = np.zeros(gi.size)
        if corr["tide"] is not None:
            tide = corr["tide"][gi]
            df["tide (m)"] = np.round(tide, 3)
            off += tide
        if corr["heave"] is not None:
            heave = corr["heave"][gi]
            df["heave (m)"] = np.round(heave, 3)
            off -= heave
        raw = df[self.depth_col].to_numpy(dtype=np.float64, na_value=np.nan)
        df[corr["alt_col"]] = np.round(raw + off, 3)


STATE: Optional[Dataset] = None


def load(csv_path: str | Path) -> Dataset:
    """Load a CSV into the module-level singleton and return it."""
    global STATE
    STATE = Dataset(Path(csv_path))
    return STATE


def get() -> Dataset:
    """Accessor for the loaded dataset; raises if `load()` was not called."""
    if STATE is None:
        raise RuntimeError("Dataset not loaded. Call trimmer.data.load(path) first.")
    return STATE
