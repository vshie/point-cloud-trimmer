"""Contour map generation from the trimmer's kept-point cloud.

Pipeline:
    1. Stream the CSV's UTM easting/northing columns into two float32 arrays
       stored as offsets from a rounded origin (sub-mm precision, ~230 MB
       for both at 28M points).
    2. Grid the kept points onto a DEM: one `np.lexsort((depth, cell_id))`
       and per-cell median/mean/percentile in fully vectorised form.
    3. Detect the surveyed XY footprint: minimum-point occupancy plus a
       binary_closing / fill_holes / connected-component filter.
    4. Fill small NaN gaps by nearest-value (blanked beyond `max_fill_m`)
       and apply a NaN-aware Gaussian smooth.
    5. Trace contours with contourpy on the coverage-masked grid; classify
       each level as minor or major; Douglas-Peucker simplify and drop
       polylines shorter than `min_length_m`.
    6. Write outputs:
       - GeoPackage: `contours_minor`, `contours_major`, and
         `survey_boundary` layers, plus a `layer_styles` table with QML
         (majors thicker + labelled).
       - GeoTIFF: transparent RGBA raster with anti-aliased lines and
         rotated along-line labels; explicit GeoTIFF tag types keep QGIS
         happy (Pillow does not know the private tag types by default).
       - Optional ESRI ASCII DEM sidecar (.asc + .prj) for the raster.

All the coordinate output is in absolute UTM metres, matching the
`easting (UTM m)` / `northing (UTM m)` columns of the source CSV.
"""

from __future__ import annotations

import re
import sqlite3
import struct
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Optional

import numpy as np
import pyarrow as pa
from pyarrow import csv as pacsv
from scipy import ndimage

# UTM column names in the trimmer's CSV schema.
EASTING_UTM_COL = "easting (UTM m)"
NORTHING_UTM_COL = "northing (UTM m)"
PROJECTION_COL = "coordinate projection"

# Origin rounding step: keeps float32 offsets sub-mm across the survey.
_UTM_ORIGIN_ROUND_M = 1000.0

# Progress callback: (stage_label, fraction_in_0_1) -> None.
ProgressFn = Callable[[str, float], None]


# ---------------------------------------------------------------------------
# UTM streaming loader
# ---------------------------------------------------------------------------


def _round_down(x: float, step: float) -> float:
    return float(np.floor(x / step) * step)


def load_utm_columns(
    csv_path: Path,
    n_rows: int,
    progress: Optional[ProgressFn] = None,
) -> tuple[np.ndarray, np.ndarray, float, float]:
    """Stream the UTM easting/northing columns into two float32 arrays.

    Coordinates are stored as offsets from an origin rounded down to the
    nearest 1000 m so float32 keeps sub-mm precision across the ~500 m
    surveys the Omniscan3D produces.

    Returns:
        (east_off, north_off, east_origin, north_origin)
    """
    east = np.empty(n_rows, dtype=np.float32)
    north = np.empty(n_rows, dtype=np.float32)

    reader = pacsv.open_csv(
        str(csv_path),
        # Small blocks read one at a time keep Arrow's read-ahead from
        # buffering gigabytes of text next to the loaded point arrays.
        read_options=pacsv.ReadOptions(block_size=16 * 1024 * 1024, use_threads=False),
        convert_options=pacsv.ConvertOptions(
            include_columns=[EASTING_UTM_COL, NORTHING_UTM_COL],
        ),
    )

    east_origin: Optional[float] = None
    north_origin: Optional[float] = None
    cursor = 0
    if progress:
        progress("loading UTM columns", 0.0)

    for batch in reader:
        b = batch.num_rows
        e64 = batch.column(EASTING_UTM_COL).to_numpy(zero_copy_only=False).astype(
            np.float64, copy=False
        )
        n64 = batch.column(NORTHING_UTM_COL).to_numpy(zero_copy_only=False).astype(
            np.float64, copy=False
        )
        if east_origin is None:
            east_origin = _round_down(float(np.nanmin(e64)), _UTM_ORIGIN_ROUND_M)
            north_origin = _round_down(float(np.nanmin(n64)), _UTM_ORIGIN_ROUND_M)
        east[cursor : cursor + b] = (e64 - east_origin).astype(np.float32)
        north[cursor : cursor + b] = (n64 - north_origin).astype(np.float32)
        cursor += b
        if progress and n_rows > 0:
            progress("loading UTM columns", cursor / n_rows)

    if cursor != n_rows:
        raise RuntimeError(
            f"UTM streaming row count mismatch: got {cursor} rows, expected {n_rows}. "
            "The source CSV may have changed since load."
        )
    if east_origin is None or north_origin is None:
        raise RuntimeError("CSV has no rows; cannot load UTM columns")

    if progress:
        progress("loading UTM columns", 1.0)
    return east, north, float(east_origin), float(north_origin)


def read_projection_string(csv_path: Path) -> str:
    """Read the first value of the `coordinate projection` column."""
    reader = pacsv.open_csv(
        str(csv_path),
        read_options=pacsv.ReadOptions(block_size=1 * 1024 * 1024),
        convert_options=pacsv.ConvertOptions(include_columns=[PROJECTION_COL]),
    )
    for batch in reader:
        vals = batch.column(PROJECTION_COL).to_pylist()
        if vals:
            return str(vals[0])
    return ""


def parse_epsg(projection_str: str) -> int:
    """Parse the trimmer CSV's `coordinate projection` field into an EPSG code.

    Matches `UTM zone <N><N|S>`. Falls back to EPSG:32604 if unparseable.
    """
    if not projection_str:
        return 32604
    m = re.search(r"UTM\s+zone\s+(\d{1,2})\s*([NS])", projection_str, re.IGNORECASE)
    if not m:
        return 32604
    zone = int(m.group(1))
    hemisphere = m.group(2).upper()
    if hemisphere == "N":
        return 32600 + zone
    return 32700 + zone


# ---------------------------------------------------------------------------
# DEM gridding
# ---------------------------------------------------------------------------


@dataclass
class Dem:
    """Grid of signed altitudes in UTM, stored in offset-metre space.

    - `z[iy, ix]` is the aggregated altitude of the cell (float32, NaN
       where no points landed).
    - Row 0 (`iy=0`) is at the SOUTH edge (smallest north).
    - Cell centre for (ix, iy) is at:
        (east_origin + x_min + (ix + 0.5) * cell,
         north_origin + y_min + (iy + 0.5) * cell)
    """

    z: np.ndarray                # (ny, nx) float32
    counts: np.ndarray           # (ny, nx) int32, points per cell
    mask: np.ndarray             # (ny, nx) bool, True where "in survey"
    cell: float
    x_min: float                 # offset-space (metres east of east_origin)
    y_min: float                 # offset-space (metres north of north_origin)
    east_origin: float
    north_origin: float

    @property
    def nx(self) -> int:
        return int(self.z.shape[1])

    @property
    def ny(self) -> int:
        return int(self.z.shape[0])

    @property
    def x_max(self) -> float:
        return self.x_min + self.nx * self.cell

    @property
    def y_max(self) -> float:
        return self.y_min + self.ny * self.cell

    def utm_x_centers(self) -> np.ndarray:
        return self.east_origin + self.x_min + (np.arange(self.nx, dtype=np.float64) + 0.5) * self.cell

    def utm_y_centers(self) -> np.ndarray:
        return self.north_origin + self.y_min + (np.arange(self.ny, dtype=np.float64) + 0.5) * self.cell

    def utm_bounds(self) -> tuple[float, float, float, float]:
        return (
            self.east_origin + self.x_min,
            self.north_origin + self.y_min,
            self.east_origin + self.x_max,
            self.north_origin + self.y_max,
        )

    def content_utm_bounds(self, pad_cells: int = 1) -> tuple[float, float, float, float]:
        """Axis-aligned UTM bounds of cells inside `mask`, plus optional pad.

        Prefer this over `utm_bounds()` for exports: a few spatial outliers
        can inflate the full DEM grid far beyond the real survey footprint.
        """
        if self.mask is None or not self.mask.any():
            return self.utm_bounds()
        ys, xs = np.nonzero(self.mask)
        i0 = max(0, int(xs.min()) - pad_cells)
        i1 = min(self.nx - 1, int(xs.max()) + pad_cells)
        j0 = max(0, int(ys.min()) - pad_cells)
        j1 = min(self.ny - 1, int(ys.max()) + pad_cells)
        return (
            self.east_origin + self.x_min + i0 * self.cell,
            self.north_origin + self.y_min + j0 * self.cell,
            self.east_origin + self.x_min + (i1 + 1) * self.cell,
            self.north_origin + self.y_min + (j1 + 1) * self.cell,
        )

    def crop_to_mask(self, pad_cells: int = 2) -> None:
        """In-place crop of z/counts/mask to the mask bounding box (+ pad).

        Drops empty grid around sparse spatial outliers so GeoTIFF canvases
        and contour work stay sized to the real survey.
        """
        if self.mask is None or not self.mask.any():
            return
        ys, xs = np.nonzero(self.mask)
        i0 = max(0, int(xs.min()) - pad_cells)
        i1 = min(self.nx - 1, int(xs.max()) + pad_cells)
        j0 = max(0, int(ys.min()) - pad_cells)
        j1 = min(self.ny - 1, int(ys.max()) + pad_cells)
        if i0 == 0 and j0 == 0 and i1 == self.nx - 1 and j1 == self.ny - 1:
            return
        self.z = np.ascontiguousarray(self.z[j0 : j1 + 1, i0 : i1 + 1])
        self.counts = np.ascontiguousarray(self.counts[j0 : j1 + 1, i0 : i1 + 1])
        self.mask = np.ascontiguousarray(self.mask[j0 : j1 + 1, i0 : i1 + 1])
        self.x_min = float(self.x_min + i0 * self.cell)
        self.y_min = float(self.y_min + j0 * self.cell)


def build_dem(
    east: np.ndarray,
    north: np.ndarray,
    depth: np.ndarray,
    keep_mask: np.ndarray,
    east_origin: float,
    north_origin: float,
    cell: float,
    agg: str = "median",
    percentile: float = 50.0,
    progress: Optional[ProgressFn] = None,
) -> Dem:
    """Grid the kept, finite points into a DEM.

    Uses a single lexsort on ``(depth, cell_id)`` so each cell becomes a
    contiguous, internally sorted run in `z_sorted`; per-cell median /
    mean / percentile is then vectorised via start offsets and run counts.
    """
    if cell <= 0:
        raise ValueError("cell must be > 0")

    if progress:
        progress("selecting points", 0.0)

    active = keep_mask & np.isfinite(east) & np.isfinite(north) & np.isfinite(depth)
    if not active.any():
        raise RuntimeError("No points to grid; keep-mask is empty (or all non-finite)")

    e = east[active]
    n = north[active]
    z = depth[active].astype(np.float32, copy=False)

    x_min = float(np.floor(float(e.min()) / cell) * cell)
    y_min = float(np.floor(float(n.min()) / cell) * cell)
    x_max = float(np.ceil((float(e.max()) + 1e-6) / cell) * cell)
    y_max = float(np.ceil((float(n.max()) + 1e-6) / cell) * cell)

    nx = max(1, int(round((x_max - x_min) / cell)))
    ny = max(1, int(round((y_max - y_min) / cell)))

    if progress:
        progress("gridding: indexing", 0.05)

    ix = np.floor((e - x_min) / cell).astype(np.int32)
    iy = np.floor((n - y_min) / cell).astype(np.int32)
    np.clip(ix, 0, nx - 1, out=ix)
    np.clip(iy, 0, ny - 1, out=iy)

    cell_id = iy.astype(np.int64) * np.int64(nx) + ix.astype(np.int64)

    if progress:
        progress("gridding: lexsort", 0.15)
    order = np.lexsort((z, cell_id))
    cell_sorted = cell_id[order]
    z_sorted = z[order]

    if progress:
        progress("gridding: aggregate", 0.55)

    # Group boundaries: starts[k] .. starts[k+1] is the k-th cell's sorted run.
    change = np.concatenate(([True], cell_sorted[1:] != cell_sorted[:-1]))
    starts = np.flatnonzero(change).astype(np.int64)
    ends = np.concatenate((starts[1:], [np.int64(cell_sorted.size)]))
    counts_grp = (ends - starts).astype(np.int64)
    cell_of_grp = cell_sorted[starts]

    if agg == "median":
        # Runs are sorted, so median = 0.5 * (z[start+(c-1)//2] + z[start+c//2]).
        c_lo = (counts_grp - 1) // 2
        c_hi = counts_grp // 2
        vals_lo = z_sorted[starts + c_lo]
        vals_hi = z_sorted[starts + c_hi]
        cell_vals = 0.5 * (vals_lo.astype(np.float32) + vals_hi.astype(np.float32))
    elif agg == "mean":
        sums = np.add.reduceat(z_sorted.astype(np.float64), starts)
        cell_vals = (sums / counts_grp).astype(np.float32)
    elif agg == "percentile":
        p = float(np.clip(percentile, 0.0, 100.0))
        idx_within = np.round(p / 100.0 * (counts_grp - 1).astype(np.float64)).astype(np.int64)
        cell_vals = z_sorted[starts + idx_within].astype(np.float32)
    else:
        raise ValueError(f"unknown agg: {agg!r}")

    z_grid = np.full((ny, nx), np.nan, dtype=np.float32)
    counts_grid = np.zeros((ny, nx), dtype=np.int32)

    iy_grp = (cell_of_grp // np.int64(nx)).astype(np.int64)
    ix_grp = (cell_of_grp % np.int64(nx)).astype(np.int64)
    z_grid[iy_grp, ix_grp] = cell_vals
    counts_grid[iy_grp, ix_grp] = counts_grp.astype(np.int32)

    if progress:
        progress("gridding", 1.0)

    return Dem(
        z=z_grid,
        counts=counts_grid,
        mask=counts_grid > 0,
        cell=float(cell),
        x_min=x_min,
        y_min=y_min,
        east_origin=float(east_origin),
        north_origin=float(north_origin),
    )


# ---------------------------------------------------------------------------
# Boundary detection
# ---------------------------------------------------------------------------


def _disk_structuring_element(radius: int) -> np.ndarray:
    r = max(1, int(radius))
    y, x = np.ogrid[-r : r + 1, -r : r + 1]
    return (x * x + y * y) <= r * r


def detect_boundary(
    dem: Dem,
    min_pts_per_cell: int = 3,
    gap_bridge_m: float = 1.0,
    fill_holes: bool = True,
    min_region_m2: float = 25.0,
    progress: Optional[ProgressFn] = None,
) -> np.ndarray:
    """Auto-detect the surveyed XY footprint from per-cell point counts.

    Returns a boolean (ny, nx) mask, True where the DEM should be
    considered "in survey". Also assigns the mask back to `dem.mask`.

    Pipeline:
      1. occupied = counts >= min_pts_per_cell
      2. binary_closing to bridge gaps between survey lines
      3. optional binary_fill_holes to close nadir gaps
      4. label connected components; drop any smaller than min_region_m2
    """
    if progress:
        progress("boundary: min-points occupancy", 0.0)
    occupied = dem.counts >= int(max(1, min_pts_per_cell))

    if progress:
        progress("boundary: closing gaps", 0.2)
    bridge_cells = max(1, int(round(max(gap_bridge_m, 0.0) / max(dem.cell, 1e-6))))
    struct = _disk_structuring_element(bridge_cells)
    closed = ndimage.binary_closing(occupied, structure=struct)

    if fill_holes:
        if progress:
            progress("boundary: fill holes", 0.5)
        closed = ndimage.binary_fill_holes(closed)

    if progress:
        progress("boundary: connected components", 0.7)
    labels, n_lab = ndimage.label(closed)
    if n_lab == 0:
        raise RuntimeError("Boundary detection: no occupied cells")

    counts = np.bincount(labels.ravel())
    area_per_cell = dem.cell * dem.cell
    min_cells = int(np.ceil(max(min_region_m2, 0.0) / area_per_cell))
    keep_labels = np.zeros(n_lab + 1, dtype=bool)
    keep_labels[1:] = counts[1:] >= min_cells
    survivors = keep_labels[labels]

    if not survivors.any():
        raise RuntimeError(
            "Boundary detection: all connected components were smaller than "
            f"min_region_m2={min_region_m2} m^2. "
            "Reduce it, or reduce min_pts_per_cell."
        )

    dem.mask = survivors
    if progress:
        progress("boundary", 1.0)
    return survivors


def boundary_polygons(dem: Dem) -> list[np.ndarray]:
    """Trace the coverage mask's outline as UTM polygons.

    Runs contourpy on the float coverage mask at level 0.5. Returned
    polygons are in absolute UTM easting/northing.
    """
    import contourpy

    if not dem.mask.any():
        return []
    xs = dem.utm_x_centers()
    ys = dem.utm_y_centers()
    z = dem.mask.astype(np.float32)
    cg = contourpy.contour_generator(
        x=xs, y=ys, z=z, line_type=contourpy.LineType.Separate
    )
    polys: list[np.ndarray] = []
    for xy in cg.lines(0.5):
        xy = np.asarray(xy, dtype=np.float64)
        if xy.shape[0] >= 3:
            polys.append(xy)
    return polys


# ---------------------------------------------------------------------------
# Fill and smooth
# ---------------------------------------------------------------------------


def fill_and_smooth(
    dem: Dem,
    max_fill_m: float = 1.5,
    smooth_sigma_m: float = 1.0,
    progress: Optional[ProgressFn] = None,
) -> np.ndarray:
    """Return a smoothed float32 grid (`dem.mask` extent), NaN outside it."""
    if progress:
        progress("fill: EDT", 0.0)

    z = dem.z.copy()
    valid_cell = np.isfinite(z)
    if not valid_cell.any():
        raise RuntimeError("DEM has no finite cells; cannot fill/smooth")

    dist_cells, indices = ndimage.distance_transform_edt(~valid_cell, return_indices=True)
    nn_iy = indices[0]
    nn_ix = indices[1]
    filled = z[nn_iy, nn_ix]
    max_cells = max_fill_m / dem.cell if dem.cell > 0 else 0.0
    fillable = dist_cells <= max_cells
    z_filled = np.where(valid_cell, z, np.where(fillable, filled, np.nan))

    if progress:
        progress("smooth: NaN-aware gaussian", 0.5)
    inside = dem.mask & np.isfinite(z_filled)
    if smooth_sigma_m > 0 and dem.cell > 0:
        sigma_cells = smooth_sigma_m / dem.cell
        w = inside.astype(np.float64)
        zw = np.where(inside, z_filled.astype(np.float64), 0.0)
        num = ndimage.gaussian_filter(zw, sigma=sigma_cells, mode="nearest")
        den = ndimage.gaussian_filter(w, sigma=sigma_cells, mode="nearest")
        with np.errstate(invalid="ignore", divide="ignore"):
            z_smooth = np.where(den > 1e-6, num / den, np.nan)
    else:
        z_smooth = np.where(inside, z_filled, np.nan)

    z_smooth = np.where(dem.mask, z_smooth, np.nan)
    if progress:
        progress("fill+smooth", 1.0)
    return z_smooth.astype(np.float32)


# ---------------------------------------------------------------------------
# Contour generation
# ---------------------------------------------------------------------------


@dataclass
class ContourLine:
    """One contour polyline in absolute UTM easting/northing."""

    level: float          # signed altitude in m (matches altitude (m) sign)
    is_major: bool
    xy: np.ndarray        # (n, 2)


def _rdp_simplify(xy: np.ndarray, tol: float) -> np.ndarray:
    """Iterative Douglas-Peucker; preserves endpoints (and thus closed rings)."""
    n = xy.shape[0]
    if n <= 2 or tol <= 0:
        return xy
    keep = np.zeros(n, dtype=bool)
    keep[0] = True
    keep[-1] = True

    stack: list[tuple[int, int]] = [(0, n - 1)]
    tol_sq = tol * tol
    while stack:
        i0, i1 = stack.pop()
        if i1 - i0 < 2:
            continue
        p0 = xy[i0]
        p1 = xy[i1]
        seg = p1 - p0
        seg_len_sq = float(seg[0] * seg[0] + seg[1] * seg[1])
        v = xy[i0 + 1 : i1] - p0
        if seg_len_sq < 1e-12:
            dist_sq = v[:, 0] ** 2 + v[:, 1] ** 2
        else:
            t = (v[:, 0] * seg[0] + v[:, 1] * seg[1]) / seg_len_sq
            proj_x = p0[0] + t * seg[0]
            proj_y = p0[1] + t * seg[1]
            dx = xy[i0 + 1 : i1, 0] - proj_x
            dy = xy[i0 + 1 : i1, 1] - proj_y
            dist_sq = dx * dx + dy * dy
        if dist_sq.size == 0:
            continue
        k_local = int(np.argmax(dist_sq))
        if float(dist_sq[k_local]) <= tol_sq:
            continue
        k = i0 + 1 + k_local
        keep[k] = True
        stack.append((i0, k))
        stack.append((k, i1))
    return xy[keep]


def _polyline_length(xy: np.ndarray) -> float:
    if xy.shape[0] < 2:
        return 0.0
    d = np.diff(xy, axis=0)
    return float(np.hypot(d[:, 0], d[:, 1]).sum())


def generate_contours(
    dem: Dem,
    z_smooth: np.ndarray,
    minor_interval: float,
    major_interval: float,
    simplify_tol_m: float = 0.15,
    min_length_m: float = 5.0,
    progress: Optional[ProgressFn] = None,
) -> list[ContourLine]:
    """Trace contours on `z_smooth`, restricted to `dem.mask`.

    Levels step by `minor_interval` over the DEM's actual altitude range;
    a level is "major" when its index is a multiple of
    `major_interval / minor_interval` (validated as an integer ratio).
    """
    import contourpy

    if minor_interval <= 0:
        raise ValueError("minor_interval must be > 0")
    if major_interval <= 0:
        raise ValueError("major_interval must be > 0")

    ratio = major_interval / minor_interval
    ratio_int = int(round(ratio))
    if abs(ratio - ratio_int) > 1e-4 or ratio_int < 1:
        raise ValueError(
            f"major_interval ({major_interval}) must be a positive integer "
            f"multiple of minor_interval ({minor_interval})"
        )

    finite = np.isfinite(z_smooth) & dem.mask
    if not finite.any():
        return []
    zmin = float(np.nanmin(z_smooth[finite]))
    zmax = float(np.nanmax(z_smooth[finite]))

    k_lo = int(np.ceil(zmin / minor_interval))
    k_hi = int(np.floor(zmax / minor_interval))
    if k_hi < k_lo:
        return []

    xs_utm = dem.utm_x_centers()
    ys_utm = dem.utm_y_centers()

    if progress:
        progress("tracing contours", 0.0)

    # contourpy uses NaN in z as the "no data" sentinel.
    z_for_cg = np.where(finite, z_smooth, np.nan).astype(np.float64)
    cg = contourpy.contour_generator(
        x=xs_utm,
        y=ys_utm,
        z=z_for_cg,
        line_type=contourpy.LineType.Separate,
    )

    lines: list[ContourLine] = []
    n_levels = k_hi - k_lo + 1
    for i, k in enumerate(range(k_lo, k_hi + 1)):
        level = k * minor_interval
        is_major = (k % ratio_int) == 0
        for xy in cg.lines(level) or []:
            xy = np.asarray(xy, dtype=np.float64)
            if xy.shape[0] < 2:
                continue
            if simplify_tol_m > 0:
                xy = _rdp_simplify(xy, simplify_tol_m)
            if _polyline_length(xy) < min_length_m:
                continue
            lines.append(ContourLine(level=level, is_major=is_major, xy=xy))
        if progress:
            progress("tracing contours", (i + 1) / max(1, n_levels))

    return lines


@dataclass
class ContourResult:
    dem: Dem
    z_smooth: np.ndarray
    lines: list[ContourLine]
    boundary: list[np.ndarray]
    minor_interval: float
    major_interval: float
    epsg: int
    csv_path: Path
    params: dict = field(default_factory=dict)

    @property
    def n_minor(self) -> int:
        return sum(1 for L in self.lines if not L.is_major)

    @property
    def n_major(self) -> int:
        return sum(1 for L in self.lines if L.is_major)

    def utm_bounds(self) -> tuple[float, float, float, float]:
        return self.dem.utm_bounds()


# ---------------------------------------------------------------------------
# EPSG WKT (WGS 84 / UTM only; the trimmer's schema)
# ---------------------------------------------------------------------------


def _epsg_wgs84_wkt() -> str:
    return (
        'GEOGCS["WGS 84",'
        'DATUM["WGS_1984",'
        'SPHEROID["WGS 84",6378137,298.257223563,AUTHORITY["EPSG","7030"]],'
        'AUTHORITY["EPSG","6326"]],'
        'PRIMEM["Greenwich",0,AUTHORITY["EPSG","8901"]],'
        'UNIT["degree",0.0174532925199433,AUTHORITY["EPSG","9122"]],'
        'AUTHORITY["EPSG","4326"]]'
    )


def epsg_wkt(epsg: int) -> str:
    """WKT1 for the standard WGS 84 / UTM zone EPSG codes (326NN / 327NN)."""
    if 32601 <= epsg <= 32660:
        zone = epsg - 32600
        hemi_n = True
    elif 32701 <= epsg <= 32760:
        zone = epsg - 32700
        hemi_n = False
    else:
        raise ValueError(f"Unsupported EPSG for WKT: {epsg}")
    central_meridian = zone * 6 - 183
    false_northing = 0 if hemi_n else 10000000
    hemi = "N" if hemi_n else "S"
    return (
        f'PROJCS["WGS 84 / UTM zone {zone}{hemi}",'
        'GEOGCS["WGS 84",'
        'DATUM["WGS_1984",'
        'SPHEROID["WGS 84",6378137,298.257223563,AUTHORITY["EPSG","7030"]],'
        'AUTHORITY["EPSG","6326"]],'
        'PRIMEM["Greenwich",0,AUTHORITY["EPSG","8901"]],'
        'UNIT["degree",0.0174532925199433,AUTHORITY["EPSG","9122"]],'
        'AUTHORITY["EPSG","4326"]],'
        'PROJECTION["Transverse_Mercator"],'
        'PARAMETER["latitude_of_origin",0],'
        f'PARAMETER["central_meridian",{central_meridian}],'
        'PARAMETER["scale_factor",0.9996],'
        'PARAMETER["false_easting",500000],'
        f'PARAMETER["false_northing",{false_northing}],'
        'UNIT["metre",1,AUTHORITY["EPSG","9001"]],'
        'AXIS["Easting",EAST],AXIS["Northing",NORTH],'
        f'AUTHORITY["EPSG","{epsg}"]]'
    )


# ---------------------------------------------------------------------------
# GeoPackage writer (stdlib sqlite3, no GDAL)
# ---------------------------------------------------------------------------

GPKG_APPLICATION_ID = 0x47504B47  # 'GPKG'
GPKG_USER_VERSION = 10300         # 1.3.0

_WKB_LE = 1
_WKB_LINESTRING = 2
_WKB_POLYGON = 3


def _wkb_linestring(xy: np.ndarray) -> bytes:
    n = xy.shape[0]
    header = struct.pack("<BII", _WKB_LE, _WKB_LINESTRING, n)
    body = xy.astype("<f8", copy=False).tobytes()
    return header + body


def _wkb_polygon(rings: list[np.ndarray]) -> bytes:
    parts = [struct.pack("<BII", _WKB_LE, _WKB_POLYGON, len(rings))]
    for r in rings:
        if r.shape[0] < 4 or not (r[0, 0] == r[-1, 0] and r[0, 1] == r[-1, 1]):
            r = np.vstack([r, r[:1]])
        parts.append(struct.pack("<I", r.shape[0]))
        parts.append(r.astype("<f8", copy=False).tobytes())
    return b"".join(parts)


def _gpkg_geom(
    wkb: bytes,
    srs_id: int,
    envelope: Optional[tuple[float, float, float, float]] = None,
) -> bytes:
    """Wrap a WKB blob in a GeoPackage geometry header.

    Header (8 bytes): 'G','P', version=0, flags, int32 srs_id (LE).
    flags: byte order LE (bit 0=1), envelope xy present (bits 1-3 = 001) if provided.
    """
    if envelope is None:
        flags = 0x01
        env_bytes = b""
    else:
        flags = 0x01 | (1 << 1)
        env_bytes = struct.pack("<dddd", envelope[0], envelope[2], envelope[1], envelope[3])
    header = struct.pack("<ccBBi", b"G", b"P", 0, flags, int(srs_id))
    return header + env_bytes + wkb


def _init_gpkg(conn: sqlite3.Connection, epsg: int) -> None:
    cur = conn.cursor()
    cur.execute(f"PRAGMA application_id = {GPKG_APPLICATION_ID};")
    cur.execute(f"PRAGMA user_version = {GPKG_USER_VERSION};")
    cur.executescript(
        """
        CREATE TABLE IF NOT EXISTS gpkg_spatial_ref_sys (
            srs_name TEXT NOT NULL,
            srs_id INTEGER NOT NULL PRIMARY KEY,
            organization TEXT NOT NULL,
            organization_coordsys_id INTEGER NOT NULL,
            definition TEXT NOT NULL,
            description TEXT
        );
        CREATE TABLE IF NOT EXISTS gpkg_contents (
            table_name TEXT NOT NULL PRIMARY KEY,
            data_type TEXT NOT NULL,
            identifier TEXT UNIQUE,
            description TEXT DEFAULT '',
            last_change DATETIME NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ','now')),
            min_x DOUBLE,
            min_y DOUBLE,
            max_x DOUBLE,
            max_y DOUBLE,
            srs_id INTEGER,
            CONSTRAINT fk_gc_r_srs_id FOREIGN KEY (srs_id) REFERENCES gpkg_spatial_ref_sys(srs_id)
        );
        CREATE TABLE IF NOT EXISTS gpkg_geometry_columns (
            table_name TEXT NOT NULL,
            column_name TEXT NOT NULL,
            geometry_type_name TEXT NOT NULL,
            srs_id INTEGER NOT NULL,
            z TINYINT NOT NULL,
            m TINYINT NOT NULL,
            CONSTRAINT pk_geom_cols PRIMARY KEY (table_name, column_name),
            CONSTRAINT uk_gc_table_name UNIQUE (table_name),
            CONSTRAINT fk_gc_tn FOREIGN KEY (table_name) REFERENCES gpkg_contents(table_name),
            CONSTRAINT fk_gc_srs FOREIGN KEY (srs_id) REFERENCES gpkg_spatial_ref_sys (srs_id)
        );
        """
    )
    rows = [
        (
            "Undefined cartesian SRS",
            -1, "NONE", -1, "undefined",
            "undefined cartesian coordinate reference system",
        ),
        (
            "Undefined geographic SRS",
            0, "NONE", 0, "undefined",
            "undefined geographic coordinate reference system",
        ),
        (
            "WGS 84 geodetic",
            4326, "EPSG", 4326, _epsg_wgs84_wkt(),
            "longitude/latitude in decimal degrees on the WGS 84 spheroid",
        ),
        (
            f"WGS 84 / UTM (EPSG:{epsg})",
            epsg, "EPSG", epsg, epsg_wkt(epsg),
            f"WGS 84 / UTM projection (EPSG:{epsg})",
        ),
    ]
    cur.executemany(
        "INSERT OR REPLACE INTO gpkg_spatial_ref_sys "
        "(srs_name, srs_id, organization, organization_coordsys_id, definition, description) "
        "VALUES (?, ?, ?, ?, ?, ?)",
        rows,
    )
    conn.commit()


def _add_feature_table(
    conn: sqlite3.Connection,
    table_name: str,
    geometry_type: str,
    srs_id: int,
    fields: list[tuple[str, str]],
    bounds: tuple[float, float, float, float],
    identifier: str,
) -> None:
    cur = conn.cursor()
    field_sql = ",\n".join(f'"{name}" {sqltype}' for name, sqltype in fields)
    cur.execute(
        f'CREATE TABLE "{table_name}" (\n'
        "  fid INTEGER PRIMARY KEY AUTOINCREMENT,\n"
        "  geom BLOB,\n"
        f"  {field_sql}\n"
        ");"
    )
    cur.execute(
        "INSERT INTO gpkg_contents "
        "(table_name, data_type, identifier, description, min_x, min_y, max_x, max_y, srs_id) "
        "VALUES (?, 'features', ?, ?, ?, ?, ?, ?, ?)",
        (table_name, identifier, identifier,
         bounds[0], bounds[1], bounds[2], bounds[3], srs_id),
    )
    cur.execute(
        "INSERT INTO gpkg_geometry_columns "
        "(table_name, column_name, geometry_type_name, srs_id, z, m) "
        "VALUES (?, 'geom', ?, ?, 0, 0)",
        (table_name, geometry_type, srs_id),
    )


def _init_layer_styles(conn: sqlite3.Connection) -> None:
    conn.executescript(
        """
        CREATE TABLE IF NOT EXISTS layer_styles (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            f_table_catalog TEXT,
            f_table_schema TEXT,
            f_table_name TEXT,
            f_geometry_column TEXT,
            styleName TEXT,
            styleQML TEXT,
            styleSLD TEXT,
            useAsDefault BOOLEAN,
            description TEXT,
            owner TEXT,
            ui TEXT,
            update_time TIMESTAMP DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ','now'))
        );
        """
    )


def _insert_layer_style(
    conn: sqlite3.Connection, table_name: str, style_name: str, qml: str
) -> None:
    conn.execute(
        "INSERT INTO layer_styles "
        "(f_table_catalog, f_table_schema, f_table_name, f_geometry_column, "
        "styleName, styleQML, styleSLD, useAsDefault, description, owner, ui) "
        "VALUES ('', '', ?, 'geom', ?, ?, '', 1, ?, '', '')",
        (table_name, style_name, qml, f"Default style for {table_name}"),
    )


# Line QML template used for both minor and major contour layers.
# `color` is 'R,G,B,A' (0-255) and `width` is in millimetres.
# The label section is only emitted for the major layer.
_QML_LINE_TEMPLATE = """<!DOCTYPE qgis PUBLIC 'http://mrcc.com/qgis.dtd' 'SYSTEM'>
<qgis version="3.28.0" styleCategories="Symbology|Labeling">
  <renderer-v2 type="singleSymbol" symbollevels="0" forceraster="0">
    <symbols>
      <symbol name="0" type="line" alpha="1" clip_to_extent="1" force_rhr="0">
        <layer class="SimpleLine" locked="0" pass="0" enabled="1">
          <Option type="Map">
            <Option name="line_color" type="QString" value="{color}"/>
            <Option name="line_style" type="QString" value="solid"/>
            <Option name="line_width" type="QString" value="{width}"/>
            <Option name="line_width_unit" type="QString" value="MM"/>
            <Option name="capstyle" type="QString" value="round"/>
            <Option name="joinstyle" type="QString" value="round"/>
            <Option name="use_custom_dash" type="QString" value="0"/>
            <Option name="draw_inside_polygon" type="QString" value="0"/>
          </Option>
          <prop k="line_color" v="{color}"/>
          <prop k="line_style" v="solid"/>
          <prop k="line_width" v="{width}"/>
          <prop k="line_width_unit" v="MM"/>
          <prop k="capstyle" v="round"/>
          <prop k="joinstyle" v="round"/>
        </layer>
      </symbol>
    </symbols>
  </renderer-v2>
{labeling}
  <blendMode>0</blendMode>
  <featureBlendMode>0</featureBlendMode>
  <layerOpacity>1</layerOpacity>
</qgis>
"""


_QML_LABELING = """  <labeling type="simple">
    <settings calloutType="simple">
      <text-style fieldName="label" isExpression="0" fontFamily="Arial"
        fontSize="9" fontSizeUnit="Point" textColor="{label_color}"
        fontWeight="50" fontItalic="0" fontStrikeout="0" fontUnderline="0">
        <text-buffer bufferDraw="1" bufferSize="1.0" bufferSizeUnits="MM"
          bufferColor="255,255,255,220" bufferOpacity="1" bufferJoinStyle="128"/>
      </text-style>
      <text-format placeDirectionSymbol="0" decimals="1" plussign="0"/>
      <placement placement="2" placementFlags="10" repeatDistance="60"
        repeatDistanceUnit="MapUnit" labelOffsetFromLine="1"
        offsetType="0" distUnits="MM"/>
      <rendering scaleVisibility="0" fontLimitPixelSize="0" drawLabels="1"
        obstacle="1" mergeLines="1" upsidedownLabels="0"/>
      <dd_properties>
        <Option type="Map">
          <Option name="name" type="QString" value=""/>
          <Option name="properties"/>
          <Option name="type" type="QString" value="collection"/>
        </Option>
      </dd_properties>
    </settings>
  </labeling>
"""


_QML_POLYGON_TEMPLATE = """<!DOCTYPE qgis PUBLIC 'http://mrcc.com/qgis.dtd' 'SYSTEM'>
<qgis version="3.28.0" styleCategories="Symbology">
  <renderer-v2 type="singleSymbol" symbollevels="0" forceraster="0">
    <symbols>
      <symbol name="0" type="fill" alpha="1" clip_to_extent="1" force_rhr="0">
        <layer class="SimpleFill" locked="0" pass="0" enabled="1">
          <Option type="Map">
            <Option name="color" type="QString" value="255,255,255,0"/>
            <Option name="outline_color" type="QString" value="20,120,200,255"/>
            <Option name="outline_style" type="QString" value="dash"/>
            <Option name="outline_width" type="QString" value="0.4"/>
            <Option name="outline_width_unit" type="QString" value="MM"/>
            <Option name="style" type="QString" value="no"/>
          </Option>
          <prop k="color" v="255,255,255,0"/>
          <prop k="outline_color" v="20,120,200,255"/>
          <prop k="outline_style" v="dash"/>
          <prop k="outline_width" v="0.4"/>
          <prop k="outline_width_unit" v="MM"/>
          <prop k="style" v="no"/>
        </layer>
      </symbol>
    </symbols>
  </renderer-v2>
</qgis>
"""


def _qml_for_lines(
    color: str, width: str, with_labels: bool, label_color: str = "40,20,10,255"
) -> str:
    labeling = _QML_LABELING.format(label_color=label_color) if with_labels else ""
    return _QML_LINE_TEMPLATE.format(color=color, width=width, labeling=labeling)


def write_geopackage(
    result: ContourResult,
    out_path: Path,
    label_positive_depth: bool = True,
    progress: Optional[ProgressFn] = None,
) -> Path:
    """Write the ContourResult as a drag-and-drop QGIS GeoPackage.

    Layers:
      - contours_minor : LineString, fields (elev, depth, label_val, label)
      - contours_major : LineString, fields (elev, depth, label_val, label)
      - survey_boundary: Polygon, single feature with the coverage polygons

    The `layer_styles` table receives QML that renders majors thicker and
    labels them; minors thin and unlabelled; boundary as a dashed outline.
    """
    out_path = Path(out_path)
    if out_path.exists():
        out_path.unlink()

    epsg = result.epsg
    b = result.utm_bounds()

    conn = sqlite3.connect(str(out_path))
    try:
        _init_gpkg(conn, epsg)

        minor_fields = [
            ("elev", "DOUBLE"),
            ("depth", "DOUBLE"),
            ("label_val", "DOUBLE"),
            ("label", "TEXT"),
            ("interval", "DOUBLE"),
            ("kind", "TEXT"),
        ]
        _add_feature_table(
            conn, "contours_minor", "LINESTRING", epsg,
            minor_fields, b, "Minor contours",
        )
        _add_feature_table(
            conn, "contours_major", "LINESTRING", epsg,
            minor_fields, b, "Major contours",
        )
        _add_feature_table(
            conn, "survey_boundary", "POLYGON", epsg,
            [("source", "TEXT"), ("area_m2", "DOUBLE")],
            b, "Survey boundary",
        )

        cur = conn.cursor()
        n_lines = len(result.lines)
        for i, L in enumerate(result.lines):
            depth_val = -L.level  # depth is positive downward
            label_val = depth_val if label_positive_depth else L.level
            label = f"{label_val:.1f}"
            xs = L.xy[:, 0]
            ys = L.xy[:, 1]
            env = (
                float(xs.min()), float(ys.min()),
                float(xs.max()), float(ys.max()),
            )
            blob = _gpkg_geom(_wkb_linestring(L.xy), epsg, envelope=env)
            table = "contours_major" if L.is_major else "contours_minor"
            cur.execute(
                f'INSERT INTO "{table}" (geom, elev, depth, label_val, label, "interval", kind) '
                "VALUES (?, ?, ?, ?, ?, ?, ?)",
                (
                    blob, float(L.level), float(depth_val), float(label_val), label,
                    float(result.major_interval if L.is_major else result.minor_interval),
                    "major" if L.is_major else "minor",
                ),
            )
            if progress and (i % 200 == 0):
                progress("gpkg: writing lines", i / max(1, n_lines))

        if result.boundary:
            area_m2 = 0.0
            for r in result.boundary:
                # Shoelace, treating each polyline as a closed ring.
                if r.shape[0] >= 3:
                    xs = r[:, 0]
                    ys = r[:, 1]
                    area_m2 += 0.5 * abs(
                        float(np.dot(xs, np.roll(ys, -1)) - np.dot(ys, np.roll(xs, -1)))
                    )
            xs_all = np.concatenate([r[:, 0] for r in result.boundary])
            ys_all = np.concatenate([r[:, 1] for r in result.boundary])
            env = (
                float(xs_all.min()), float(ys_all.min()),
                float(xs_all.max()), float(ys_all.max()),
            )
            blob = _gpkg_geom(_wkb_polygon(result.boundary), epsg, envelope=env)
            cur.execute(
                'INSERT INTO "survey_boundary" (geom, source, area_m2) VALUES (?, ?, ?)',
                (blob, str(result.csv_path.name), float(area_m2)),
            )

        _init_layer_styles(conn)
        _insert_layer_style(
            conn, "contours_minor", "trimmer_minor",
            _qml_for_lines(color="139,105,20,180", width="0.15", with_labels=False),
        )
        _insert_layer_style(
            conn, "contours_major", "trimmer_major",
            _qml_for_lines(
                color="94,42,16,255", width="0.4", with_labels=True,
                label_color="42,20,10,255",
            ),
        )
        _insert_layer_style(
            conn, "survey_boundary", "trimmer_boundary", _QML_POLYGON_TEMPLATE,
        )

        conn.commit()
    finally:
        conn.close()

    if progress:
        progress("gpkg", 1.0)
    return out_path


# ---------------------------------------------------------------------------
# GeoTIFF writer (Pillow RGBA + explicit GeoTIFF tags)
# ---------------------------------------------------------------------------


@dataclass
class GeoTiffStyle:
    resolution_m_per_px: float = 0.10
    minor_width_px: float = 1.0
    major_width_px: float = 2.5
    # High-visibility defaults for use as a Cockpit background layer over
    # satellite tiles: neon green majors read well against blue water, yellow
    # minors carry the shape without competing with major labels.
    minor_color: str = "#ffd800cc"   # yellow with mild alpha to soften density
    major_color: str = "#00ff00ff"   # neon green, opaque
    label_size_px: int = 22
    label_spacing_m: float = 40.0
    label_color: str = "#000000ff"       # black text
    label_halo_color: str = "#fffffff0"  # white halo, high alpha
    label_halo_px: int = 3
    supersample: int = 2
    max_pixels: int = 120_000_000
    font_path: Optional[str] = None


def _rgba_from_hex(hex_str: str) -> tuple[int, int, int, int]:
    s = hex_str.lstrip("#")
    if len(s) == 6:
        return int(s[0:2], 16), int(s[2:4], 16), int(s[4:6], 16), 255
    if len(s) == 8:
        return int(s[0:2], 16), int(s[2:4], 16), int(s[4:6], 16), int(s[6:8], 16)
    raise ValueError(f"invalid hex color: {hex_str}")


def _load_font(size_px: int, font_path: Optional[str]):
    from PIL import ImageFont
    candidates = [font_path] if font_path else []
    candidates += [
        "/System/Library/Fonts/Supplemental/Arial.ttf",
        "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
        "/System/Library/Fonts/Helvetica.ttc",
        "/Library/Fonts/Arial.ttf",
    ]
    for p in candidates:
        if not p:
            continue
        try:
            return ImageFont.truetype(p, size=size_px)
        except (OSError, IOError):
            continue
    try:
        return ImageFont.load_default(size=size_px)
    except TypeError:
        return ImageFont.load_default()


def _text_size(font, text: str) -> tuple[int, int]:
    try:
        l, t, r, b = font.getbbox(text)
        return int(r - l), int(b - t)
    except AttributeError:
        return font.getsize(text)


def _draw_polyline(draw, pts: np.ndarray, color, width: int) -> None:
    if pts.shape[0] < 2:
        return
    xy = [(float(x), float(y)) for x, y in pts]
    draw.line(xy, fill=color, width=width, joint="curve")


def _draw_rotated_rect(draw, cx: float, cy: float, w: float, h: float,
                       angle_deg: float, fill=255) -> None:
    a = np.deg2rad(-angle_deg)  # image y is inverted vs. math convention
    ca, sa = np.cos(a), np.sin(a)
    corners = np.array(
        [
            [-w / 2, -h / 2],
            [w / 2, -h / 2],
            [w / 2, h / 2],
            [-w / 2, h / 2],
        ]
    )
    rot = corners @ np.array([[ca, sa], [-sa, ca]])
    poly = [(cx + p[0], cy + p[1]) for p in rot]
    draw.polygon(poly, fill=fill)


def _paste_rotated_text(
    canvas, cx: float, cy: float, text: str, font, color, angle_deg: float,
    halo_color=None, halo_px: int = 0,
) -> None:
    from PIL import Image, ImageDraw
    tw, th = _text_size(font, text)
    pad = max(2, int(round(getattr(font, "size", 12) * 0.35))) + max(0, halo_px)
    tile = Image.new("RGBA", (tw + 2 * pad, th + 2 * pad), (0, 0, 0, 0))
    d = ImageDraw.Draw(tile)
    if halo_color is not None and halo_px > 0:
        # Cheap halo: draw the text several times slightly offset in the halo
        # colour, then the real text on top.
        r = halo_px
        for dx in range(-r, r + 1):
            for dy in range(-r, r + 1):
                if dx == 0 and dy == 0:
                    continue
                if dx * dx + dy * dy > r * r:
                    continue
                d.text((pad + dx, pad + dy), text, font=font, fill=halo_color)
    d.text((pad, pad), text, font=font, fill=color)
    tile_rot = tile.rotate(angle_deg, expand=True, resample=Image.BICUBIC)
    rw, rh = tile_rot.size
    ox = int(round(cx - rw / 2))
    oy = int(round(cy - rh / 2))
    canvas.alpha_composite(tile_rot, (ox, oy))


def _save_geotiff(
    img, out_path: Path, ulx: float, uly: float, pixel_size: float, epsg: int
) -> None:
    from PIL import Image
    from PIL.TiffImagePlugin import ImageFileDirectory_v2

    ifd = ImageFileDirectory_v2()
    ifd.tagtype[33550] = 12   # DOUBLE  ModelPixelScaleTag
    ifd.tagtype[33922] = 12   # DOUBLE  ModelTiepointTag
    ifd.tagtype[34735] = 3    # SHORT   GeoKeyDirectoryTag
    ifd.tagtype[34737] = 2    # ASCII   GeoAsciiParamsTag

    ifd[33550] = (float(pixel_size), float(pixel_size), 0.0)
    ifd[33922] = (0.0, 0.0, 0.0, float(ulx), float(uly), 0.0)

    # GeoKeyDirectory header: (KeyDirectoryVersion, KeyRevision, MinorRevision, NumberOfKeys)
    # Followed by 4-tuples: (key_id, tiff_tag_location, count, value_offset).
    geo_keys = (
        1, 1, 0, 3,
        1024, 0, 1, 1,    # GTModelTypeGeoKey = 1 (projected)
        1025, 0, 1, 1,    # GTRasterTypeGeoKey = 1 (PixelIsArea)
        3072, 0, 1, int(epsg),
    )
    ifd[34735] = geo_keys
    ifd[34737] = f"WGS 84 / UTM (EPSG:{int(epsg)})|"

    Image.MAX_IMAGE_PIXELS = None
    img.save(out_path, format="TIFF", tiffinfo=ifd, compression="tiff_lzw")


def write_geotiff(
    result: ContourResult,
    out_path: Path,
    style: GeoTiffStyle,
    label_positive_depth: bool = True,
    progress: Optional[ProgressFn] = None,
) -> Path:
    """Write the ContourResult as a transparent-background GeoTIFF overlay.

    The output has no basemap, no DEM shading -- just the anti-aliased
    minor + major contour lines with rotated along-line labels on the
    majors. Sits on top of any QGIS basemap or other raster.
    """
    from PIL import Image, ImageDraw

    # Prefer mask-tight bounds so sparse spatial outliers cannot inflate the
    # canvas into a mostly-empty strip (common after concatenating logs).
    ux_min, uy_min, ux_max, uy_max = result.dem.content_utm_bounds(pad_cells=1)
    width_m = ux_max - ux_min
    height_m = uy_max - uy_min
    if width_m <= 0 or height_m <= 0:
        raise RuntimeError("Empty survey extent; cannot render GeoTIFF")

    w = max(1, int(round(width_m / style.resolution_m_per_px)))
    h = max(1, int(round(height_m / style.resolution_m_per_px)))

    # Cap the supersampled canvas so a fine resolution can't blow up memory.
    ss = max(1, int(style.supersample))
    while ss > 1 and w * h * ss * ss > style.max_pixels:
        ss -= 1
    W = w * ss
    H = h * ss

    if progress:
        progress("geotiff: allocating canvas", 0.0)

    img = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    line_layer = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    line_draw = ImageDraw.Draw(line_layer)

    sx = W / width_m
    sy = H / height_m

    def to_px(xy: np.ndarray) -> np.ndarray:
        px = (xy[:, 0] - ux_min) * sx
        # UTM y increases upward, image y increases downward.
        py = H - (xy[:, 1] - uy_min) * sy
        return np.column_stack([px, py])

    minor_color = _rgba_from_hex(style.minor_color)
    major_color = _rgba_from_hex(style.major_color)
    label_color = _rgba_from_hex(style.label_color)
    halo_color = _rgba_from_hex(style.label_halo_color)
    minor_w = max(1, int(round(style.minor_width_px * ss)))
    major_w = max(1, int(round(style.major_width_px * ss)))
    label_size = max(6, int(round(style.label_size_px * ss)))
    halo_px = max(0, int(round(style.label_halo_px * ss)))
    label_spacing_px = max(50.0, style.label_spacing_m * sx)

    font = _load_font(label_size, style.font_path)

    n_lines = len(result.lines)
    if progress:
        progress("geotiff: minor lines", 0.05)
    for i, L in enumerate(result.lines):
        if L.is_major:
            continue
        pts = to_px(L.xy)
        _draw_polyline(line_draw, pts, color=minor_color, width=minor_w)
        if progress and (i % 128 == 0):
            progress("geotiff: minor lines", 0.05 + 0.35 * (i + 1) / max(1, n_lines))

    if progress:
        progress("geotiff: major lines", 0.4)
    label_placements: list[tuple[np.ndarray, float, str, tuple[int, int]]] = []
    for i, L in enumerate(result.lines):
        if not L.is_major:
            continue
        pts = to_px(L.xy)
        _draw_polyline(line_draw, pts, color=major_color, width=major_w)

        if pts.shape[0] < 2:
            continue
        depth_val = -L.level
        label_val = depth_val if label_positive_depth else L.level
        text = f"{label_val:.1f}"

        seg = np.diff(pts, axis=0)
        seg_len = np.hypot(seg[:, 0], seg[:, 1])
        total = float(seg_len.sum())
        if total < label_spacing_px * 0.5:
            continue
        if total < label_spacing_px * 3.0:
            positions = [total * 0.5]
        else:
            positions = list(np.arange(label_spacing_px * 0.5, total, label_spacing_px))
        cum = np.concatenate(([0.0], np.cumsum(seg_len)))
        tw, th = _text_size(font, text)
        for pos in positions:
            k = int(np.searchsorted(cum, pos)) - 1
            k = max(0, min(k, seg.shape[0] - 1))
            t = (pos - cum[k]) / max(1e-9, float(seg_len[k]))
            cx = float(pts[k, 0] + t * seg[k, 0])
            cy = float(pts[k, 1] + t * seg[k, 1])
            dx, dy = float(seg[k, 0]), float(seg[k, 1])
            angle_deg = float(np.degrees(np.arctan2(-dy, dx)))
            # Keep labels upright-ish.
            if angle_deg > 90:
                angle_deg -= 180
            elif angle_deg < -90:
                angle_deg += 180
            label_placements.append(
                (np.array([cx, cy]), angle_deg, text, (tw, th))
            )
        if progress and (i % 32 == 0):
            progress("geotiff: major lines", 0.4 + 0.2 * (i + 1) / max(1, n_lines))

    if label_placements:
        if progress:
            progress("geotiff: cutting label gaps", 0.65)
        mask = Image.new("L", (W, H), 0)
        mask_draw = ImageDraw.Draw(mask)
        for cxy, angle_deg, _text, (tw, th) in label_placements:
            pad = max(3, int(round(label_size * 0.35))) + halo_px
            _draw_rotated_rect(
                mask_draw,
                float(cxy[0]), float(cxy[1]),
                tw + 2 * pad, th + 2 * pad,
                angle_deg, fill=255,
            )
        arr = np.array(line_layer)
        m = np.array(mask) > 0
        arr[m, 3] = 0
        line_layer = Image.fromarray(arr, mode="RGBA")

    if progress:
        progress("geotiff: compositing", 0.72)
    img = Image.alpha_composite(img, line_layer)

    if label_placements:
        if progress:
            progress("geotiff: drawing labels", 0.8)
        for cxy, angle_deg, text, _sz in label_placements:
            _paste_rotated_text(
                img, float(cxy[0]), float(cxy[1]), text, font, label_color,
                angle_deg, halo_color=halo_color, halo_px=halo_px,
            )

    if ss > 1:
        if progress:
            progress("geotiff: downscaling", 0.9)
        img = img.resize((w, h), resample=Image.LANCZOS)

    if progress:
        progress("geotiff: writing", 0.95)

    _save_geotiff(img, out_path, ux_min, uy_max, style.resolution_m_per_px, result.epsg)

    if progress:
        progress("geotiff", 1.0)
    return out_path


# ---------------------------------------------------------------------------
# ESRI ASCII DEM sidecar
# ---------------------------------------------------------------------------


def write_ascii_dem(
    dem: Dem,
    z_data: np.ndarray,
    out_path: Path,
    epsg: int,
    nodata: float = -9999.0,
) -> Path:
    """Write an ESRI ASCII grid (.asc) plus its projection sidecar (.prj)."""
    out_path = Path(out_path)
    nx = dem.nx
    ny = dem.ny
    z = np.where(np.isfinite(z_data), z_data, nodata)
    # ESRI ASCII writes rows from north (top) to south (bottom); our internal
    # grid has row 0 at the south edge so flip.
    z = np.flipud(z)

    xllcorner = dem.east_origin + dem.x_min
    yllcorner = dem.north_origin + dem.y_min
    header = (
        f"ncols {nx}\n"
        f"nrows {ny}\n"
        f"xllcorner {xllcorner:.4f}\n"
        f"yllcorner {yllcorner:.4f}\n"
        f"cellsize {dem.cell:.6f}\n"
        f"NODATA_value {nodata}\n"
    )
    with open(out_path, "w") as f:
        f.write(header)
        for r in z:
            f.write(" ".join(f"{float(v):.3f}" for v in r))
            f.write("\n")

    out_path.with_suffix(".prj").write_text(epsg_wkt(epsg))
    return out_path


# ---------------------------------------------------------------------------
# End-to-end runner (used by the CLI and the Dash UI)
# ---------------------------------------------------------------------------


@dataclass
class BuildParams:
    cell: float = 0.5
    agg: str = "median"                # median | mean | percentile
    percentile: float = 50.0
    min_pts_per_cell: int = 3
    gap_bridge_m: float = 1.0
    fill_holes: bool = True
    min_region_m2: float = 25.0
    max_fill_m: float = 1.5
    smooth_sigma_m: float = 1.0
    minor_interval: float = 0.5
    major_interval: float = 2.0
    simplify_tol_m: float = 0.15
    min_length_m: float = 5.0


def build(
    csv_path: Path,
    east: np.ndarray,
    north: np.ndarray,
    depth: np.ndarray,
    keep_mask: np.ndarray,
    east_origin: float,
    north_origin: float,
    epsg: int,
    params: BuildParams,
    progress: Optional[ProgressFn] = None,
) -> ContourResult:
    """Run the full contour pipeline given already-loaded arrays."""

    def _sub(lo: float, hi: float, stage: str):
        def cb(_stage: str, frac: float) -> None:
            f = float(max(0.0, min(1.0, frac)))
            if progress:
                progress(f"{stage}: {_stage}", lo + (hi - lo) * f)
        return cb

    dem = build_dem(
        east=east,
        north=north,
        depth=depth,
        keep_mask=keep_mask,
        east_origin=east_origin,
        north_origin=north_origin,
        cell=params.cell,
        agg=params.agg,
        percentile=params.percentile,
        progress=_sub(0.00, 0.35, "gridding"),
    )
    detect_boundary(
        dem,
        min_pts_per_cell=params.min_pts_per_cell,
        gap_bridge_m=params.gap_bridge_m,
        fill_holes=params.fill_holes,
        min_region_m2=params.min_region_m2,
        progress=_sub(0.35, 0.50, "boundary"),
    )
    # Drop empty grid around sparse outliers so GeoTIFF/GPKG extents match
    # the real survey footprint (not a few stray points kilometres away).
    dem.crop_to_mask(pad_cells=2)
    z_smooth = fill_and_smooth(
        dem,
        max_fill_m=params.max_fill_m,
        smooth_sigma_m=params.smooth_sigma_m,
        progress=_sub(0.50, 0.65, "fill/smooth"),
    )
    lines = generate_contours(
        dem,
        z_smooth,
        minor_interval=params.minor_interval,
        major_interval=params.major_interval,
        simplify_tol_m=params.simplify_tol_m,
        min_length_m=params.min_length_m,
        progress=_sub(0.65, 0.92, "contours"),
    )
    boundary = boundary_polygons(dem)
    if progress:
        progress("done", 1.0)

    return ContourResult(
        dem=dem,
        z_smooth=z_smooth,
        lines=lines,
        boundary=boundary,
        minor_interval=params.minor_interval,
        major_interval=params.major_interval,
        epsg=epsg,
        csv_path=Path(csv_path),
        params=params.__dict__.copy(),
    )
