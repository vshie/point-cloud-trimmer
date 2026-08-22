"""Headless CLI for the Omniscan3D contour map generator.

Reads a *trimmed* Omniscan3D CSV, builds a DEM from its kept points,
detects the surveyed XY footprint, traces minor + major contours, and
writes the result as a GeoPackage, a transparent-background GeoTIFF
overlay, or both. Optionally emits an ESRI ASCII DEM sidecar.

Usage:
    python -m scripts.contours <trimmed.csv> \
        --minor 0.5 --major 2.0 --cell 0.5 --format both

Outputs land next to the input CSV as:
    <stem>_contours.gpkg
    <stem>_contours.tif
    <stem>_dem.asc
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

from trimmer import contours as C
from trimmer import data as data_module


def _fmt_duration(seconds: float) -> str:
    s = max(0, int(round(seconds)))
    if s < 60:
        return f"{s}s"
    m, s = divmod(s, 60)
    if m < 60:
        return f"{m}m {s:02d}s"
    h, m = divmod(m, 60)
    return f"{h}h {m:02d}m {s:02d}s"


def _make_progress(quiet: bool):
    last = {"t": 0.0, "line": ""}
    t0 = time.perf_counter()

    def cb(stage: str, frac: float) -> None:
        if quiet:
            return
        now = time.perf_counter()
        # Rate-limit so a fast loop doesn't spam the terminal.
        if now - last["t"] < 0.1 and frac < 0.999:
            return
        last["t"] = now
        pct = float(max(0.0, min(1.0, frac))) * 100.0
        elapsed = now - t0
        eta_s = ""
        if pct > 1 and elapsed > 0.5:
            eta = elapsed / (pct / 100.0) - elapsed
            eta_s = f", ETA {_fmt_duration(eta)}"
        line = f"[{pct:5.1f}%] {stage} (elapsed {_fmt_duration(elapsed)}{eta_s})"
        # Overwrite the same line if progress stage hasn't finished.
        pad = max(0, len(last["line"]) - len(line))
        print("\r" + line + " " * pad, end="", flush=True)
        last["line"] = line
        if frac >= 0.999:
            print()

    return cb


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        prog="omniscan3d-contours",
        description="Generate contour maps from a trimmed Omniscan3D CSV.",
    )
    p.add_argument(
        "csv_path", type=Path,
        help="Path to a trimmed Omniscan3D CSV (produced by the trimmer's export).",
    )
    p.add_argument("--minor", type=float, default=0.5,
                   help="Minor contour interval in metres (default: 0.5).")
    p.add_argument("--major", type=float, default=2.0,
                   help="Major (labelled) contour interval in metres (default: 2.0). "
                        "Must be an integer multiple of --minor.")
    p.add_argument("--cell", type=float, default=0.5,
                   help="DEM cell size in metres (default: 0.5).")
    p.add_argument("--agg", choices=["median", "mean", "percentile"], default="median",
                   help="Per-cell aggregation (default: median).")
    p.add_argument("--percentile", type=float, default=50.0,
                   help="Only used when --agg=percentile (default: 50).")
    p.add_argument("--min-pts", type=int, default=3,
                   help="Minimum points per cell to treat it as occupied (default: 3).")
    p.add_argument("--gap-bridge", type=float, default=1.0,
                   help="Radius of morphological closing to bridge survey-line gaps (default: 1.0 m).")
    p.add_argument("--no-fill-holes", action="store_true",
                   help="Don't fill interior holes in the coverage mask.")
    p.add_argument("--min-region", type=float, default=25.0,
                   help="Discard coverage regions smaller than this (m^2, default: 25).")
    p.add_argument("--max-fill", type=float, default=1.5,
                   help="Fill NaN gaps up to this distance by nearest neighbour (m, default: 1.5).")
    p.add_argument("--smooth", type=float, default=1.0,
                   help="NaN-aware Gaussian smoothing sigma in metres (default: 1.0).")
    p.add_argument("--simplify", type=float, default=0.15,
                   help="Douglas-Peucker tolerance in metres (default: 0.15).")
    p.add_argument("--min-length", type=float, default=5.0,
                   help="Drop contour polylines shorter than this (m, default: 5.0).")
    p.add_argument("--format", choices=["gpkg", "geotiff", "both"], default="gpkg",
                   help="Output format (default: gpkg).")
    p.add_argument("--include-dem", action="store_true",
                   help="Also write the DEM as an ESRI ASCII grid (.asc + .prj).")
    p.add_argument("--label-signed", action="store_true",
                   help="Label contours with their signed altitude instead of positive depth.")
    p.add_argument("--geotiff-resolution", type=float, default=0.10,
                   help="GeoTIFF pixel size in metres (default: 0.10).")
    p.add_argument("--geotiff-minor-width", type=float, default=1.0,
                   help="GeoTIFF minor-line width in pixels (default: 1.0).")
    p.add_argument("--geotiff-major-width", type=float, default=2.5,
                   help="GeoTIFF major-line width in pixels (default: 2.5).")
    p.add_argument("--geotiff-label-size", type=int, default=22,
                   help="GeoTIFF label font size in pixels (default: 22).")
    p.add_argument("--geotiff-label-spacing", type=float, default=40.0,
                   help="GeoTIFF label spacing along a major line, in metres (default: 40).")
    p.add_argument("--geotiff-minor-color", type=str, default="#ffd800cc",
                   help="GeoTIFF minor-line RGBA hex (default: #ffd800cc, yellow with soft alpha).")
    p.add_argument("--geotiff-major-color", type=str, default="#00ff00ff",
                   help="GeoTIFF major-line RGBA hex (default: #00ff00ff, neon green).")
    p.add_argument("--geotiff-label-color", type=str, default="#000000ff",
                   help="GeoTIFF label text RGBA hex (default: #000000ff, black on white halo).")
    p.add_argument("--out-dir", type=Path, default=None,
                   help="Directory for outputs (default: same as the CSV).")
    p.add_argument("--base-name", type=str, default=None,
                   help="Output basename stem (default: the CSV stem).")
    p.add_argument("--quiet", action="store_true",
                   help="Suppress progress output.")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if not args.csv_path.exists():
        print(f"error: CSV not found: {args.csv_path}", file=sys.stderr)
        return 2

    out_dir = args.out_dir or args.csv_path.parent
    out_dir.mkdir(parents=True, exist_ok=True)
    base_name = args.base_name or args.csv_path.stem

    print(f"loading dataset: {args.csv_path}")
    t0 = time.perf_counter()
    ds = data_module.load(args.csv_path)
    print(f"  {ds.n:,} rows loaded in {ds.load_seconds:.1f}s "
          f"(keeping {ds.kept_count:,} after auto-drop of positive depths)")

    print("streaming UTM columns")
    progress = _make_progress(args.quiet)
    east, north, e_o, n_o = C.load_utm_columns(args.csv_path, ds.n, progress=progress)
    proj = C.read_projection_string(args.csv_path)
    epsg = C.parse_epsg(proj)
    print(f"  projection: '{proj}' -> EPSG:{epsg}")

    params = C.BuildParams(
        cell=args.cell,
        agg=args.agg,
        percentile=args.percentile,
        min_pts_per_cell=args.min_pts,
        gap_bridge_m=args.gap_bridge,
        fill_holes=not args.no_fill_holes,
        min_region_m2=args.min_region,
        max_fill_m=args.max_fill,
        smooth_sigma_m=args.smooth,
        minor_interval=args.minor,
        major_interval=args.major,
        simplify_tol_m=args.simplify,
        min_length_m=args.min_length,
    )
    print(f"building contours ({args.minor}m minor, {args.major}m major, "
          f"{args.cell}m cell, {args.agg})...")
    result = C.build(
        csv_path=args.csv_path,
        east=east, north=north, depth=ds.depth,
        keep_mask=ds.keep_mask,
        east_origin=e_o, north_origin=n_o,
        epsg=epsg, params=params,
        progress=_make_progress(args.quiet),
    )
    area_m2 = int(result.dem.mask.sum()) * (params.cell ** 2)
    print(f"  DEM {result.dem.ny}x{result.dem.nx} @ {params.cell} m, "
          f"survey area {area_m2:,.0f} m^2")
    print(f"  contours: {result.n_major} major, {result.n_minor} minor")

    label_positive_depth = not args.label_signed

    fmt = args.format
    written: list[Path] = []
    if fmt in ("gpkg", "both"):
        p = out_dir / f"{base_name}_contours.gpkg"
        print(f"writing GeoPackage: {p}")
        C.write_geopackage(result, p, label_positive_depth=label_positive_depth,
                           progress=_make_progress(args.quiet))
        written.append(p)
    if fmt in ("geotiff", "both"):
        p = out_dir / f"{base_name}_contours.tif"
        style = C.GeoTiffStyle(
            resolution_m_per_px=args.geotiff_resolution,
            minor_width_px=args.geotiff_minor_width,
            major_width_px=args.geotiff_major_width,
            label_size_px=args.geotiff_label_size,
            label_spacing_m=args.geotiff_label_spacing,
            minor_color=args.geotiff_minor_color,
            major_color=args.geotiff_major_color,
            label_color=args.geotiff_label_color,
        )
        print(f"writing GeoTIFF: {p}")
        C.write_geotiff(result, p, style,
                        label_positive_depth=label_positive_depth,
                        progress=_make_progress(args.quiet))
        written.append(p)
    if args.include_dem:
        p = out_dir / f"{base_name}_dem.asc"
        print(f"writing DEM ASCII: {p}")
        C.write_ascii_dem(result.dem, result.z_smooth, p, epsg=epsg)
        written.append(p)

    total = time.perf_counter() - t0
    print(f"done in {_fmt_duration(total)}. wrote {len(written)} file(s):")
    for p in written:
        size = p.stat().st_size
        if size >= 1024 * 1024:
            size_s = f"{size / (1024 * 1024):.1f} MB"
        else:
            size_s = f"{size / 1024:.1f} KB"
        print(f"  {p}  ({size_s})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
