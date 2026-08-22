# Point Cloud Trimmer

An interactive Plotly Dash app for cleaning Omniscan3D point-cloud CSVs.
Loads a 15-column CSV, auto-prunes positive depths and gross outliers,
then lets you refine the trim interactively by drawing a compass-heading
cross-section on a top-down map, inspecting depth and power histograms,
and lasso-rejecting fliers. Exports a trimmed CSV with the original 15
columns preserved, or a gridded depth surface ready for **QGIS** contour
extraction (GeoTIFF / Esri ASCII Grid) and **Google Earth** viewing (KMZ).

![Point Cloud Trimmer in use: a 24.5M-point CSV with auto-filters applied, a 139.5° heading line drawn across the seabed, and the corresponding cross-section in the right pane.](docs/screenshot.png)

The app is designed for the ~11M-point++ files the Omniscan3D produces
today and is validated up to ~140M points. Memory is bounded and does
not scale with the CSV's full row width because the source table is
never held in RAM — only five compact math/filter arrays are.

## Install

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Python 3.11 or newer is required.

## Run

CLI (one CSV already on disk):

```bash
python -m scripts.run /path/to/2026-05-09-23-43.csv
```

Then open <http://127.0.0.1:8050> in a browser. Options:

- `--port 8060` — serve on a different port
- `--host 0.0.0.0` — bind to all interfaces
- `--debug` — Dash debug mode

macOS / Windows / Linux launcher (file picker, optional combine, then a
button that opens the browser):

```bash
python -m scripts.desktop
```

On open it asks for one or more CSVs. Several files are concatenated in
filename order into `<first>_to_<last>_combined.csv` next to the first
selection (same streaming join used for multi-pass surveys). One file is
used as-is. **Open in Browser** then starts the local Dash server and
opens the trimmer.

## Desktop app

A frozen desktop launcher is built with PyInstaller. On the machine you
are targeting:

```bash
pip install -r requirements-desktop.txt
python -m scripts.build_desktop
```

| OS | Output |
|---|---|
| macOS | `dist/Omniscan3D Trimmer.app` |
| Windows | `dist/Omniscan3D Trimmer/Omniscan3D Trimmer.exe` |
| Linux | `dist/Omniscan3D Trimmer/Omniscan3D Trimmer` |

Windows and Linux keep the whole folder next to the executable. Unsigned
macOS builds are blocked by Gatekeeper until you right-click → Open, or
`xattr -cr dist/Omniscan3D\ Trimmer.app`. Close the launcher window to
stop the server.

Every push builds all three on GitHub Actions. Download the
`Omniscan3D-Trimmer-macOS`, `-windows`, or `-linux` zip from the
workflow run's artifacts.

## Workflow

1. **Launch.** The CSV is loaded with PyArrow, reading only the five
   columns the app needs (`easting (local m)`, `northing (local m)`,
   `altitude (m)`, `power (dB)`, `ping number`). Positive depths are
   dropped automatically; everything else is kept.
2. **Auto-filters.** In the top bar, tick any of:
   - **Percentile clip (0.5 / 99.5)** — robust to a few wild pings.
   - **Global MAD (k=5)** — drops anything more than k·MAD from the
     overall depth median.
   - **Grid MAD (k=4, cell=1 m)** — bins points into 2D cells and
     drops points more than k·MAD from the cell median depth. The
     workhorse filter for sonar scatter. Adjust the cell size and `k`
     to taste, then click **Apply auto-filters**. The status line
     reports how many points each click removed.
3. **Draw a heading line on the map.** Use the line-draw tool in the
   map modebar to draw a stroke in the compass direction you want to
   inspect. The line's midpoint becomes the cross-section origin, its
   direction becomes the compass heading. You can also type an exact
   heading angle or origin coordinates in the inputs below the map.
4. **Set a corridor.** The corridor half-width slider expands the line
   into a strip — everything inside the strip becomes the
   cross-section. The current width is shown live next to the label.
5. **Inspect the swath.**
   - **Cross-section** tab shows depth vs along-track for the corridor,
     colored by across-track distance (red/blue diverging from the
     heading line). Hover any point and a magenta "X" lights up on the
     top-down map at the corresponding geographic location, so you can
     orient yourself.
   - **Depth distribution** tab has a histogram of the kept depths;
     toggle "histogram of corridor only" to switch between global and
     in-corridor views. Multimodal returns (water surface, seabed,
     side-lobe tails) become visible.
   - **Power distribution** tab shows the histogram of return strength
     in dB. Power increases left → right; weak echoes (left side) are
     usually noise.
6. **Trim.** Three options, in any order — all push the previous mask
   onto an undo stack:
   - In the **Depth distribution** tab, drag the range slider to
     bracket the seabed peak and click **Apply depth range**.
   - In the **Power distribution** tab, drop weak echoes (typically
     below ~85–90 dB) with the range slider and **Apply power range**.
   - In the **Cross-section** tab, lasso obvious fliers and click
     **Exclude lasso selection** (or **Keep only lasso selection** to
     keep just the lasso'd subset within the corridor).
7. **Reject bad pings.** If a swath segment is bad (boat turn, GPS
   dropout), type the ping numbers or ranges (e.g. `27346,
   27400-27410`) into the **Reject pings** field and click **Apply
   ping reject**.
8. **Iterate.** Draw a different heading and repeat — filters
   accumulate. Use **Undo** to step back through the last ten actions;
   **Reset** returns to the initial post-load mask (positives only
   dropped).
9. **Export.** Two kinds of output, both streamed on a background thread
   with a live status line (percent complete, rows scanned, elapsed,
   ETA):
   - **Export trimmed CSV** — streams the original CSV chunk-by-chunk
     through PyArrow and writes `<stem>_trimmed.csv` alongside the
     source file, with the original 15 columns and row order preserved
     verbatim.
   - **Export DEM** — bins the kept points onto a regular grid and
     writes a depth surface for GIS tools. See
     [Exporting for GIS](#exporting-for-gis-qgis-contours--google-earth)
     below.

## Exporting for GIS (QGIS contours & Google Earth)

The **Export DEM** button (top bar) turns the *kept* points into a
gridded depth surface. It uses the true projected coordinates in the
CSV (`easting (UTM m)` / `northing (UTM m)`), which are consistent
across runs, and auto-detects the CRS from the `coordinate projection`
column (e.g. `UTM zone 5N` → EPSG:32605). Pick three things, then click
**Export DEM**:

- **DEM cell (m)** — grid resolution. Smaller = finer but more empty
  (NoData) cells where coverage is sparse. Match this to your point
  spacing; for swath data, 0.5–1.0 m is usually a good start.
- **Aggregation** — the per-cell depth value: `mean` (smoothest),
  `min` (deepest point in the cell), or `max` (shoalest).
- **Format** — `GeoTIFF (.tif)`, `ASCII grid (.asc)`, or
  `KMZ (Google Earth)`.

The output is written next to the source CSV as
`<stem>_dem_<agg>_<cell>m.<ext>`. The status line and filename always
echo the exact parameters used.

### QGIS — extract contour lines

Use **GeoTIFF** (recommended: compressed, tiled, with embedded CRS and
internal overviews so large grids render fast) or **ASCII grid** (plain
text `.asc` plus a `.prj` sidecar — keep the two together).

1. Drag the `.tif` (or `.asc`) onto the QGIS canvas. It georeferences
   itself; the GeoTIFF needs no sidecar.
2. *(Optional, for nicer contours)* Coverage between swath tracks is
   often sparse, so fill small gaps first:
   **Raster → Analysis → Fill nodata…** (search distance of a few
   cells), and optionally **Raster → Analysis → Smooth**.
3. **Raster → Extraction → Contour…**, choose the DEM, set an interval
   (e.g. `0.5` or `1.0` m) and an attribute name (e.g. `ELEV`), and
   **Run**. The result is contour polylines tagged with depth.
4. Style/label via the layer's **Symbology** / **Labels** tabs.

Depths are negative (below datum); empty cells use NoData `-9999`,
which QGIS reads automatically and renders transparent.

### Google Earth — view a colorized surface

Use the **KMZ** format. Unlike the GeoTIFF/asc (raw float data, which
Google Earth cannot render), the KMZ bakes a **viridis depth gradient**
into a transparent PNG (dark = deep, bright = shallow), reprojects it to
WGS84, and wraps it as a `<GroundOverlay>`.

1. Export with format **KMZ (Google Earth)**.
2. Double-click the `.kmz` (Google Earth Pro) or import it in Google
   Earth Web. It overlays in place, colored by depth.

The color scale is auto-fit to the 2nd–98th percentile of depths (so a
few outliers don't wash it out); the exact range is noted in the
overlay's description. Google Earth shows the colored *surface*, not
contour lines — to get contour lines there, generate them in QGIS (see
above) and export those vectors to KML.

## Common multi-beam cleaning approaches

The core filter loop mirrors the long-standing manual MBES
subset-editor pattern (CARIS HIPS, QPS Qimera, MB-System `mbedit`):

- **Range gating** → percentile clip + depth-range slider
- **Statistical outlier removal** → global MAD
- **Surface-based cell filter (CUBE-lite)** → grid MAD
- **Manual cross-section editing** → cross-section tab + lasso
- **Across- / along-track slices** → generalized to *any* compass
  heading
- **Amplitude-based rejection** → power threshold
- **Ping rejection** → ping-reject text input

## Memory footprint

Five compact arrays + a bit-packed undo history dominate memory;
nothing else grows with N.

| N (rows) | Steady-state RAM | Load time |
|---:|---:|---:|
| 11M | ~240 MB | ~5–8 s |
| 55M | ~1.15 GB | ~20–30 s |

Export is streaming and peaks at one record batch (~300–400 MB),
independent of file size.

## Architecture

```mermaid
flowchart LR
    CSV[(Omniscan3D CSV)] --> Load["pyarrow.csv.read_csv(5 cols)"]
    Load --> Arrays["east, north, depth, power, ping"]
    Arrays --> Mask[keep_mask]
    Mask --> TopDown["Top-down Datashader map"]
    Mask --> DepthHist[Depth histogram]
    Mask --> PowerHist[Power histogram]
    DrawnLine[Drawn heading line] --> Heading[heading + origin]
    HalfWidth[Corridor half-width] --> Corridor
    Heading --> Corridor
    Mask --> Corridor
    Corridor --> XSec[Cross-section scattergl]
    XSec -- "lasso / hover" --> Mask
    Filters[Auto-filters / depth / power / ping] --> Mask
    Mask --> Export["streaming export (background thread)"]
    Export --> OutCSV[(trimmed CSV)]
    Mask --> DEM["streaming grid (UTM east/north + depth)"]
    DEM --> OutTif[(GeoTIFF / .asc)]
    DEM --> OutKmz[(KMZ ground overlay)]
    Mask --> Grid["DEM grid (lexsort per-cell median)"]
    Grid --> Boundary["auto XY footprint (closing + labels)"]
    Boundary --> ContourGen["contourpy + RDP simplify"]
    ContourGen --> GPKG[(".gpkg vector layers")]
    ContourGen --> GTIFF[(".tif transparent overlay")]
```

## Contour map generation

A **Contour map** panel sits at the bottom of the page and appears
automatically once you have a trimmed CSV — either because you loaded a
`_trimmed.csv` file directly, or because the current session's export
just finished. It grids the current keep-mask against the CSV's UTM
easting/northing columns and traces contour lines that you can drop
into QGIS by drag-and-drop.

Two output formats are available, and you can pick either or both:

- **GeoPackage (`_contours.gpkg`)** — one file with three vector layers:
  `contours_minor`, `contours_major` (both `LineString`, with `elev`,
  `depth`, `label`, `interval`, `kind` fields), and `survey_boundary`
  (`Polygon`, the auto-detected coverage footprint). A `layer_styles`
  table with `useAsDefault=1` embeds a QML for each layer so QGIS shows
  majors thicker + labelled, minors thin, and the boundary as a dashed
  outline without any manual styling. Stays crisp at any zoom because
  QGIS re-renders the vectors.
- **GeoTIFF (`_contours.tif`)** — a transparent-background RGBA raster
  of just the contour lines with rotated along-line major labels
  (halo'd for readability), georeferenced with explicit GeoTIFF tags
  (`ModelPixelScale`, `ModelTiepoint`, `GeoKeyDirectory`). Drops onto
  any basemap as a finished overlay with zero styling dependency. Line
  widths and label sizes bake in at the chosen resolution, so zoom
  scales them like an image rather than re-rendering.

An optional **DEM sidecar** (`_dem.asc` + `.prj`) can be emitted for
the underlying gridded surface, importable as a raster in QGIS.

### Pipeline

1. Stream the two UTM columns from the source CSV (~10 s for a 4 GB
   file). Cached across builds.
2. Grid the kept points via a single `np.lexsort((depth, cell_id))`;
   each cell's aggregate (median / mean / percentile) is vectorised on
   the sorted runs.
3. Auto-detect the surveyed XY footprint: min-points occupancy →
   morphological closing to bridge gaps → optional fill_holes →
   connected-component labelling → drop regions below a minimum area.
4. Fill small NaN gaps by nearest-neighbour (capped by `max_fill_m`)
   and apply a NaN-aware Gaussian smooth.
5. Trace contours with `contourpy` on the coverage-masked grid; RDP
   simplify and drop polylines shorter than `min_length_m`.
6. Write the selected output format(s).

### Parameters (both UI and CLI)

- **Contour intervals**: `minor` (m, default 0.5), `major` (m, default
  2.0). Major must be an integer multiple of minor. Majors are the
  labelled ones.
- **Mesh**: `cell` (m, default 0.5), `agg` (median/mean/percentile,
  default median), `percentile`, `min pts/cell` (default 3),
  `smooth sigma` (m, default 1.0), `max fill distance` (m, default 1.5).
- **Boundary**: `gap bridge` (m, default 1.0), `min region area`
  (m^2, default 25), `fill interior holes` (default on).
- **Cleanup**: `simplify tolerance` (m, default 0.15), `min contour
  length` (m, default 5.0).
- **GeoTIFF only**: `resolution` (m/px, default 0.10), `minor width`
  (px, default 1.0), `major width` (px, default 2.0), `label size`
  (px, default 16), `label spacing` (m, default 40).
- **Labels**: `label as positive depth` (default on) writes labels as
  positive numbers (e.g. `12.0` for -12 m altitude) so contour maps
  read the way sailors expect.

### CLI

```bash
python -m scripts.contours /path/to/2026-05-09-23-43_trimmed.csv \
    --minor 0.5 --major 2.0 --cell 0.5 \
    --format both --include-dem
```

Outputs land next to the input CSV as
`<stem>_contours.gpkg`, `<stem>_contours.tif`, and (with
`--include-dem`) `<stem>_dem.asc`. `python -m scripts.contours --help`
lists every knob.

## Out of scope

- Reprojection for the interactive view (it uses the CSV's planar local
  meters). The DEM/KMZ export does read the CSV's UTM columns and, for
  KMZ, warps to WGS84 — but the app does no datum/projection
  transforms of its own beyond that.
- 3D point-cloud visualization (this tool is 2D map + cross-section).
- Saving/loading filter recipes.
- Sound-velocity refraction correction and full CUBE/uncertainty
  modeling.
- Honoring the `classification` column or filtering by `channel`.

## Project layout

```
point-cloud-trimmer/
  requirements.txt
  requirements-desktop.txt # runtime deps + PyInstaller (desktop freeze)
  README.md
  packaging/
    desktop.spec           # PyInstaller spec (macOS .app, Windows/Linux onedir)
  trimmer/
    __init__.py
    data.py       # pyarrow load, in-memory state, threaded CSV/DEM export + contour runner
    dem.py        # gridding + GeoTIFF / Esri ASCII Grid / KMZ writers
    filters.py    # pure keep-mask transforms (9 filters + ping spec parser)
    geom.py       # compass heading, along/across, corridor
    contours.py   # DEM gridding, boundary detection, contour tracing, GeoPackage + GeoTIFF writers
    views.py      # Plotly figure builders (Datashader top-down, hists, scattergl, contour preview)
    app.py        # Dash layout + callbacks (incl. clientside hover marker, contour panel, download endpoint)
    combine.py    # streaming multi-CSV concatenate (header-once)
    launcher.py   # Tk launcher: pick CSVs, combine, open browser
    assets/
      style.css   # dark-theme overrides for inputs, sliders, tooltips
  scripts/
    __init__.py
    run.py        # CLI entry point (Dash trimmer app)
    desktop.py    # desktop launcher entry point
    build_desktop.py  # freeze the current-OS desktop app
    contours.py   # CLI entry point (headless contour generation)
  .github/workflows/
    build-desktop.yml  # freeze Mac / Windows / Linux apps on push
```
