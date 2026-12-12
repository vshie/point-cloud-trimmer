# Point Cloud Trimmer

An interactive Plotly Dash app for cleaning Omniscan3D point-cloud CSVs
on **macOS, Windows, and Linux**. Loads a 15-column CSV, auto-prunes
positive depths and gross outliers, then lets you refine the trim by
drawing a compass-heading cross-section on a top-down map, inspecting
depth and power histograms, and lasso-rejecting fliers.

When the keep-mask is right, export a trimmed CSV (original 15 columns
preserved) and generate **contour maps from those filtered points** —
a QGIS-ready GeoPackage and/or a labelled GeoTIFF overlay. A separate
**Export DEM** path writes a gridded depth surface for GIS (GeoTIFF /
Esri ASCII Grid) or Google Earth (KMZ).

![Point Cloud Trimmer in use: a 24.5M-point CSV with auto-filters applied, a 139.5° heading line drawn across the seabed, and the corresponding cross-section in the right pane.](docs/screenshot.png)

The app is built for the multi-million-point CSVs Omniscan3D surveys
produce (typically ~11M points per pass). Combined multi-pass files
are **validated up to ~140M points**. Memory is bounded and does not
scale with the CSV's full row width: the source table is never held in
RAM — only five compact math/filter arrays are.

## Install

No Python install is required. Download the latest build for your OS from
**[Releases](https://github.com/vshie/point-cloud-trimmer/releases/latest)**:

| OS | Asset | What to run |
|---|---|---|
| **macOS** (Apple Silicon) | `Omniscan3D-Trimmer-macOS-arm64.zip` | Unzip, then open `Omniscan3D Trimmer.app` |
| **Windows** (x64) | `Omniscan3D-Trimmer-windows-amd64.zip` | Unzip, then run `Omniscan3D Trimmer.exe` inside that folder |
| **Linux** (x86_64) | `Omniscan3D-Trimmer-linux-x86_64.zip` | Unzip, then run `Omniscan3D Trimmer` inside that folder |

On **Windows and Linux, keep the whole unzipped folder**. The executable
needs the libraries beside it; copying only the `.exe` / binary out will
fail.

| OS | First launch |
|---|---|
| **macOS** | Unsigned. Right-click the `.app` → **Open**, or run `xattr -cr "Omniscan3D Trimmer.app"`. |
| **Windows** | SmartScreen may warn; **More info → Run anyway**. |
| **Linux** | `chmod +x "Omniscan3D Trimmer"` if needed. Needs a graphical session. |

On open, choose one or more Omniscan3D CSV files. Several files are
combined in filename order into `<first>_to_<last>_combined.csv` next
to the first file. One file is used as-is. **Open in Browser** starts
the trimmer at `http://127.0.0.1:8050` (or the next free port). Close
the launcher window to stop the server.

## Workflow

1. **Launch.** Pick one or more Omniscan3D CSVs. The app reads only the
   five columns it needs (`easting (local m)`, `northing (local m)`,
   `altitude (m)`, `power (dB)`, `ping number`). SonarView 1.15+ names
   the altitude column `altitude (m above surface)`; either name works.
   Positive depths are dropped automatically; everything else is kept.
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
     top-down map at the corresponding geographic location.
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
   dropout), type ping numbers or ranges (e.g. `27346, 27400-27410`)
   into **Reject pings** and click **Apply ping reject**. Isolated
   fliers far from the survey (for example a blob near local 0,0 that
   stretches the map) are usually a few pings — hover them in the
   cross-section, then reject those ping numbers. Or click **Drop
   origin XY outliers** to automatically remove a disconnected blob
   near (0, 0) when the rest of the survey is kilometres away.
8. **Finishing filters (optional).** After the mask looks right, tick
   **Power-weighted grid median** and/or **kNN SOR** and click **Apply
   finishing filters**. These are slow on large files; kNN SOR in
   particular is a last pass for isolated fliers, not a substitute for
   grid MAD.
9. **Tide and swell (optional).** Open the **Corrections** tab. See
   [Tide and swell corrections](#tide-and-swell-corrections).
10. **Iterate.** Draw a different heading and repeat — filters
   accumulate. **Undo** steps back through the last ten actions;
   **Reset** returns to the initial post-load mask (positives only
   dropped).
11. **Export the trimmed CSV.** **Export trimmed CSV** streams the
    original file chunk-by-chunk and writes `<stem>_trimmed.csv`
    alongside it, original columns and row order preserved. When tide or
    swell corrections are on, `tide (m)`, `heave (m)` and the corrected
    altitude are added as new columns. A live status line shows percent
    complete, rows scanned, elapsed time, and an ETA.
12. **Generate contours from the filtered points.** After that export
    (or when you open a `*_trimmed.csv`), the **Contour map** panel
    appears at the bottom of the page. See the next section — do this
    *after* filtering, not on the raw cloud.

## Tide and swell corrections

The **Corrections** tab removes two vertical errors from
`altitude (m above surface)`:
- **Tide:** surveys from different times don't line up, and there is no
  chart datum.
- **Swell:** boat heave lifts and drops each ping's whole swath.

Every setting applies live. The map, cross-section, histogram, contours
and DEM export all use the corrected altitude. Turning a correction off
restores the recorded values. Corrections never change which points are
kept, so **Undo** and **Reset** are unaffected.

Corrections need a `datetime` column, which SonarView 1.15 and newer
export. Opening the tab reads the ping times once, which takes a few
seconds on a large file.

### Tide

Corrected altitude = altitude + water level above MSL + height of MSL
above the datum. The tide handling is ported from
[pingSurvey](https://github.com/vshie/pingSurvey).

**Online** (the default once selected; needs internet). Tides are
fetched for the survey's time span and median position:
- **US waters:** [NOAA CO-OPS](https://tidesandcurrents.noaa.gov/), from
  the nearest station within 30 km (adjustable).
  - **Full ("reference") stations** give 6-minute measured water level,
    which includes surge and weather.
  - **Subordinate stations** publish only high/low predictions. These
    are joined with cosine interpolation, and their datum offsets are
    scaled from their reference station, so they're marked approximate.
    Off Kona, for example, the nearest station is Kailua Kona
    (subordinate); Kawaihae (reference) is 42 km away.
- **Elsewhere:** [WorldTides](https://www.worldtides.info/), with your
  own API key:
  1. Create a free account at <https://www.worldtides.info/register>
     (100 free credits).
  2. Copy the key from <https://www.worldtides.info/developer>.
  3. Paste it under **Outside the US: WorldTides API key**, then
     **Save** and **Test key**. Each survey uses 1–2 credits.
- **Datum:** LAT (default), MLLW or MSL.
- **Caching:** results are cached per CSV, so reopening works offline.
  **Refresh** fetches again.
- **Where files go:** the key and cache are kept in the app's settings
  folder (`~/Library/Application Support/Omniscan3D Trimmer/tides/` on
  macOS).

**Manual.** Enter heights above chart datum from a tide table. Each
field is labelled with the exact UTC and local time to look up. A
survey longer than an hour also needs the end height, and heights are
interpolated linearly between the two.

### Swell (boat heave)

Heave moves a whole ping's swath up or down together, while the seabed
stays put. The trimmer estimates it from the sonar alone:
1. Grid the kept soundings (1 m cells by default). Each cell's median
   is the seabed; where lines overlap, the swell averages out.
2. For each ping, take the median offset of its soundings from their
   cells, ignoring soundings far from their cell's median.
3. Average the two channels at their own timestamps (heave belongs to
   the boat) and band-pass to wave periods (**2–12 s** by default).
4. Subtract the result. The grid is rebuilt once with the first
   estimate removed, then the estimate is repeated.

**Controls**
- **Periods:** the band of wave periods kept.
- **Strength:** under-corrects when you're unsure (100% = full).
- **Seabed grid:** the cell size for step 1.
- **Re-estimate:** the estimate uses the points kept at the time. Run
  **Drop origin XY outliers**, grid MAD and similar cleaning first, then
  press **Re-estimate**.

**The table**, one row per recording:
- heave std, Hs (≈ 4 × std) and peak period;
- how well the two channels agree.

**Recordings that aren't corrected**
- shorter than 60 s;
- with "swell" over 2 m Hs, or more than 1.6× the session's typical Hs.
  That much offset means position or data errors (e.g. soundings dragged
  onto another line by a GPS dropout), not waves. Clean those
  recordings and **Re-estimate**.

The plot shows the raw ping offsets, the filtered heave and what was
applied, against UTC. Hovering it marks the boat's position on the map.

**ArduPilot .BIN (optional).** Give the path to the autopilot log from
the same trip and press **Load**. The log is synced to the sonar through
GPS time, and gives two more heave measurements:
- **IMU:** attitude-rotated vertical acceleration, double-integrated.
  This is the method from the Odometer extension.
- **GPS altitude:** used below 0.15 Hz, where it is steadier than the IMU.

These **add to** the sonar estimate rather than replacing it. For each
recording:
1. The time lag is found by cross-correlation.
2. Each source's noise is estimated by comparing all three (sonar, IMU,
   GPS) with each other.
3. The sources are mixed in inverse proportion to their noise.

The table shows the .BIN–sonar correlation, the lag and the sonar's
weight. If a recording's sonar estimate is unusable (it disagrees with
the .BIN, or reads metres of "swell"), that recording uses the .BIN
alone. This only happens once the .BIN has matched the sonar on at least
two other recordings (median r ≥ 0.5). Recordings the log doesn't cover
keep the sonar estimate. No pymavlink is needed.

**Limits**
- A sonar-only estimate can't tell heave from seabed bumps along a
  single line with no overlap; overlapping lines are what make it work.
- Expect it to be noisier than a motion sensor. On the 11 Dec 2026 Kona
  trial:
  - The autopilot log put Hs at 0.38–0.44 m in every recording.
  - From the sonar alone, the clean recordings read Hs 0.35–0.56 m and
    tracked the log's heave at r = 0.53–0.72.
  - Two recordings had position errors; without the log they were held
    back, and with it they used the log's heave.
- Long-period swell (over about 12 s) is better left to a .BIN.

## Contour maps (after filtering)

Contours are traced from the **current keep-mask**, not from the unfiltered
CSV. That is the point: filter first, contour second.

The **Contour map** panel shows when:

- you just finished **Export trimmed CSV** in this session, or
- the loaded file is already a `*_trimmed.csv` (or a sibling
  `_trimmed.csv` exists next to it).

### In the UI

1. Finish trimming (auto-filters, corridor lasso, ping reject,
   finishing filters as needed).
2. **Export trimmed CSV** so the mask is saved on disk.
3. Open the **Contour map** disclosure at the bottom of the page.
4. Set minor/major intervals (defaults 0.5 m / 2.0 m; major must be an
   integer multiple of minor). Leave **label as positive depth** on so
   labels read like a chart (e.g. `12.0` for −12 m altitude).
5. Click **Build contours**. The preview (right side of the panel)
   shows the DEM and polylines. Tweak mesh / boundary / cleanup if the
   footprint or lines look wrong, then build again.
6. Tick **GeoPackage**, **GeoTIFF**, and optionally **include DEM
   sidecar**, then **Write output**. Files land next to the CSV.

| Output | What you get |
|---|---|
| **GeoPackage (`_contours.gpkg`)** | Vector layers `contours_minor`, `contours_major` (`LineString`: `elev`, `depth`, `label`, `interval`, `kind`) and `survey_boundary` (`Polygon`). Embedded QML (`useAsDefault=1`) so QGIS shows majors thicker + labelled, minors thin, boundary dashed. Drag-and-drop onto QGIS; stays crisp at any zoom. |
| **GeoTIFF (`_contours.tif`)** | Transparent RGBA raster of the lines with rotated along-line major labels (halo’d). GeoTIFF tags (`ModelPixelScale`, `ModelTiepoint`, `GeoKeyDirectory`). Drops on a basemap with no styling. Line width and type size are baked in at the chosen resolution. |
| **DEM sidecar (`_dem.asc` + `.prj`)** | Optional ASCII grid of the surface used for tracing, for import as a raster in QGIS. |

### Pipeline

1. Stream the two UTM columns from the source CSV (~10 s for a 4 GB
   file). Cached across builds in the session.
2. Grid **kept** points via a single `np.lexsort((depth, cell_id))`;
   each cell's aggregate (median / mean / percentile) is vectorised on
   the sorted runs.
3. Auto-detect the surveyed XY footprint: min-points occupancy →
   morphological closing to bridge gaps → optional fill_holes →
   connected-component labelling → drop regions below a minimum area.
   The grid is then cropped to that footprint so a few origin/GPS
   strays cannot blow out the canvas.
4. Fill small NaN gaps by nearest-neighbour (capped by `max_fill_m`)
   and apply a NaN-aware Gaussian smooth.
5. Trace contours with `contourpy` on the coverage-masked grid; RDP
   simplify and drop polylines shorter than `min_length_m`.
6. Write the selected format(s).

### Parameters (UI and CLI)

- **Contour intervals**: `minor` (m, default 0.5), `major` (m, default
  2.0). Majors are the labelled ones.
- **Mesh**: `cell` (m, default 0.5), `agg` (median/mean/percentile,
  default median), `percentile`, `min pts/cell` (default 3),
  `smooth sigma` (m, default 1.0), `max fill distance` (m, default 1.5).
- **Boundary**: `gap bridge` (m, default 1.0), `min region area`
  (m², default 25), `fill interior holes` (default on).
- **Cleanup**: `simplify tolerance` (m, default 0.15), `min contour
  length` (m, default 5.0).
- **GeoTIFF only**: `resolution` (m/px, default 0.10), `minor width`
  (px, default 1.0), `major width` (px, default 2.0), `label size`
  (px, default 16), `label spacing` (m, default 40).
- **Labels**: `label as positive depth` (default on).

### Headless CLI

Same pipeline without the browser, if you have a source checkout.
Run it against a **trimmed** CSV:

```bash
python -m scripts.contours /path/to/2026-05-09-23-43_trimmed.csv \
    --minor 0.5 --major 2.0 --cell 0.5 \
    --format both --include-dem
```

Outputs next to the input:
`<stem>_contours.gpkg`, `<stem>_contours.tif`, and (with
`--include-dem`) `<stem>_dem.asc`. `python -m scripts.contours --help`
lists every knob.

## Export DEM (GIS surface / Google Earth)

**Export DEM** (top bar) is a different product from the Contour map
panel. It bins the *kept* points onto a regular grid using
`easting (UTM m)` / `northing (UTM m)` and the CSV's
`coordinate projection` (e.g. `UTM zone 5N` → EPSG:32605). Use it when
you want a **depth raster** (or a Google Earth overlay), not
ready-made contour vectors.

Pick **DEM cell (m)**, **aggregation** (`mean` / `min` / `max`), and
**format**, then **Export DEM**. Output is
`<stem>_dem_<agg>_<cell>m.<ext>` next to the source CSV.

### QGIS — extract your own contour lines from the raster

Use **GeoTIFF** (recommended: compressed, tiled, CRS and overviews
embedded) or **ASCII grid** (`.asc` + `.prj` — keep them together).

1. Drag the `.tif` (or `.asc`) onto the QGIS canvas.
2. *(Optional)* Fill swath gaps: **Raster → Analysis → Fill nodata…**,
   optionally **Raster → Analysis → Smooth**.
3. **Raster → Extraction → Contour…**, set an interval (e.g. 0.5 or
   1.0 m) and an attribute name (e.g. `ELEV`).
4. Style/label via **Symbology** / **Labels**.

Depths are negative (below datum); empty cells are NoData `-9999`.

For labelled, styled contours without this QGIS extraction step, use
the **Contour map** panel above instead.

### Google Earth — colorized surface

**KMZ (Google Earth)** bakes a viridis depth gradient into a
transparent PNG (dark = deep, bright = shallow), reprojects to WGS84,
and wraps it as a `<GroundOverlay>`. Double-click the `.kmz` in Google
Earth Pro or import it in Google Earth Web.

The color scale uses the 2nd–98th percentile of depths. Google Earth
shows the colored *surface*, not contour lines. For contours in Earth,
generate them with the Contour map panel or QGIS and export those
vectors to KML.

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
- **Isolated flier removal** → kNN SOR finishing pass

## Memory footprint

Five compact arrays + a bit-packed undo history dominate memory;
nothing else grows with N.

| N (rows) | Steady-state RAM | Load time |
|---:|---:|---:|
| 11M | ~240 MB | ~5–8 s |
| 55M | ~1.15 GB | ~20–30 s |
| 140M | ~2.9 GB | ~1 min |

Export and contour UTM streaming peak at one record batch
(~300–400 MB), independent of file size.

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
    Filters[Auto-filters / depth / power / ping / finishing] --> Mask
    Corr["Corrections tab: tide + heave per ping"] --> Arrays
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

## Out of scope

- Reprojection for the interactive view (it uses the CSV's planar local
  meters). DEM/KMZ/contour writers read the UTM columns and, for KMZ,
  warp to WGS84 — the app does no other datum transforms.
- 3D point-cloud visualization (this tool is 2D map + cross-section,
  plus an optional 3D transect of the corridor).
- Saving/loading filter recipes.
- Sound-velocity refraction correction and full CUBE/uncertainty
  modeling.
- Honoring the `classification` column or filtering by `channel`.

## Project layout

```
point-cloud-trimmer/
  requirements.txt
  requirements-desktop.txt # runtime deps + PyInstaller
  README.md
  packaging/
    desktop.spec           # PyInstaller spec (macOS .app, Windows/Linux onedir)
  trimmer/
    __init__.py
    data.py       # pyarrow load, in-memory state, threaded CSV/DEM export + contour runner
    dem.py        # gridding + GeoTIFF / Esri ASCII Grid / KMZ writers
    filters.py    # keep-mask transforms (auto-filters, ping spec, finishing)
    geom.py       # compass heading, along/across, corridor
    contours.py   # DEM gridding, boundary, contour tracing, GeoPackage + GeoTIFF
    views.py      # Plotly figures (Datashader map, hists, scattergl, contour preview)
    app.py        # Dash layout + callbacks
    combine.py    # streaming multi-CSV concatenate
    launcher.py   # Tk launcher: pick CSVs, combine, open browser
    paths.py      # per-user settings folder (launcher + tide cache)
    timing.py     # per-ping UTC time table for the corrections
    tides.py      # NOAA CO-OPS / WorldTides water levels (from pingSurvey)
    heave.py      # sonar heave estimate, .BIN IMU/GPS heave, fusion
    dataflash.py  # minimal ArduPilot .BIN reader (from Odometer)
    assets/
      style.css
  tests/            # pytest: corrections maths on synthetic surveys
  scripts/
    run.py           # CLI: Dash trimmer
    desktop.py       # desktop launcher
    build_desktop.py # freeze current-OS app
    contours.py      # CLI: headless contours from a trimmed CSV
  .github/workflows/
    build-desktop.yml  # Mac / Windows / Linux freeze on push
```
