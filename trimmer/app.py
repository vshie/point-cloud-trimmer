"""Dash application layout and callbacks for the Omniscan3D trimmer.

State model:
    - The single source of truth is `trimmer.data.STATE.keep_mask`.
    - Callbacks store small derived values (heading, corridor cache, slider
      bounds) in `dcc.Store` components; large arrays are never serialized.
    - Each user action that mutates the mask first calls `STATE.push_history()`
      via `STATE.replace_mask()` so the undo deque captures the previous state.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Optional
from urllib.parse import quote as _urlquote

import numpy as np
from dash import Dash, Input, Output, State, ctx, dcc, html, no_update
from flask import abort, send_from_directory

from . import data as data_module
from . import filters as F
from . import views
from .geom import Heading, corridor, heading_from_line


# Shared style for a label+input group that carries a hover tooltip. The
# `help` cursor hints that an explanation is available on mouseover.
_TIP_GROUP = {
    "display": "inline-flex",
    "alignItems": "center",
    "gap": "6px",
    "cursor": "help",
}


# Whether the loaded CSV should reveal the Contour panel on initial page load.
def _contour_panel_initially_visible(csv_path: Path) -> bool:
    stem = csv_path.stem.lower()
    if "_trimmed" in stem or stem.endswith("trimmed"):
        return True
    sibling = csv_path.with_name(csv_path.stem + "_trimmed.csv")
    return sibling.exists()


# --- helpers --------------------------------------------------------------

def _heading_from_store(payload: Optional[dict]) -> Optional[Heading]:
    if not payload:
        return None
    return Heading(
        cx=float(payload["cx"]),
        cy=float(payload["cy"]),
        theta_deg=float(payload["theta_deg"]),
        length=float(payload.get("length", 0.0)),
    )


def _heading_to_store(h: Heading) -> dict:
    return dict(cx=h.cx, cy=h.cy, theta_deg=h.theta_deg, length=h.length)


def _apply_and_replace(new_mask: np.ndarray) -> tuple[int, int]:
    """AND `new_mask` with the current keep-mask and store with undo.

    Returns `(removed, kept_after)` so the caller can build a status string.
    """
    ds = data_module.get()
    before = ds.kept_count
    combined = ds.keep_mask & new_mask
    ds.replace_mask(combined)
    after = ds.kept_count
    return before - after, after


def _status(label: str, removed: int, kept: int) -> str:
    return f"{label}: removed {removed:,}, now keeping {kept:,}"


def _fmt_duration(seconds: float) -> str:
    """Human-friendly duration: '45s', '3m 24s', '1h 12m 5s'."""
    s = max(0, int(round(seconds)))
    if s < 60:
        return f"{s}s"
    m, s = divmod(s, 60)
    if m < 60:
        return f"{m}m {s:02d}s"
    h, m = divmod(m, 60)
    return f"{h}h {m:02d}m {s:02d}s"


# --- layout ---------------------------------------------------------------

def build_layout(ds: data_module.Dataset) -> html.Div:
    z_min, z_max = float(np.nanmin(ds.depth)), 0.0
    pwr_finite = ds.power[np.isfinite(ds.power)]
    if pwr_finite.size:
        p_min = float(pwr_finite.min())
        p_max = float(pwr_finite.max())
    else:
        p_min, p_max = 0.0, 120.0

    x_min, x_max = float(ds.east.min()), float(ds.east.max())
    y_min, y_max = float(ds.north.min()), float(ds.north.max())
    diag = float(np.hypot(x_max - x_min, y_max - y_min))

    # The top region is a fixed-100vh grid so the collapsible contour
    # panel below can grow / shrink without ever squeezing the map + tabs.
    return html.Div(
        style={
            "fontFamily": "system-ui, -apple-system, Segoe UI, Roboto, sans-serif",
            "backgroundColor": "#111",
            "color": "#eee",
            "minHeight": "100vh",
        },
        children=[
            html.Div(
                id="top-region",
                style={
                    "display": "grid",
                    "gridTemplateRows": "auto auto auto minmax(0, 1fr)",
                    "height": "100vh",
                    "overflow": "hidden",
                },
                children=[
            # Top bar -----------------------------------------------------
            html.Div(
                style={
                    "display": "flex",
                    "alignItems": "center",
                    "gap": "16px",
                    "padding": "10px 14px",
                    "borderBottom": "1px solid #333",
                    "flexWrap": "wrap",
                },
                children=[
                    html.Div(
                        style={"fontWeight": "bold"},
                        children=f"Omniscan3D Trimmer  \u2014  {ds.csv_path.name}",
                    ),
                    html.Div(id="kept-counter", style={"color": "#aaa"}),
                    html.Div(id="last-action", style={"color": "#9cf", "fontSize": "12px"}),
                    html.Button("Undo", id="btn-undo", n_clicks=0),
                    html.Button("Reset", id="btn-reset", n_clicks=0),
                    html.Button(
                        "Export trimmed CSV",
                        id="btn-export",
                        n_clicks=0,
                        style={
                            "backgroundColor": "#2e7d32",
                            "color": "white",
                            "border": "none",
                            "padding": "6px 12px",
                            "cursor": "pointer",
                        },
                    ),
                    html.Span("|", style={"color": "#444"}),
                    html.Label(
                        "DEM cell (m):",
                        title=(
                            "Grid cell size for the DEM raster. Smaller = finer "
                            "contours but larger files."
                        ),
                    ),
                    dcc.Input(
                        id="dem-cell",
                        type="number",
                        value=0.5,
                        step=0.25,
                        min=0.05,
                        style={"width": "70px"},
                    ),
                    dcc.Dropdown(
                        id="dem-agg",
                        options=[
                            {"label": "mean", "value": "mean"},
                            {"label": "min (deepest)", "value": "min"},
                            {"label": "max (shoalest)", "value": "max"},
                        ],
                        value="mean",
                        clearable=False,
                        style={"width": "150px", "color": "#000"},
                    ),
                    dcc.Dropdown(
                        id="dem-format",
                        options=[
                            {"label": "GeoTIFF (.tif)", "value": "gtiff"},
                            {"label": "ASCII grid (.asc)", "value": "asc"},
                            {"label": "KMZ (Google Earth)", "value": "kmz"},
                        ],
                        value="gtiff",
                        clearable=False,
                        style={"width": "180px", "color": "#000"},
                    ),
                    html.Button(
                        "Export DEM",
                        id="btn-export-dem",
                        n_clicks=0,
                        title=(
                            "Bin kept points onto a UTM grid and write a GeoTIFF "
                            "or Esri ASCII Grid for QGIS contouring."
                        ),
                        style={
                            "backgroundColor": "#1565c0",
                            "color": "white",
                            "border": "none",
                            "padding": "6px 12px",
                            "cursor": "pointer",
                        },
                    ),
                    html.Span(id="export-status", style={"color": "#9e9", "marginLeft": "6px"}),
                    dcc.Interval(
                        id="export-interval",
                        interval=500,
                        n_intervals=0,
                        disabled=True,
                    ),
                ],
            ),
            # Auto-filter row --------------------------------------------
            html.Div(
                style={
                    "display": "flex",
                    "alignItems": "center",
                    "gap": "20px",
                    "padding": "8px 14px",
                    "borderBottom": "1px solid #333",
                    "backgroundColor": "#181818",
                    "flexWrap": "wrap",
                },
                children=[
                    html.Span(
                        style={"cursor": "help"},
                        title=(
                            "Auto-filters (tick any, then Apply auto-filters):\n"
                            "- Percentile clip (0.5/99.5): drop the lowest 0.5% and "
                            "highest 99.5% of depths.\n"
                            "- Global MAD (k=5): drop depths more than 5 x MAD from the "
                            "overall median depth.\n"
                            "- Grid MAD: per-cell version using the grid cell / k inputs "
                            "to the right (the workhorse for sonar scatter)."
                        ),
                        children=dcc.Checklist(
                            id="auto-filters",
                            options=[
                                {"label": " Percentile clip (0.5/99.5)", "value": "pct"},
                                {"label": " Global MAD (k=5)", "value": "mad"},
                                {"label": " Grid MAD (k=4, cell=1 m)", "value": "gridmad"},
                            ],
                            value=[],
                            inline=True,
                            labelStyle={"marginRight": "12px"},
                        ),
                    ),
                    html.Div(
                        style={"display": "flex", "gap": "6px", "alignItems": "center"},
                        children=[
                            html.Span(
                                style=_TIP_GROUP,
                                title=(
                                    "Grid MAD cell size (meters). Points are binned into "
                                    "square cells of this size and each point is compared "
                                    "to its own cell's median depth. Smaller cells = more "
                                    "local outlier detection (used by the Grid MAD filter)."
                                ),
                                children=[
                                    html.Label("grid cell (m):"),
                                    dcc.Input(
                                        id="grid-cell",
                                        type="number",
                                        value=1.0,
                                        step=0.25,
                                        min=0.1,
                                        style={"width": "70px"},
                                    ),
                                ],
                            ),
                            html.Span(
                                style=_TIP_GROUP,
                                title=(
                                    "Grid MAD strength (k). A point is dropped if its depth "
                                    "is more than k x MAD from its cell's median depth. "
                                    "Lower k removes more points."
                                ),
                                children=[
                                    html.Label("k:"),
                                    dcc.Input(
                                        id="grid-k",
                                        type="number",
                                        value=4.0,
                                        step=0.5,
                                        min=1.0,
                                        style={"width": "60px"},
                                    ),
                                ],
                            ),
                            html.Button(
                                "Apply auto-filters",
                                id="btn-apply-auto",
                                n_clicks=0,
                            ),
                        ],
                    ),
                    html.Div(
                        style={"display": "flex", "gap": "6px", "alignItems": "center"},
                        children=[
                            html.Span(
                                style=_TIP_GROUP,
                                title=(
                                    "Ping numbers or ranges to remove, comma-separated, "
                                    "e.g. 27346, 27400-27410. Use to drop whole bad pings "
                                    "(boat turns, GPS dropouts, noisy swaths)."
                                ),
                                children=[
                                    html.Label("Reject pings:"),
                                    dcc.Input(
                                        id="ping-reject-spec",
                                        type="text",
                                        placeholder="27346, 27400-27410",
                                        debounce=True,
                                        style={"width": "220px"},
                                    ),
                                ],
                            ),
                            html.Button(
                                "Apply ping reject",
                                id="btn-apply-pingreject",
                                n_clicks=0,
                            ),
                        ],
                    ),
                    html.Span(
                        style=_TIP_GROUP,
                        title=(
                            "Drop a disconnected blob of points near local (0, 0). "
                            "GPS/nav dropouts often land there and stretch the map. "
                            "Only runs if the rest of the survey is clearly hundreds "
                            "of metres away; a survey that actually includes the "
                            "origin is left alone. Undoable; does not rewrite the CSV "
                            "until you export."
                        ),
                        children=html.Button(
                            "Drop origin XY outliers",
                            id="btn-drop-origin-xy",
                            n_clicks=0,
                        ),
                    ),
                ],
            ),
            # Finishing-filter row ---------------------------------------
            html.Div(
                style={
                    "display": "flex",
                    "alignItems": "center",
                    "gap": "20px",
                    "padding": "8px 14px",
                    "borderBottom": "1px solid #333",
                    "backgroundColor": "#181818",
                    "flexWrap": "wrap",
                },
                children=[
                    html.Span(
                        style={"cursor": "help"},
                        title=(
                            "Finishing filters (run AFTER trimming, as a final cleanup):\n"
                            "- Power-weighted grid median: per-cell robust median that "
                            "trusts only the strongest returns, then drops depth outliers "
                            "(uses the PWG cell / k / top % inputs).\n"
                            "- kNN SOR: removes isolated fliers by nearest-neighbor "
                            "distance (uses kNN k / m). Slow on large datasets."
                        ),
                        children=dcc.Checklist(
                            id="finishing-filters",
                            options=[
                                {
                                    "label": " Power-weighted grid median",
                                    "value": "pwg",
                                },
                                {
                                    "label": " kNN SOR  (slow; finishing step only)",
                                    "value": "knn",
                                },
                            ],
                            value=[],
                            inline=True,
                            labelStyle={"marginRight": "12px"},
                        ),
                    ),
                    html.Div(
                        style={"display": "flex", "gap": "6px", "alignItems": "center"},
                        children=[
                            html.Span(
                                style=_TIP_GROUP,
                                title=(
                                    "Power-weighted grid cell size (meters). Square bin "
                                    "size used to compute a trusted per-cell median depth "
                                    "from the strongest returns. Smaller = more local."
                                ),
                                children=[
                                    html.Label("PWG cell (m):"),
                                    dcc.Input(
                                        id="pwg-cell",
                                        type="number",
                                        value=1.0,
                                        step=0.25,
                                        min=0.1,
                                        style={"width": "70px"},
                                    ),
                                ],
                            ),
                            html.Span(
                                style=_TIP_GROUP,
                                title=(
                                    "Power-weighted grid strength (k). Drops points more "
                                    "than k x MAD from the cell's power-weighted median "
                                    "depth. Lower k removes more points."
                                ),
                                children=[
                                    html.Label("k:"),
                                    dcc.Input(
                                        id="pwg-k",
                                        type="number",
                                        value=4.0,
                                        step=0.5,
                                        min=1.0,
                                        style={"width": "60px"},
                                    ),
                                ],
                            ),
                            html.Span(
                                style=_TIP_GROUP,
                                title=(
                                    "Use only the strongest top % of returns (by power dB) "
                                    "within each cell to compute the trusted median depth. "
                                    "Lower % trusts only the very strongest echoes."
                                ),
                                children=[
                                    html.Label("top %:"),
                                    dcc.Input(
                                        id="pwg-top-pct",
                                        type="number",
                                        value=50,
                                        step=5,
                                        min=5,
                                        max=100,
                                        style={"width": "70px"},
                                    ),
                                ],
                            ),
                        ],
                    ),
                    html.Div(
                        style={"display": "flex", "gap": "6px", "alignItems": "center"},
                        children=[
                            html.Span(
                                style=_TIP_GROUP,
                                title=(
                                    "kNN SOR neighbor count (k). Number of nearest "
                                    "neighbors used to measure each point's local density "
                                    "in the statistical outlier removal."
                                ),
                                children=[
                                    html.Label("kNN k:"),
                                    dcc.Input(
                                        id="knn-k",
                                        type="number",
                                        value=8,
                                        step=1,
                                        min=2,
                                        style={"width": "60px"},
                                    ),
                                ],
                            ),
                            html.Span(
                                style=_TIP_GROUP,
                                title=(
                                    "kNN SOR strength (m). Drops points whose mean distance "
                                    "to their k nearest neighbors exceeds mean + m x sigma "
                                    "across all points. Lower m removes more points."
                                ),
                                children=[
                                    html.Label("m:"),
                                    dcc.Input(
                                        id="knn-m",
                                        type="number",
                                        value=3.0,
                                        step=0.5,
                                        min=0.5,
                                        style={"width": "60px"},
                                    ),
                                ],
                            ),
                        ],
                    ),
                    html.Button(
                        "Apply finishing filters",
                        id="btn-apply-finishing",
                        n_clicks=0,
                        title=(
                            "Run only after trimming with the other tools \u2014 this is a "
                            "finishing step. kNN SOR can take 1\u20133 minutes on large "
                            "datasets and is intended to remove residual isolated fliers "
                            "from already-cleaned data."
                        ),
                    ),
                    html.Span(
                        id="finishing-status",
                        style={"color": "#9e9", "marginLeft": "6px", "fontSize": "12px"},
                    ),
                    dcc.Interval(
                        id="filter-interval",
                        interval=750,
                        n_intervals=0,
                        disabled=True,
                    ),
                ],
            ),
            # Main split --------------------------------------------------
            html.Div(
                style={
                    "display": "grid",
                    "gridTemplateColumns": "minmax(0, 1fr) minmax(0, 1fr)",
                    "gap": "8px",
                    "padding": "8px",
                    "overflow": "hidden",
                },
                children=[
                    # Left: top-down map + heading controls
                    html.Div(
                        style={
                            "display": "grid",
                            "gridTemplateRows": "1fr auto",
                            "gap": "8px",
                            "minWidth": 0,
                        },
                        children=[
                            dcc.Graph(
                                id="topdown",
                                config={
                                    "modeBarButtonsToAdd": [
                                        "drawline",
                                        "eraseshape",
                                    ],
                                    "displaylogo": False,
                                },
                                style={"height": "100%", "minHeight": "300px"},
                            ),
                            html.Div(
                                style={
                                    "display": "flex",
                                    "flexDirection": "column",
                                    "gap": "6px",
                                    "padding": "6px 4px",
                                    "borderTop": "1px solid #333",
                                },
                                children=[
                                    # Row 1: heading and origin inputs.
                                    html.Div(
                                        style={
                                            "display": "flex",
                                            "gap": "14px",
                                            "alignItems": "center",
                                            "flexWrap": "wrap",
                                        },
                                        children=[
                                            html.Div(id="heading-readout", style={"color": "#9cf"}),
                                            html.Label("heading (\u00b0):"),
                                            dcc.Input(
                                                id="heading-input",
                                                type="number",
                                                min=0,
                                                max=359.9,
                                                step=0.1,
                                                debounce=True,
                                                style={"width": "80px"},
                                            ),
                                            html.Label("origin E:"),
                                            dcc.Input(
                                                id="origin-x",
                                                type="number",
                                                step=0.5,
                                                debounce=True,
                                                style={"width": "100px"},
                                            ),
                                            html.Label("origin N:"),
                                            dcc.Input(
                                                id="origin-y",
                                                type="number",
                                                step=0.5,
                                                debounce=True,
                                                style={"width": "100px"},
                                            ),
                                        ],
                                    ),
                                    # Row 2: corridor half-width slider on its own row so
                                    # it has the full bar width to render into.
                                    html.Div(
                                        style={
                                            "display": "grid",
                                            "gridTemplateColumns": "auto auto 1fr",
                                            "gap": "10px",
                                            "alignItems": "center",
                                        },
                                        children=[
                                            html.Label(
                                                "Corridor half-width (m):",
                                                style={"whiteSpace": "nowrap"},
                                                title=(
                                                    "Half the across-track width of the corridor "
                                                    "strip around the heading line."
                                                ),
                                            ),
                                            html.Span(
                                                id="half-width-value",
                                                style={
                                                    "color": "#9cf",
                                                    "minWidth": "56px",
                                                    "textAlign": "right",
                                                },
                                                children="0.50 m",
                                            ),
                                            html.Div(
                                                dcc.Slider(
                                                    id="half-width",
                                                    min=0.1,
                                                    max=max(5.0, diag / 50),
                                                    step=0.1,
                                                    value=0.5,
                                                    tooltip={"placement": "bottom"},
                                                    marks=None,
                                                ),
                                                style={"width": "100%", "padding": "0 8px"},
                                            ),
                                        ],
                                    ),
                                ],
                            ),
                        ],
                    ),
                    # Right: tabs
                    dcc.Tabs(
                        id="right-tabs",
                        value="tab-depth",
                        children=[
                            dcc.Tab(
                                label="Depth distribution",
                                value="tab-depth",
                                style={"backgroundColor": "#181818", "color": "#eee"},
                                selected_style={"backgroundColor": "#222", "color": "#fff"},
                                children=html.Div(
                                    style={
                                        "display": "grid",
                                        "gridTemplateRows": "1fr auto auto",
                                        "height": "100%",
                                        "minHeight": "300px",
                                    },
                                    children=[
                                        dcc.Graph(id="depth-hist", style={"height": "100%"}),
                                        dcc.Checklist(
                                            id="hist-corridor-only",
                                            options=[
                                                {"label": " histogram of corridor only", "value": "on"}
                                            ],
                                            value=[],
                                            style={"padding": "4px 8px"},
                                        ),
                                        html.Div(
                                            style={
                                                "padding": "0 14px 8px 14px",
                                                "display": "flex",
                                                "gap": "10px",
                                                "alignItems": "center",
                                            },
                                            children=[
                                                dcc.RangeSlider(
                                                    id="depth-range",
                                                    min=z_min,
                                                    max=z_max,
                                                    step=0.01,
                                                    value=[z_min, z_max],
                                                    tooltip={"placement": "bottom"},
                                                    marks=None,
                                                ),
                                                html.Button(
                                                    "Apply depth range",
                                                    id="btn-apply-depth",
                                                    n_clicks=0,
                                                ),
                                            ],
                                        ),
                                    ],
                                ),
                            ),
                            dcc.Tab(
                                label="Power distribution",
                                value="tab-power",
                                style={"backgroundColor": "#181818", "color": "#eee"},
                                selected_style={"backgroundColor": "#222", "color": "#fff"},
                                children=html.Div(
                                    style={
                                        "display": "grid",
                                        "gridTemplateRows": "1fr auto",
                                        "height": "100%",
                                        "minHeight": "300px",
                                    },
                                    children=[
                                        dcc.Graph(id="power-hist", style={"height": "100%"}),
                                        html.Div(
                                            style={
                                                "padding": "0 14px 8px 14px",
                                                "display": "flex",
                                                "gap": "10px",
                                                "alignItems": "center",
                                            },
                                            children=[
                                                dcc.RangeSlider(
                                                    id="power-range",
                                                    min=p_min,
                                                    max=p_max,
                                                    step=0.1,
                                                    value=[p_min, p_max],
                                                    tooltip={"placement": "bottom"},
                                                    marks=None,
                                                ),
                                                html.Button(
                                                    "Apply power range",
                                                    id="btn-apply-power",
                                                    n_clicks=0,
                                                ),
                                            ],
                                        ),
                                    ],
                                ),
                            ),
                            dcc.Tab(
                                label="Cross-section",
                                value="tab-xsec",
                                style={"backgroundColor": "#181818", "color": "#eee"},
                                selected_style={"backgroundColor": "#222", "color": "#fff"},
                                children=html.Div(
                                    style={
                                        "display": "grid",
                                        # cross-section gets a flexible top half;
                                        # the 3D transect view gets a fixed ~280px slab;
                                        # controls sit on their own auto row.
                                        "gridTemplateRows": "minmax(220px, 1fr) 280px auto",
                                        "height": "100%",
                                        "minHeight": "560px",
                                    },
                                    children=[
                                        dcc.Graph(
                                            id="cross-section",
                                            config={"displaylogo": False},
                                            style={"height": "100%", "minHeight": "200px"},
                                        ),
                                        dcc.Graph(
                                            id="transect-3d",
                                            config={"displaylogo": False},
                                            style={"height": "100%"},
                                        ),
                                        html.Div(
                                            style={
                                                "padding": "6px 14px",
                                                "display": "flex",
                                                "gap": "10px",
                                                "alignItems": "center",
                                            },
                                            children=[
                                                html.Button(
                                                    "Exclude lasso selection",
                                                    id="btn-exclude-lasso",
                                                    n_clicks=0,
                                                ),
                                                html.Button(
                                                    "Keep only lasso selection (in corridor)",
                                                    id="btn-keep-lasso",
                                                    n_clicks=0,
                                                ),
                                                html.Span(id="xsec-status", style={"color": "#999"}),
                                            ],
                                        ),
                                    ],
                                ),
                            ),
                            _corrections_tab(),
                        ],
                    ),
                ],
            ),
                ],
            ),
            # Contour panel (gated on the loaded CSV being a trimmed file
            # or on the export completing during this session). Rendered
            # as a collapsible <details> so expanding it grows the page
            # below the fixed-100vh top region instead of resizing it.
            # `_reveal_contour_panel` opens it after a successful export.
            _contour_panel(ds),

            # Hidden state stores ---------------------------------------
            dcc.Store(id="mask-version", data=0),
            dcc.Store(id="heading-store"),
            dcc.Store(id="corridor-version", data=0),
            dcc.Store(id="xsec-hover-sink"),
            dcc.Store(
                id="bounds-store",
                data=dict(
                    x_min=x_min, x_max=x_max, y_min=y_min, y_max=y_max,
                    z_min=z_min, z_max=z_max, p_min=p_min, p_max=p_max,
                ),
            ),
            dcc.Store(id="contour-result-version", data=0),
            dcc.Store(id="corr-version", data=0),
            dcc.Store(id="corr-hover-sink"),
        ],
    )


# --- Corrections tab -------------------------------------------------------

_CORR_ROW = {
    "display": "flex",
    "gap": "10px",
    "alignItems": "center",
    "flexWrap": "wrap",
    "padding": "4px 10px",
}
_CORR_LABEL = {"color": "#9cf", "fontWeight": 600, "minWidth": "48px"}
_CORR_NOTE = {"color": "#999", "fontSize": "12px"}
_CORR_INPUT = {"width": "70px"}


def _corrections_tab() -> dcc.Tab:
    """Tide and swell (heave) corrections, applied live to every view."""
    return dcc.Tab(
        label="Corrections",
        value="tab-corr",
        style={"backgroundColor": "#181818", "color": "#eee"},
        selected_style={"backgroundColor": "#222", "color": "#fff"},
        children=html.Div(
            style={
                "display": "grid",
                "gridTemplateRows": "auto auto minmax(220px, 1fr) auto",
                "height": "100%",
                "minHeight": "520px",
                "fontSize": "13px",
            },
            children=[
                # Tide ------------------------------------------------------
                html.Div(
                    style={"borderBottom": "1px solid #333", "paddingBottom": "4px"},
                    children=[
                        html.Div(
                            style=_CORR_ROW,
                            children=[
                                html.Span("Tide", style=_CORR_LABEL),
                                dcc.RadioItems(
                                    id="corr-tide-mode",
                                    options=[
                                        {"label": " off", "value": "off"},
                                        {"label": " online (NOAA / WorldTides)", "value": "online"},
                                        {"label": " manual (tide table)", "value": "manual"},
                                    ],
                                    value="off",
                                    inline=True,
                                    inputStyle={"marginLeft": "8px"},
                                ),
                                html.Span(
                                    style=_TIP_GROUP,
                                    title=(
                                        "Depths are reduced to this datum: corrected altitude = "
                                        "altitude + water level above MSL + height of MSL above the datum."
                                    ),
                                    children=[
                                        html.Span("datum"),
                                        dcc.RadioItems(
                                            id="corr-datum",
                                            options=[
                                                {"label": " LAT", "value": "lat"},
                                                {"label": " MLLW", "value": "mllw"},
                                                {"label": " MSL", "value": "msl"},
                                            ],
                                            value="lat",
                                            inline=True,
                                            inputStyle={"marginLeft": "6px"},
                                        ),
                                    ],
                                ),
                                html.Span(
                                    style=_TIP_GROUP,
                                    title="Use the nearest NOAA station within this distance; otherwise WorldTides.",
                                    children=[
                                        html.Span("station within"),
                                        dcc.Input(
                                            id="corr-station-km", type="number", value=30, min=1,
                                            step=1, debounce=True, style=_CORR_INPUT,
                                        ),
                                        html.Span("km"),
                                    ],
                                ),
                                html.Button("Refresh", id="btn-corr-tide-refresh", n_clicks=0),
                            ],
                        ),
                        html.Div(
                            id="corr-manual-row",
                            style={**_CORR_ROW, "display": "none"},
                            children=[
                                html.Span("", style=_CORR_LABEL),
                                html.Span("height above chart datum (m) at"),
                                html.Span(id="corr-tide-start-label", style=_CORR_NOTE),
                                dcc.Input(id="corr-tide-start", type="number", step=0.01,
                                          debounce=True, placeholder="start", style=_CORR_INPUT),
                                html.Span(id="corr-tide-end-label", style=_CORR_NOTE),
                                dcc.Input(id="corr-tide-end", type="number", step=0.01,
                                          debounce=True, placeholder="end", style=_CORR_INPUT),
                            ],
                        ),
                        html.Div(
                            style=_CORR_ROW,
                            children=[
                                html.Span("", style=_CORR_LABEL),
                                html.Span(id="corr-tide-info", style=_CORR_NOTE),
                            ],
                        ),
                        html.Details(
                            style={"padding": "0 10px 2px 68px", "color": "#999", "fontSize": "12px"},
                            children=[
                                html.Summary("Outside the US: WorldTides API key"),
                                html.Div(
                                    style={**_CORR_ROW, "padding": "4px 0"},
                                    children=[
                                        dcc.Input(id="corr-wt-key", type="password",
                                                  placeholder="paste key", style={"width": "220px"}),
                                        html.Button("Save", id="btn-corr-wt-save", n_clicks=0),
                                        html.Button("Test key", id="btn-corr-wt-test", n_clicks=0),
                                        html.Span(id="corr-wt-status"),
                                    ],
                                ),
                                html.Div(
                                    "Free account at worldtides.info/register (100 free credits), then "
                                    "copy the key from worldtides.info/developer. Each survey uses 1-2 credits."
                                ),
                            ],
                        ),
                    ],
                ),
                # Swell -----------------------------------------------------
                html.Div(
                    style={"borderBottom": "1px solid #333", "paddingBottom": "4px"},
                    children=[
                        html.Div(
                            style=_CORR_ROW,
                            children=[
                                html.Span("Swell", style=_CORR_LABEL),
                                dcc.Checklist(
                                    id="corr-swell",
                                    options=[{"label": " remove boat heave", "value": "on"}],
                                    value=[],
                                ),
                                html.Span(
                                    style=_TIP_GROUP,
                                    title=(
                                        "Each ping's offset from a gridded seabed, band-passed to these wave "
                                        "periods, is taken as heave. Re-estimate after filtering for a cleaner signal."
                                    ),
                                    children=[
                                        html.Span("seabed grid"),
                                        dcc.Input(id="corr-cell", type="number", value=1.0, min=0.25,
                                                  step=0.25, debounce=True, style=_CORR_INPUT),
                                        html.Span("m"),
                                    ],
                                ),
                                html.Button("Re-estimate", id="btn-corr-estimate", n_clicks=0),
                                html.Span(
                                    style=_TIP_GROUP,
                                    title=(
                                        "Optional ArduPilot log from the same trip. Its IMU and GPS heave are "
                                        "time-synced and mixed with the sonar estimate, weighted by how noisy each is."
                                    ),
                                    children=[
                                        html.Span(".BIN"),
                                        dcc.Input(id="corr-bin-path", type="text", debounce=True,
                                                  placeholder="/path/to/00000139.BIN", style={"width": "240px"}),
                                    ],
                                ),
                                html.Button("Load", id="btn-corr-bin-load", n_clicks=0),
                                dcc.Checklist(
                                    id="corr-use-bin",
                                    options=[{"label": " use .BIN", "value": "on"}],
                                    value=["on"],
                                ),
                            ],
                        ),
                        html.Div(
                            style=_CORR_ROW,
                            children=[
                                html.Span("", style=_CORR_LABEL),
                                html.Span("periods (s)"),
                                html.Div(
                                    style={"width": "320px"},
                                    children=dcc.RangeSlider(
                                        id="corr-band", min=0.5, max=30, step=0.5, value=[2, 12],
                                        marks={v: str(v) for v in (1, 5, 10, 15, 20, 25, 30)},
                                        tooltip={"placement": "bottom"},
                                    ),
                                ),
                                html.Span("strength"),
                                html.Div(
                                    style={"width": "180px"},
                                    children=dcc.Slider(
                                        id="corr-strength", min=0, max=100, step=5, value=100,
                                        marks={0: "0%", 50: "50%", 100: "100%"},
                                        tooltip={"placement": "bottom"},
                                    ),
                                ),
                            ],
                        ),
                    ],
                ),
                dcc.Graph(
                    id="corr-figure",
                    config={"displaylogo": False},
                    style={"height": "100%", "minHeight": "220px"},
                ),
                html.Div(
                    style={"padding": "4px 10px 8px 10px"},
                    children=[
                        html.Div(id="corr-status", style={"color": "#ccc"}),
                        html.Div(id="corr-summary"),
                        dcc.Interval(id="corr-interval", interval=500, disabled=True),
                    ],
                ),
            ],
        ),
    )


def _contour_panel(ds: data_module.Dataset) -> html.Div:
    """Bottom-of-page panel: DEM gridding, contour generation and export.

    Kept fully self-contained so it can be lifted or hidden without
    touching the rest of the layout.
    """
    visible = _contour_panel_initially_visible(ds.csv_path)

    def _num(id_: str, value, step, min_: Optional[float] = None, max_: Optional[float] = None, width: str = "80px"):
        return dcc.Input(
            id=id_, type="number", value=value, step=step,
            min=min_, max=max_, style={"width": width},
        )

    def _label(text: str, tooltip: str = ""):
        return html.Label(text, title=tooltip, style={"whiteSpace": "nowrap"})

    section_style = {
        "display": "flex",
        "flexWrap": "wrap",
        "gap": "10px",
        "alignItems": "center",
        "padding": "6px 10px",
        "backgroundColor": "#161616",
        "borderRadius": "4px",
    }

    # Rendered as <details> so the panel is a native disclosure widget:
    # collapsed it is just the summary bar (does not touch the top region),
    # expanded it grows the page below without resizing the map + tabs.
    return html.Details(
        id="contour-panel",
        open=visible,
        style={
            "display": "block" if visible else "none",
            "borderTop": "2px solid #444",
            "backgroundColor": "#141414",
        },
        children=[
            html.Summary(
                "Contour map",
                style={
                    "padding": "10px 14px",
                    "cursor": "pointer",
                    "userSelect": "none",
                    "fontSize": "14px",
                    "fontWeight": "600",
                    "color": "#eee",
                    "backgroundColor": "#161616",
                },
            ),
            html.Div(
                style={
                    "display": "grid",
                    "gridTemplateColumns": "minmax(0, 1fr) minmax(0, 1fr)",
                    "gap": "10px",
                    "padding": "10px 14px",
                },
                children=[
            # Left column: controls and status.
            html.Div(
                style={"display": "flex", "flexDirection": "column", "gap": "8px", "minWidth": 0},
                children=[
                    html.Div(
                        style={"display": "flex", "gap": "12px", "alignItems": "center"},
                        children=[
                            html.Div("Contour map", style={"fontWeight": "bold", "fontSize": "15px"}),
                            html.Span(id="contour-status", style={"color": "#9cf", "fontSize": "12px"}),
                        ],
                    ),

                    # Contour intervals -----------------------------------
                    html.Div(
                        style=section_style,
                        children=[
                            _label("Contour intervals:"),
                            _label("minor (m):", "Depth spacing between minor contours."),
                            _num("contour-minor", 0.5, 0.1, 0.05, None, "72px"),
                            _label("major (m):", "Depth spacing between major (labelled) contours."),
                            _num("contour-major", 2.0, 0.5, 0.1, None, "72px"),
                            dcc.Checklist(
                                id="contour-label-depth",
                                options=[{"label": " label as positive depth", "value": "on"}],
                                value=["on"],
                                style={"marginLeft": "12px", "color": "#ccc"},
                            ),
                        ],
                    ),

                    # Mesh -------------------------------------------------
                    html.Div(
                        style=section_style,
                        children=[
                            _label("Mesh:"),
                            _label("cell (m):", "DEM cell size."),
                            _num("contour-cell", 0.5, 0.1, 0.05, None, "72px"),
                            _label("aggregation:", "Per-cell reduction of the raw points."),
                            dcc.Dropdown(
                                id="contour-agg",
                                options=[
                                    {"label": "median", "value": "median"},
                                    {"label": "mean", "value": "mean"},
                                    {"label": "percentile", "value": "percentile"},
                                ],
                                value="median",
                                clearable=False,
                                style={"width": "130px", "color": "#111"},
                            ),
                            _label("percentile:", "Only used when aggregation = percentile."),
                            _num("contour-pct", 50.0, 5.0, 0.0, 100.0, "72px"),
                            _label("min pts/cell:", "Cells below this get treated as empty."),
                            _num("contour-min-pts", 3, 1, 1, None, "72px"),
                            _label("smooth sigma (m):", "Gaussian smoothing radius before contouring."),
                            _num("contour-smooth", 1.0, 0.1, 0.0, None, "72px"),
                            _label("max fill (m):", "Fill NaN gaps up to this distance via nearest-neighbour."),
                            _num("contour-fill", 1.5, 0.1, 0.0, None, "72px"),
                        ],
                    ),

                    # Boundary --------------------------------------------
                    html.Div(
                        style=section_style,
                        children=[
                            _label("Boundary:"),
                            _label("gap bridge (m):", "Radius of the morphological closing used to bridge survey-line gaps."),
                            _num("contour-bridge", 1.0, 0.1, 0.0, None, "72px"),
                            _label("min region (m^2):", "Discard survey regions smaller than this."),
                            _num("contour-min-region", 25.0, 5.0, 0.0, None, "80px"),
                            dcc.Checklist(
                                id="contour-fill-holes",
                                options=[{"label": " fill interior holes", "value": "on"}],
                                value=["on"],
                                style={"marginLeft": "12px", "color": "#ccc"},
                            ),
                        ],
                    ),

                    # Cleanup ---------------------------------------------
                    html.Div(
                        style=section_style,
                        children=[
                            _label("Cleanup:"),
                            _label("simplify (m):", "Douglas-Peucker tolerance."),
                            _num("contour-simplify", 0.15, 0.05, 0.0, None, "72px"),
                            _label("min length (m):", "Drop polylines shorter than this."),
                            _num("contour-min-length", 5.0, 1.0, 0.0, None, "72px"),
                        ],
                    ),

                    html.Div(
                        style={"display": "flex", "gap": "10px", "alignItems": "center", "marginTop": "6px"},
                        children=[
                            html.Button(
                                "Build contours",
                                id="btn-contour-build",
                                n_clicks=0,
                                style={
                                    "backgroundColor": "#1976d2",
                                    "color": "white",
                                    "border": "none",
                                    "padding": "6px 12px",
                                    "cursor": "pointer",
                                    "fontWeight": "bold",
                                },
                            ),
                            html.Span(
                                id="contour-build-progress",
                                style={"color": "#9cf", "fontSize": "12px"},
                            ),
                            dcc.Interval(
                                id="contour-interval",
                                interval=750,
                                n_intervals=0,
                                disabled=True,
                            ),
                        ],
                    ),

                    # Output format & write --------------------------------
                    html.Div(
                        style={
                            **section_style,
                            "flexDirection": "column",
                            "alignItems": "stretch",
                            "marginTop": "8px",
                        },
                        children=[
                            html.Div(
                                style={"display": "flex", "gap": "16px", "alignItems": "center", "flexWrap": "wrap"},
                                children=[
                                    _label("Output format:"),
                                    dcc.RadioItems(
                                        id="contour-format",
                                        options=[
                                            {"label": " GeoPackage (.gpkg)", "value": "gpkg"},
                                            {"label": " GeoTIFF (transparent overlay)", "value": "geotiff"},
                                            {"label": " Both", "value": "both"},
                                        ],
                                        value="gpkg",
                                        inline=True,
                                        style={"color": "#ccc"},
                                        labelStyle={"marginRight": "12px"},
                                    ),
                                    dcc.Checklist(
                                        id="contour-include-dem",
                                        options=[{"label": " also write DEM (.asc)", "value": "on"}],
                                        value=[],
                                        style={"color": "#ccc"},
                                    ),
                                ],
                            ),
                            html.Div(
                                id="contour-geotiff-options",
                                style={
                                    "display": "none",
                                    "gap": "10px",
                                    "alignItems": "center",
                                    "flexWrap": "wrap",
                                    "padding": "4px 6px",
                                    "backgroundColor": "#101010",
                                    "borderRadius": "4px",
                                },
                                children=[
                                    _label("GeoTIFF resolution (m/px):"),
                                    _num("contour-tif-res", 0.10, 0.02, 0.02, None, "80px"),
                                    _label("minor width (px):"),
                                    _num("contour-tif-minor-w", 1.0, 0.5, 0.5, None, "72px"),
                                    _label("major width (px):"),
                                    _num("contour-tif-major-w", 2.5, 0.5, 0.5, None, "72px"),
                                    _label("label size (px):"),
                                    _num("contour-tif-label-size", 22, 1, 6, None, "72px"),
                                    _label("label spacing (m):"),
                                    _num("contour-tif-label-spacing", 40.0, 5.0, 5.0, None, "72px"),
                                    _label("minor color:"),
                                    dcc.Input(
                                        id="contour-tif-minor-color",
                                        type="color", value="#ffd800",
                                        style={"width": "40px", "height": "24px", "padding": 0, "border": "none", "background": "transparent"},
                                    ),
                                    _label("major color:"),
                                    dcc.Input(
                                        id="contour-tif-major-color",
                                        type="color", value="#00ff00",
                                        style={"width": "40px", "height": "24px", "padding": 0, "border": "none", "background": "transparent"},
                                    ),
                                    _label("label color:"),
                                    dcc.Input(
                                        id="contour-tif-label-color",
                                        type="color", value="#000000",
                                        style={"width": "40px", "height": "24px", "padding": 0, "border": "none", "background": "transparent"},
                                    ),
                                ],
                            ),
                            html.Div(
                                style={"display": "flex", "gap": "10px", "alignItems": "center", "marginTop": "4px"},
                                children=[
                                    html.Button(
                                        "Write output",
                                        id="btn-contour-write",
                                        n_clicks=0,
                                        style={
                                            "backgroundColor": "#2e7d32",
                                            "color": "white",
                                            "border": "none",
                                            "padding": "6px 12px",
                                            "cursor": "pointer",
                                            "fontWeight": "bold",
                                        },
                                        disabled=True,
                                    ),
                                    html.Span(id="contour-write-progress", style={"color": "#9e9", "fontSize": "12px"}),
                                ],
                            ),
                            html.Div(id="contour-downloads", style={"marginTop": "6px", "display": "flex", "flexDirection": "column", "gap": "4px"}),
                        ],
                    ),
                ],
            ),

            # Right column: preview.
            html.Div(
                style={"display": "flex", "flexDirection": "column", "minWidth": 0},
                children=[
                    dcc.Graph(
                        id="contour-preview",
                        config={"displaylogo": False},
                        style={"height": "620px"},
                    ),
                ],
            ),
                ],
            ),
        ],
    )


# --- callbacks ------------------------------------------------------------

def register_callbacks(app: Dash) -> None:
    @app.callback(
        Output("topdown", "figure"),
        Output("kept-counter", "children"),
        Input("mask-version", "data"),
        Input("heading-store", "data"),
        Input("half-width", "value"),
    )
    def _update_topdown(_mask_version, heading_payload, half_width):
        ds = data_module.get()
        heading = _heading_from_store(heading_payload)
        fig = views.top_down_figure(
            east=ds.east,
            north=ds.north,
            depth=ds.depth,
            keep_mask=ds.keep_mask,
            heading=heading,
            half_width=float(half_width or 0.5),
        )
        counter = f"kept {ds.kept_count:,} / {ds.n:,}"
        return fig, counter

    @app.callback(
        Output("heading-store", "data"),
        Output("heading-readout", "children"),
        Output("heading-input", "value"),
        Output("origin-x", "value"),
        Output("origin-y", "value"),
        Input("topdown", "relayoutData"),
        Input("heading-input", "value"),
        Input("origin-x", "value"),
        Input("origin-y", "value"),
        State("heading-store", "data"),
        State("bounds-store", "data"),
        prevent_initial_call=True,
    )
    def _update_heading(relayout, h_in, ox_in, oy_in, current, bounds):
        trigger = ctx.triggered_id
        heading = _heading_from_store(current)

        if trigger == "topdown" and relayout:
            shapes = relayout.get("shapes") or []
            new_shape = None
            for key, val in relayout.items():
                if key.startswith("shapes[") and isinstance(val, dict):
                    if val.get("type") == "line":
                        new_shape = val
            if not new_shape:
                for s in shapes:
                    if isinstance(s, dict) and s.get("type") == "line":
                        new_shape = s
            if new_shape is None:
                return no_update, no_update, no_update, no_update, no_update
            try:
                x0 = float(new_shape["x0"])
                y0 = float(new_shape["y0"])
                x1 = float(new_shape["x1"])
                y1 = float(new_shape["y1"])
            except (KeyError, TypeError, ValueError):
                return no_update, no_update, no_update, no_update, no_update
            heading = heading_from_line(x0, y0, x1, y1)

        elif trigger == "heading-input" and h_in is not None and heading is not None:
            heading = Heading(
                cx=heading.cx,
                cy=heading.cy,
                theta_deg=float(h_in) % 360.0,
                length=heading.length,
            )
        elif trigger in ("origin-x", "origin-y") and heading is not None:
            cx = float(ox_in) if ox_in is not None else heading.cx
            cy = float(oy_in) if oy_in is not None else heading.cy
            heading = Heading(
                cx=cx, cy=cy, theta_deg=heading.theta_deg, length=heading.length
            )
        else:
            return no_update, no_update, no_update, no_update, no_update

        if heading is None:
            return no_update, no_update, no_update, no_update, no_update

        # Fallback line length if the user only typed a heading without drawing.
        if heading.length <= 0:
            diag = float(np.hypot(bounds["x_max"] - bounds["x_min"], bounds["y_max"] - bounds["y_min"]))
            heading = Heading(cx=heading.cx, cy=heading.cy, theta_deg=heading.theta_deg, length=diag * 0.25)

        readout = f"heading {heading.theta_deg:6.1f}\u00b0  origin ({heading.cx:.1f}, {heading.cy:.1f}) m"
        return (
            _heading_to_store(heading),
            readout,
            round(heading.theta_deg, 1),
            round(heading.cx, 2),
            round(heading.cy, 2),
        )

    @app.callback(
        Output("cross-section", "figure"),
        Output("transect-3d", "figure"),
        Output("corridor-version", "data"),
        Input("heading-store", "data"),
        Input("half-width", "value"),
        Input("mask-version", "data"),
        Input("depth-range", "value"),
        State("corridor-version", "data"),
    )
    def _update_cross_section(heading_payload, half_width, _mv, depth_rng, corr_version):
        ds = data_module.get()
        heading = _heading_from_store(heading_payload)
        if heading is None:
            ds.cross_section_sample_local = None
            return (
                views._empty_figure("Cross-section (draw a line on the map)"),
                views._empty_figure("Transect 3D (draw a line on the map)"),
                corr_version,
            )
        hw = float(half_width or 0.5)
        idx, along_idx, across_idx = corridor(
            east=ds.east,
            north=ds.north,
            heading=heading,
            half_width=hw,
            keep_mask=ds.keep_mask,
        )
        # Caches kept on the Dataset rather than in a dcc.Store because the
        # arrays can be many MB.
        ds.corridor_idx = idx
        fig, sample_local = views.cross_section_figure(
            corridor_idx=idx,
            along=along_idx,
            across=across_idx,
            depth=ds.depth,
            east=ds.east,
            north=ds.north,
            heading=heading,
            half_width=hw,
            selected_depth_range=tuple(depth_rng) if depth_rng else None,
        )
        ds.cross_section_sample_local = sample_local
        transect_fig = views.transect_3d_figure(
            corridor_idx=idx,
            along=along_idx,
            across=across_idx,
            depth=ds.depth,
            sample_local=sample_local,
            half_width=hw,
            selected_depth_range=tuple(depth_rng) if depth_rng else None,
        )
        return fig, transect_fig, (corr_version or 0) + 1

    @app.callback(
        Output("depth-hist", "figure"),
        Input("mask-version", "data"),
        Input("depth-range", "value"),
        Input("hist-corridor-only", "value"),
        Input("corridor-version", "data"),
    )
    def _update_depth_hist(_mv, depth_rng, corridor_only, _cv):
        ds = data_module.get()
        if corridor_only and ds.corridor_idx is not None and ds.corridor_idx.size:
            mask = np.zeros(ds.n, dtype=bool)
            mask[ds.corridor_idx] = True
            mask &= ds.keep_mask
            title = "Depth distribution (corridor)"
        else:
            mask = ds.keep_mask
            title = "Depth distribution"
        return views.depth_histogram_figure(
            depth=ds.depth,
            mask=mask,
            selected_range=tuple(depth_rng) if depth_rng else None,
            title=title,
        )

    @app.callback(
        Output("power-hist", "figure"),
        Input("mask-version", "data"),
        Input("power-range", "value"),
    )
    def _update_power_hist(_mv, power_rng):
        ds = data_module.get()
        return views.power_histogram_figure(
            power=ds.power,
            mask=ds.keep_mask,
            selected_range=tuple(power_rng) if power_rng else None,
        )

    @app.callback(
        Output("mask-version", "data", allow_duplicate=True),
        Output("last-action", "children", allow_duplicate=True),
        Input("btn-apply-auto", "n_clicks"),
        State("auto-filters", "value"),
        State("grid-cell", "value"),
        State("grid-k", "value"),
        State("mask-version", "data"),
        prevent_initial_call=True,
    )
    def _apply_auto(_n, choices, cell, k, version):
        if not choices:
            return no_update, "auto-filters: no checkboxes selected"
        ds = data_module.get()
        m = np.ones(ds.n, dtype=bool)
        applied: list[str] = []
        if "pct" in choices:
            m &= F.percentile_clip(ds.depth, 0.5, 99.5)
            applied.append("percentile 0.5/99.5")
        if "mad" in choices:
            m &= F.mad_clip(ds.depth, k=5.0)
            applied.append("global MAD k=5")
        if "gridmad" in choices:
            m &= F.grid_mad_clip(
                ds.east, ds.north, ds.depth,
                cell=float(cell or 1.0),
                k=float(k or 4.0),
            )
            applied.append(f"grid MAD cell={float(cell or 1.0):g} k={float(k or 4.0):g}")
        removed, kept = _apply_and_replace(m)
        return (version or 0) + 1, _status(f"auto-filters [{', '.join(applied)}]", removed, kept)

    @app.callback(
        Output("mask-version", "data", allow_duplicate=True),
        Output("last-action", "children", allow_duplicate=True),
        Input("btn-drop-origin-xy", "n_clicks"),
        State("mask-version", "data"),
        prevent_initial_call=True,
    )
    def _drop_origin_xy(_n, version):
        ds = data_module.get()
        m = F.drop_origin_xy_outliers(ds.east, ds.north)
        would_drop = int((ds.keep_mask & ~m).sum())
        if would_drop == 0:
            return no_update, (
                "origin XY: no disconnected blob near (0, 0) "
                "(survey reaches the origin, or none of the kept points are there)"
            )
        removed, kept = _apply_and_replace(m)
        return (version or 0) + 1, _status("origin XY outliers", removed, kept)

    @app.callback(
        Output("mask-version", "data", allow_duplicate=True),
        Output("last-action", "children", allow_duplicate=True),
        Input("btn-apply-depth", "n_clicks"),
        State("depth-range", "value"),
        State("mask-version", "data"),
        prevent_initial_call=True,
    )
    def _apply_depth(_n, depth_rng, version):
        if not depth_rng:
            return no_update, no_update
        ds = data_module.get()
        zmin, zmax = float(depth_rng[0]), float(depth_rng[1])
        removed, kept = _apply_and_replace(F.depth_range(ds.depth, zmin, zmax))
        return (version or 0) + 1, _status(
            f"depth range [{zmin:.2f}, {zmax:.2f}] m", removed, kept
        )

    @app.callback(
        Output("mask-version", "data", allow_duplicate=True),
        Output("last-action", "children", allow_duplicate=True),
        Input("btn-apply-power", "n_clicks"),
        State("power-range", "value"),
        State("mask-version", "data"),
        prevent_initial_call=True,
    )
    def _apply_power(_n, power_rng, version):
        if not power_rng:
            return no_update, no_update
        ds = data_module.get()
        pmin, pmax = float(power_rng[0]), float(power_rng[1])
        removed, kept = _apply_and_replace(F.power_threshold(ds.power, pmin, pmax))
        return (version or 0) + 1, _status(
            f"power range [{pmin:.1f}, {pmax:.1f}] dB", removed, kept
        )

    @app.callback(
        Output("mask-version", "data", allow_duplicate=True),
        Output("last-action", "children", allow_duplicate=True),
        Input("btn-apply-pingreject", "n_clicks"),
        State("ping-reject-spec", "value"),
        State("mask-version", "data"),
        prevent_initial_call=True,
    )
    def _apply_pingreject(_n, spec, version):
        if not spec:
            return no_update, "ping reject: spec is empty"
        ds = data_module.get()
        bad = F.parse_ping_spec(spec)
        if bad.size == 0:
            return no_update, "ping reject: spec parsed to zero pings"
        removed, kept = _apply_and_replace(F.ping_reject(ds.ping, bad))
        return (version or 0) + 1, _status(
            f"ping reject ({bad.size:,} pings)", removed, kept
        )

    @app.callback(
        Output("mask-version", "data", allow_duplicate=True),
        Output("xsec-status", "children"),
        Output("last-action", "children", allow_duplicate=True),
        Input("btn-exclude-lasso", "n_clicks"),
        Input("btn-keep-lasso", "n_clicks"),
        State("cross-section", "selectedData"),
        State("mask-version", "data"),
        prevent_initial_call=True,
    )
    def _apply_lasso(_excl, _keep, selected, version):
        ds = data_module.get()
        if ds.corridor_idx is None or ds.corridor_idx.size == 0:
            return no_update, "no corridor; draw a heading line first", no_update
        if not selected or not selected.get("points"):
            return no_update, "no points selected", no_update
        points = selected["points"]
        sample = ds.cross_section_sample_local

        # Prefer pointIndex against the cached sample; customdata is a fallback
        # for older Plotly versions where pointIndex is occasionally absent.
        plotted_idx: list[int] = []
        for p in points:
            pi = p.get("pointIndex")
            if pi is None:
                pi = p.get("pointNumber")
            if pi is not None:
                plotted_idx.append(int(pi))

        if plotted_idx and sample is not None and sample.size:
            arr = np.asarray(plotted_idx, dtype=np.int64)
            valid = (arr >= 0) & (arr < sample.size)
            local = sample[arr[valid]]
        else:
            cd_list = []
            for p in points:
                cd = p.get("customdata")
                if cd is None:
                    continue
                cd_list.append(cd[0] if isinstance(cd, (list, tuple)) else cd)
            if not cd_list:
                return no_update, "selection had no plotted points", no_update
            local = np.asarray(cd_list, dtype=np.int64)

        if local.size == 0:
            return no_update, "selection had no plotted points", no_update

        global_idx = ds.corridor_idx[local]

        trigger = ctx.triggered_id
        before = ds.kept_count
        if trigger == "btn-exclude-lasso":
            new_mask = ds.keep_mask.copy()
            new_mask[global_idx] = False
            ds.replace_mask(new_mask)
            label = f"lasso exclude ({local.size:,} sel.)"
        else:
            new_mask = ds.keep_mask.copy()
            corridor_mask = np.zeros(ds.n, dtype=bool)
            corridor_mask[ds.corridor_idx] = True
            new_mask &= ~corridor_mask
            new_mask[global_idx] = True
            ds.replace_mask(new_mask)
            label = f"lasso keep-only ({local.size:,} sel.)"
        removed = before - ds.kept_count
        kept_after = ds.kept_count
        return (
            (version or 0) + 1,
            f"{label}: removed {removed:,}",
            _status(label, removed, kept_after),
        )

    # Live readout for the half-width slider so the current value is always
    # visible without hovering for the tooltip.
    app.clientside_callback(
        """
        function(v) {
            if (v === null || v === undefined) return '';
            var n = Number(v);
            if (!isFinite(n)) return '';
            return n.toFixed(2) + ' m';
        }
        """,
        Output("half-width-value", "children"),
        Input("half-width", "value"),
    )

    # Hover-marker: clientside callback that calls Plotly.restyle directly on
    # the top-down chart. Bypasses the server entirely so hover stays smooth,
    # and uses the underlying Plotly.js API so the marker reliably re-renders
    # from an initially empty trace.
    app.clientside_callback(
        """
        function(hoverData) {
            try {
                var idx = %d;
                var root = document.getElementById('topdown');
                if (!root) return '';
                // Plotly attaches the chart as the first descendant with the
                // js-plotly-plot class.
                var gd = root.classList && root.classList.contains('js-plotly-plot')
                    ? root
                    : root.querySelector('.js-plotly-plot');
                if (!gd || !window.Plotly) return '';
                var x = [], y = [];
                if (hoverData && hoverData.points && hoverData.points.length > 0) {
                    var cd = hoverData.points[0].customdata;
                    if (cd && cd.length >= 3) {
                        x = [cd[1]];
                        y = [cd[2]];
                    }
                }
                window.Plotly.restyle(gd, {x: [x], y: [y]}, [idx]);
            } catch (e) {
                if (window.console && console.warn) {
                    console.warn('xsec-hover restyle failed:', e);
                }
            }
            return '';
        }
        """ % views.XSEC_HOVER_TRACE,
        Output("xsec-hover-sink", "data"),
        Input("cross-section", "hoverData"),
        prevent_initial_call=True,
    )

    @app.callback(
        Output("mask-version", "data", allow_duplicate=True),
        Output("last-action", "children", allow_duplicate=True),
        Input("btn-undo", "n_clicks"),
        State("mask-version", "data"),
        prevent_initial_call=True,
    )
    def _undo(_n, version):
        ds = data_module.get()
        if not ds.undo():
            return no_update, "undo: nothing to undo"
        return (version or 0) + 1, f"undo: now keeping {ds.kept_count:,}"

    @app.callback(
        Output("mask-version", "data", allow_duplicate=True),
        Output("last-action", "children", allow_duplicate=True),
        Input("btn-reset", "n_clicks"),
        State("mask-version", "data"),
        prevent_initial_call=True,
    )
    def _reset(_n, version):
        ds = data_module.get()
        ds.reset()
        return (version or 0) + 1, f"reset: now keeping {ds.kept_count:,}"

    @app.callback(
        Output("export-status", "children"),
        Output("export-interval", "disabled"),
        Output("btn-export", "disabled"),
        Output("btn-export-dem", "disabled"),
        Output("btn-apply-finishing", "disabled", allow_duplicate=True),
        Input("btn-export", "n_clicks"),
        prevent_initial_call=True,
    )
    def _start_export(_n):
        ds = data_module.get()
        if ds.is_filtering():
            return (
                "cannot export: finishing filters are running",
                True,
                False,
                False,
                True,
            )
        if ds.is_exporting():
            return "export already in progress", False, True, True, True
        out = ds.csv_path.with_name(ds.csv_path.stem + "_trimmed.csv")
        ds.start_export(out)
        return f"starting export -> {out.name} ...", False, True, True, True

    @app.callback(
        Output("export-status", "children", allow_duplicate=True),
        Output("export-interval", "disabled", allow_duplicate=True),
        Output("btn-export", "disabled", allow_duplicate=True),
        Output("btn-export-dem", "disabled", allow_duplicate=True),
        Output("btn-apply-finishing", "disabled", allow_duplicate=True),
        Input("btn-export-dem", "n_clicks"),
        State("dem-cell", "value"),
        State("dem-agg", "value"),
        State("dem-format", "value"),
        prevent_initial_call=True,
    )
    def _start_dem_export(_n, cell, agg, fmt):
        ds = data_module.get()
        if ds.is_filtering():
            return (
                "cannot export: finishing filters are running",
                True,
                False,
                False,
                True,
            )
        if ds.is_exporting():
            return "export already in progress", False, True, True, True
        try:
            cell_v = float(cell or 0.5)
        except (TypeError, ValueError):
            cell_v = 0.5
        if cell_v <= 0:
            cell_v = 0.5
        agg_v = str(agg or "mean")
        fmt_v = str(fmt) if str(fmt) in ("gtiff", "asc", "kmz") else "asc"
        ext = {"gtiff": "tif", "kmz": "kmz"}.get(fmt_v, "asc")
        epsg = ds.epsg or 32605
        out = ds.csv_path.with_name(
            f"{ds.csv_path.stem}_dem_{agg_v}_{cell_v:g}m.{ext}"
        )
        ds.start_dem_export(out, cell_v, agg_v, epsg, fmt_v)
        kind = {"gtiff": "GeoTIFF", "kmz": "KMZ"}.get(fmt_v, "ASCII grid")
        return (
            f"starting DEM export ({kind}, {agg_v}, {cell_v:g} m, EPSG:{epsg}) -> {out.name} ...",
            False,
            True,
            True,
            True,
        )

    @app.callback(
        Output("export-status", "children", allow_duplicate=True),
        Output("export-interval", "disabled", allow_duplicate=True),
        Output("btn-export", "disabled", allow_duplicate=True),
        Output("btn-export-dem", "disabled", allow_duplicate=True),
        Output("btn-apply-finishing", "disabled", allow_duplicate=True),
        Input("export-interval", "n_intervals"),
        prevent_initial_call=True,
    )
    def _poll_export(_n):
        ds = data_module.get()
        s = ds.export_state
        phase = s.get("phase", "idle")
        if phase == "running":
            rows_p = int(s.get("rows_processed", 0))
            rows_w = int(s.get("rows_written", 0))
            rows_t = int(s.get("rows_total", 1))
            progress = float(s.get("progress", 0.0))
            elapsed = float(s.get("elapsed", 0.0))
            pct = progress * 100.0
            if elapsed > 0.5 and progress > 0.01:
                eta = elapsed / progress - elapsed
                eta_s = f", ETA {_fmt_duration(eta)}"
            else:
                eta_s = ""
            msg = (
                f"exporting {pct:5.1f}%  scanned {rows_p:,}/{rows_t:,},  "
                f"wrote {rows_w:,},  elapsed {_fmt_duration(elapsed)}{eta_s}"
            )
            return msg, False, True, True, True
        if phase == "done":
            done_msg = s.get("message") or (
                f"wrote {int(s.get('rows_written', 0)):,} / {int(s.get('rows_total', 0)):,} "
                f"rows to {Path(s.get('out_path') or '').name} "
                f"in {_fmt_duration(float(s.get('elapsed', 0.0)))}"
            )
            return done_msg, True, False, False, False
        if phase == "error":
            return (
                f"export failed: {s.get('error', 'unknown error')}",
                True,
                False,
                False,
                False,
            )
        return no_update, True, False, False, False

    @app.callback(
        Output("finishing-status", "children"),
        Output("filter-interval", "disabled"),
        Output("btn-apply-finishing", "disabled"),
        Output("btn-export", "disabled", allow_duplicate=True),
        Output("btn-export-dem", "disabled", allow_duplicate=True),
        Output("last-action", "children", allow_duplicate=True),
        Input("btn-apply-finishing", "n_clicks"),
        State("finishing-filters", "value"),
        State("pwg-cell", "value"),
        State("pwg-k", "value"),
        State("pwg-top-pct", "value"),
        State("knn-k", "value"),
        State("knn-m", "value"),
        prevent_initial_call=True,
    )
    def _start_finishing(_n, choices, pwg_cell, pwg_k, pwg_top_pct, knn_k, knn_m):
        ds = data_module.get()
        if not choices:
            return (
                "no finishing filters selected",
                True,
                False,
                False,
                False,
                "finishing: no checkboxes selected",
            )
        if ds.is_exporting():
            return (
                "cannot run finishing filters while export is in progress",
                True,
                False,
                True,
                True,
                no_update,
            )
        if ds.is_filtering():
            return (
                "finishing filters already running",
                False,
                True,
                True,
                True,
                no_update,
            )
        params = {
            "run_pwg": "pwg" in choices,
            "run_knn": "knn" in choices,
            "pwg_cell": float(pwg_cell or 1.0),
            "pwg_k": float(pwg_k or 4.0),
            "pwg_top_pct": float(pwg_top_pct or 50.0),
            "knn_k": int(knn_k or 8),
            "knn_m": float(knn_m or 3.0),
            "knn_chunk": 500_000,
        }
        started = ds.start_finishing(params)
        if not started:
            return (
                "finishing filters already running",
                False,
                True,
                True,
                True,
                no_update,
            )
        label = ", ".join(c for c in ("pwg", "knn") if c in choices)
        return (
            f"starting finishing filters [{label}] ...",
            False,
            True,
            True,
            True,
            f"finishing [{label}]: started",
        )

    @app.callback(
        Output("finishing-status", "children", allow_duplicate=True),
        Output("filter-interval", "disabled", allow_duplicate=True),
        Output("btn-apply-finishing", "disabled", allow_duplicate=True),
        Output("btn-export", "disabled", allow_duplicate=True),
        Output("btn-export-dem", "disabled", allow_duplicate=True),
        Output("mask-version", "data", allow_duplicate=True),
        Output("last-action", "children", allow_duplicate=True),
        Input("filter-interval", "n_intervals"),
        State("mask-version", "data"),
        prevent_initial_call=True,
    )
    def _poll_finishing(_n, version):
        ds = data_module.get()
        s = ds.filter_state
        phase = s.get("phase", "idle")
        applied = s.get("applied") or []
        if phase == "running":
            stage = s.get("stage", "")
            progress = float(s.get("progress", 0.0))
            elapsed = float(s.get("elapsed", 0.0))
            pct = progress * 100.0
            if elapsed > 0.5 and progress > 0.01:
                eta = elapsed / progress - elapsed
                eta_s = f", ETA {_fmt_duration(eta)}"
            else:
                eta_s = ""
            msg = (
                f"finishing: {stage}  {pct:5.1f}%  "
                f"elapsed {_fmt_duration(elapsed)}{eta_s}"
            )
            return msg, False, True, True, True, no_update, no_update
        if phase == "done":
            removed = int(s.get("removed", 0))
            kept_after = int(s.get("kept_after", 0))
            elapsed = float(s.get("elapsed", 0.0))
            labels = ", ".join(applied) if applied else "finishing"
            msg = (
                f"finishing [{labels}]: removed {removed:,}, now keeping "
                f"{kept_after:,} ({_fmt_duration(elapsed)})"
            )
            return (
                f"done in {_fmt_duration(elapsed)}",
                True,
                False,
                False,
                False,
                (version or 0) + 1,
                msg,
            )
        if phase == "error":
            err = s.get("error", "unknown error")
            return (
                f"finishing failed: {err}",
                True,
                False,
                False,
                False,
                no_update,
                f"finishing failed: {err}",
            )
        return no_update, True, False, False, False, no_update, no_update


    # --- Contour panel callbacks ----------------------------------------

    @app.callback(
        Output("contour-geotiff-options", "style"),
        Input("contour-format", "value"),
        prevent_initial_call=False,
    )
    def _show_geotiff_options(fmt):
        show = fmt in ("geotiff", "both")
        return {
            "display": "flex" if show else "none",
            "gap": "10px",
            "alignItems": "center",
            "flexWrap": "wrap",
            "padding": "4px 6px",
            "backgroundColor": "#101010",
            "borderRadius": "4px",
        }

    @app.callback(
        Output("contour-panel", "style"),
        Output("contour-panel", "open"),
        Input("export-interval", "n_intervals"),
        State("contour-panel", "style"),
        State("contour-panel", "open"),
        prevent_initial_call=True,
    )
    def _reveal_contour_panel(_n, current_style, is_open):
        ds = data_module.get()
        current_style = dict(current_style or {})
        # Already visible? nothing to do.
        if current_style.get("display") == "block":
            return no_update, no_update
        if ds.export_state.get("phase") == "done":
            current_style["display"] = "block"
            # Auto-expand on the first reveal so the user immediately sees
            # the contour controls; they can collapse it manually afterward.
            return current_style, True
        return no_update, no_update

    @app.callback(
        Output("contour-build-progress", "children"),
        Output("contour-interval", "disabled"),
        Output("btn-contour-build", "disabled"),
        Input("btn-contour-build", "n_clicks"),
        State("contour-cell", "value"),
        State("contour-agg", "value"),
        State("contour-pct", "value"),
        State("contour-min-pts", "value"),
        State("contour-smooth", "value"),
        State("contour-fill", "value"),
        State("contour-bridge", "value"),
        State("contour-min-region", "value"),
        State("contour-fill-holes", "value"),
        State("contour-simplify", "value"),
        State("contour-min-length", "value"),
        State("contour-minor", "value"),
        State("contour-major", "value"),
        prevent_initial_call=True,
    )
    def _start_contour_build(
        _n, cell, agg, pct, min_pts, smooth, fill_dist,
        bridge, min_region, fill_holes, simplify, min_length,
        minor, major,
    ):
        ds = data_module.get()
        if ds.is_contouring():
            return "contours: already running", False, True

        try:
            if minor is None or float(minor) <= 0:
                raise ValueError("minor interval must be > 0")
            if major is None or float(major) <= 0:
                raise ValueError("major interval must be > 0")
            ratio = float(major) / float(minor)
            if abs(ratio - round(ratio)) > 1e-4:
                raise ValueError(
                    f"major ({major}) must be an integer multiple of minor ({minor})"
                )
        except (ValueError, TypeError) as e:
            return f"contours: bad intervals -- {e}", True, False

        params = {
            "cell": float(cell or 0.5),
            "agg": str(agg or "median"),
            "percentile": float(pct or 50.0),
            "min_pts_per_cell": int(min_pts or 3),
            "gap_bridge_m": float(bridge or 1.0),
            "fill_holes": ("on" in (fill_holes or [])),
            "min_region_m2": float(min_region or 25.0),
            "max_fill_m": float(fill_dist or 1.5),
            "smooth_sigma_m": float(smooth or 1.0),
            "minor_interval": float(minor),
            "major_interval": float(major),
            "simplify_tol_m": float(simplify or 0.15),
            "min_length_m": float(min_length or 5.0),
        }
        started = ds.start_contour_build(params)
        if not started:
            return "contours: already running", False, True
        return "contours: starting...", False, True

    @app.callback(
        Output("contour-status", "children"),
        Output("contour-build-progress", "children", allow_duplicate=True),
        Output("contour-write-progress", "children"),
        Output("contour-interval", "disabled", allow_duplicate=True),
        Output("btn-contour-build", "disabled", allow_duplicate=True),
        Output("btn-contour-write", "disabled"),
        Output("contour-result-version", "data"),
        Output("contour-downloads", "children"),
        Input("contour-interval", "n_intervals"),
        State("contour-result-version", "data"),
        prevent_initial_call=True,
    )
    def _poll_contour(_n, cur_version):
        ds = data_module.get()
        s = ds.contour_state
        phase = s.get("phase", "idle")
        job = s.get("job", "")
        version = int(s.get("result_version", 0))
        summary = s.get("summary", "")
        outputs = s.get("outputs", []) or []

        build_msg = no_update
        write_msg = no_update
        interval_disabled = no_update
        btn_build_disabled = no_update
        btn_write_disabled = no_update
        version_out = no_update if version == (cur_version or 0) else version
        downloads_out = no_update
        status = no_update

        if phase == "running":
            stage = s.get("stage", "")
            progress = float(s.get("progress", 0.0)) * 100.0
            elapsed = float(s.get("elapsed", 0.0))
            if elapsed > 0.5 and progress > 1:
                eta = elapsed / (progress / 100.0) - elapsed
                eta_s = f", ETA {_fmt_duration(eta)}"
            else:
                eta_s = ""
            msg = f"{stage}  {progress:5.1f}%  elapsed {_fmt_duration(elapsed)}{eta_s}"
            if job == "build":
                build_msg = msg
            else:
                write_msg = msg
            interval_disabled = False
            btn_build_disabled = True
            btn_write_disabled = True
            status = f"running: {job}"

        elif phase == "done":
            elapsed = float(s.get("elapsed", 0.0))
            done_msg = f"done in {_fmt_duration(elapsed)}"
            if job == "build":
                build_msg = done_msg
                status = summary
                # The result just changed; the preview will refresh via the
                # version store.
                if ds.contour_result is not None:
                    btn_write_disabled = False
            else:
                write_msg = done_msg
                if outputs:
                    links = _download_children(outputs)
                    downloads_out = links
                    status = summary
                btn_write_disabled = False
            interval_disabled = True
            btn_build_disabled = False

        elif phase == "error":
            err = s.get("error", "unknown error")
            msg = f"error: {err}"
            if job == "build":
                build_msg = msg
            else:
                write_msg = msg
            interval_disabled = True
            btn_build_disabled = False
            btn_write_disabled = ds.contour_result is None
            status = msg

        else:
            interval_disabled = True

        return (
            status,
            build_msg,
            write_msg,
            interval_disabled,
            btn_build_disabled,
            btn_write_disabled,
            version_out,
            downloads_out,
        )

    @app.callback(
        Output("contour-preview", "figure"),
        Input("contour-result-version", "data"),
    )
    def _render_contour_preview(_v):
        ds = data_module.get()
        return views.contour_preview_figure(ds.contour_result)

    @app.callback(
        Output("contour-write-progress", "children", allow_duplicate=True),
        Output("contour-interval", "disabled", allow_duplicate=True),
        Output("btn-contour-write", "disabled", allow_duplicate=True),
        Output("btn-contour-build", "disabled", allow_duplicate=True),
        Input("btn-contour-write", "n_clicks"),
        State("contour-format", "value"),
        State("contour-include-dem", "value"),
        State("contour-label-depth", "value"),
        State("contour-tif-res", "value"),
        State("contour-tif-minor-w", "value"),
        State("contour-tif-major-w", "value"),
        State("contour-tif-label-size", "value"),
        State("contour-tif-label-spacing", "value"),
        State("contour-tif-minor-color", "value"),
        State("contour-tif-major-color", "value"),
        State("contour-tif-label-color", "value"),
        prevent_initial_call=True,
    )
    def _start_contour_write(
        _n, fmt, include_dem, label_depth,
        tif_res, tif_minor_w, tif_major_w, tif_label_size, tif_label_spacing,
        tif_minor_color, tif_major_color, tif_label_color,
    ):
        ds = data_module.get()
        if ds.contour_result is None:
            return "write: build contours first", True, True, False
        if ds.is_contouring():
            return "already running", False, True, True

        # <input type="color"> returns #RRGGBB; append fixed alpha so that
        # minors softly fade in dense clusters while majors and labels stay
        # fully opaque. Users can pick any hue; alpha is handled here.
        def _with_alpha(hex_str: Optional[str], default_rgb: str, alpha_hex: str) -> str:
            s = (hex_str or default_rgb).strip().lower()
            if not s.startswith("#"):
                s = "#" + s
            if len(s) == 7:
                s = s + alpha_hex
            return s

        params = {
            "format": str(fmt or "gpkg"),
            "include_dem": ("on" in (include_dem or [])),
            "label_positive_depth": ("on" in (label_depth or [])),
            "geotiff_resolution": float(tif_res or 0.10),
            "geotiff_minor_width": float(tif_minor_w or 1.0),
            "geotiff_major_width": float(tif_major_w or 2.5),
            "geotiff_label_size": int(tif_label_size or 22),
            "geotiff_label_spacing": float(tif_label_spacing or 40.0),
            "geotiff_minor_color": _with_alpha(tif_minor_color, "#ffd800", "cc"),
            "geotiff_major_color": _with_alpha(tif_major_color, "#00ff00", "ff"),
            "geotiff_label_color": _with_alpha(tif_label_color, "#000000", "ff"),
            "base_name": ds.csv_path.stem,
        }
        out_dir = ds.csv_path.parent
        started = ds.start_contour_write(out_dir, params)
        if not started:
            return "could not start write", True, False, False
        return "writing...", False, True, True


# --- helpers for the contour panel ----------------------------------------


def _download_children(outputs: list) -> list:
    """Turn a list of {path, format} dicts into inline download links."""
    items: list = []
    for o in outputs:
        p = Path(o.get("path", ""))
        if not p.exists():
            continue
        fmt = o.get("format", "").upper()
        size_kb = p.stat().st_size / 1024
        if size_kb >= 1024:
            size_s = f"{size_kb/1024:.1f} MB"
        else:
            size_s = f"{size_kb:.1f} KB"
        href = f"/contours/download/{_urlquote(p.name)}"
        items.append(
            html.Div(
                style={"display": "flex", "gap": "8px", "alignItems": "baseline"},
                children=[
                    html.A(
                        p.name,
                        href=href,
                        download=p.name,
                        style={"color": "#9cf", "textDecoration": "underline"},
                    ),
                    html.Span(f"({fmt}, {size_s})", style={"color": "#888", "fontSize": "11px"}),
                ],
            )
        )
    if not items:
        return [html.Span("no outputs to link", style={"color": "#888", "fontSize": "12px"})]
    return items


# --- Corrections tab callbacks ---------------------------------------------

def _fmt_utc_local(t: float) -> str:
    """'00:06:01 UTC (14:06 local, 11 Dec)' for a tide-table lookup label."""
    from datetime import datetime, timezone

    utc = datetime.fromtimestamp(t, tz=timezone.utc)
    local = utc.astimezone()
    return f"{utc:%Y-%m-%d %H:%M:%S} UTC ({local:%H:%M} local, {local:%d %b})"


def _tide_info_text(info: dict) -> list:
    if not info:
        return []
    if info.get("message"):
        return [info["message"]]
    parts: list = []
    if info.get("mode") == "online":
        dist = info.get("distance_km")
        sid = info.get("station_id")
        station = f"{info.get('station') or ''}{f' ({sid})' if sid else ''}"
        parts.append(
            f"{info.get('provider')}: {station}"
            + (f", {dist:g} km away" if isinstance(dist, (int, float)) else "")
            + f" · {info.get('product')}"
            + (" · approximate" if info.get("approximate") else "")
            + (" · cached" if info.get("cached") else "")
        )
        parts.append(
            f" · MSL is {info.get('msl_above_datum', 0):.3f} m above {info.get('datum')}"
        )
    if info.get("range"):
        lo, hi = info["range"]
        parts.append(f" · during the survey {lo:.2f} to {hi:.2f} m above {info.get('datum')}")
    for w in info.get("warnings") or []:
        parts.append(html.Div(w, style={"color": "#ffb74d"}))
    if info.get("attribution"):
        parts.append(html.Div(info["attribution"], style={"color": "#777"}))
    return parts


def _corr_summary(result: dict) -> html.Table | str:
    stats = result.get("stats") or []
    if not stats:
        return ""
    has_bin = any(s.bin_status for s in stats)
    head = ["recording", "UTC", "length", "channels agree", "heave std", "Hs ≈ 4·std", "peak period"]
    if has_bin:
        head += [".BIN corr", "lag", "sonar weight"]
    warn = {"color": "#ffb74d"}
    rows = []
    for s in sorted(stats, key=lambda s: s.t_start):
        span = f"{_fmt_hms(s.t_start)}–{_fmt_hms(s.t_end)}"
        agree = "" if not np.isfinite(s.channel_corr) else f"r = {s.channel_corr:.2f}"
        cells = [s.recording + 1, span, _fmt_duration(s.t_end - s.t_start), agree]
        if s.status == "ok":
            cells += [f"{s.std:.3f} m", f"{s.hs:.2f} m", f"{s.tp:.1f} s"]
        else:
            note = {
                "short": "too short to correct (under 60 s)",
                "sparse": "too few soundings",
                "unreliable": f"not applied: {s.hs:.1f} m 'swell' means position or data errors; "
                              "clean this recording, then Re-estimate",
                "suspect": f"not applied: Hs {s.hs:.2f} m is far above the other recordings; "
                           "check its positions, clean, then Re-estimate",
            }.get(s.status, s.status)
            cells += [html.Span(note, style=warn), "", ""]
        if has_bin:
            if s.bin_status == "used":
                cells += [f"{s.bin_corr:.2f}", f"{s.bin_lag:+.1f} s", f"{100 * s.sonar_weight:.0f}%"]
            elif s.bin_status == "bin_only":
                cells += [
                    html.Span(f"{s.bin_corr:.2f}: sonar unusable, .BIN only", style=warn),
                    f"{s.bin_lag:+.1f} s",
                    "0%",
                ]
            elif s.bin_status == "low_corr":
                cells += [html.Span(f"{s.bin_corr:.2f} (not used)", style=warn), "", "100%"]
            else:
                cells += [html.Span("not covered", style={"color": "#999"}), "", ""]
        rows.append(html.Tr([html.Td(c, style={"padding": "1px 8px"}) for c in cells]))
    return html.Table(
        [html.Tr([html.Th(h, style={"padding": "1px 8px", "color": "#9cf", "textAlign": "left"}) for h in head])]
        + rows,
        style={"fontSize": "12px", "borderCollapse": "collapse", "marginTop": "4px"},
    )


def _fmt_hms(t: float) -> str:
    from datetime import datetime, timezone

    return f"{datetime.fromtimestamp(t, tz=timezone.utc):%H:%M:%S}"


def _register_corrections_callbacks(app: Dash) -> None:
    @app.callback(
        Output("corr-interval", "disabled"),
        Output("corr-status", "children"),
        Input("right-tabs", "value"),
        Input("corr-tide-mode", "value"),
        Input("btn-corr-tide-refresh", "n_clicks"),
        Input("corr-station-km", "value"),
        Input("corr-swell", "value"),
        Input("btn-corr-estimate", "n_clicks"),
        Input("btn-corr-bin-load", "n_clicks"),
        State("corr-cell", "value"),
        State("corr-bin-path", "value"),
        prevent_initial_call=True,
    )
    def _corr_start(tab, tide_mode, _refresh, km, swell, _est, _bin, cell, bin_path):
        ds = data_module.get()
        trig = ctx.triggered_id
        jobs: list[tuple[str, dict]] = []
        tide_params = {"max_station_km": float(km or 30), "prefer_measured": True}
        if trig == "right-tabs":
            if tab == "tab-corr" and ds.ping_groups is None:
                jobs.append(("timing", {}))
        elif trig == "corr-tide-mode":
            if tide_mode == "online" and ds.tide_result is None:
                jobs.append(("tide", tide_params))
            elif tide_mode == "manual" and ds.ping_groups is None:
                jobs.append(("timing", {}))
        elif trig in ("btn-corr-tide-refresh", "corr-station-km"):
            if tide_mode == "online":
                jobs.append(("tide", {**tide_params, "refresh": trig == "btn-corr-tide-refresh"}))
        elif trig == "corr-swell":
            if swell and ds.heave_raw is None:
                jobs.append(("heave", {"cell": cell}))
        elif trig == "btn-corr-estimate":
            jobs.append(("heave", {"cell": cell}))
        elif trig == "btn-corr-bin-load":
            if not (bin_path or "").strip():
                return no_update, "enter the path of the ArduPilot .BIN first"
            jobs.append(("bin", {"path": bin_path}))
        if not jobs:
            return no_update, no_update
        for job, params in jobs:
            ds.start_corrections_job(job, params)
        return False, "working..."

    @app.callback(
        Output("corr-status", "children", allow_duplicate=True),
        Output("corr-interval", "disabled", allow_duplicate=True),
        Output("corr-version", "data"),
        Input("corr-interval", "n_intervals"),
        prevent_initial_call=True,
    )
    def _corr_poll(_n):
        ds = data_module.get()
        s = ds.corr_state
        phase = s.get("phase")
        if phase == "running":
            label = {"timing": "ping times", "tide": "tide", "heave": "swell estimate", "bin": ".BIN"}.get(
                s.get("job"), s.get("job")
            )
            return (
                f"{label}: {s.get('stage', '')} {100 * float(s.get('progress', 0)):.0f}%  "
                f"({_fmt_duration(float(s.get('elapsed', 0)))})",
                False,
                no_update,
            )
        if phase == "error":
            return (
                html.Span(f"failed: {s.get('error')}", style={"color": "#ff8a80"}),
                True,
                int(s.get("version", 0)),
            )
        return "", True, int(s.get("version", 0))

    @app.callback(
        Output("mask-version", "data", allow_duplicate=True),
        Output("last-action", "children", allow_duplicate=True),
        Output("corr-figure", "figure"),
        Output("corr-summary", "children"),
        Output("corr-tide-info", "children"),
        Output("corr-manual-row", "style"),
        Output("corr-tide-start-label", "children"),
        Output("corr-tide-end-label", "children"),
        Output("depth-range", "min"),
        Output("depth-range", "max"),
        Output("depth-range", "value"),
        Output("contour-result-version", "data", allow_duplicate=True),
        Input("corr-version", "data"),
        Input("corr-tide-mode", "value"),
        Input("corr-datum", "value"),
        Input("corr-tide-start", "value"),
        Input("corr-tide-end", "value"),
        Input("corr-swell", "value"),
        Input("corr-band", "value"),
        Input("corr-strength", "value"),
        Input("corr-use-bin", "value"),
        State("mask-version", "data"),
        State("contour-result-version", "data"),
        prevent_initial_call=True,
    )
    def _corr_live(_cv, tide_mode, datum, t_start, t_end, swell, band, strength, use_bin, version, crv):
        ds = data_module.get()
        manual_style = {**_CORR_ROW, "display": "flex" if tide_mode == "manual" else "none"}
        g = ds.ping_groups
        if g is None:
            fig = views.corrections_figure(None, ds.east, ds.north, {})
            return (no_update, no_update, fig, "", "", manual_style, "", "",
                    no_update, no_update, no_update, no_update)
        start_lbl = f"start {_fmt_utc_local(g.t_start)}"
        span = g.t_end - g.t_start
        end_lbl = (
            f"end {_fmt_utc_local(g.t_end)}" if span > 3600
            else f"(end not needed: survey is {_fmt_duration(span)})"
        )
        if ds.is_exporting() or ds.is_filtering() or ds.is_contouring():
            return (no_update, "corrections: wait for the running export / filter / contour job, "
                    "then change a setting again", no_update, no_update, no_update, manual_style,
                    start_lbl, end_lbl, no_update, no_update, no_update, no_update)
        params = {
            "tide_mode": tide_mode or "off",
            "datum": datum or "lat",
            "manual_start": t_start,
            "manual_end": t_end,
            "swell": bool(swell),
            "band_s": tuple(band or (2.0, 12.0)),
            "strength": float(100 if strength is None else strength) / 100.0,
            "use_bin": bool(use_bin),
        }
        before = ds.depth is not ds.depth_raw
        result = ds.apply_corrections(params)
        fig = views.corrections_figure(g, ds.east, ds.north, result)
        label = ds.corrections_info.get("label")
        msg = f"corrections: {label}" if label else "corrections: off (raw altitude)"
        if swell and ds.heave_raw is None:
            msg += " · estimating swell..."
        if not label and not before:
            # Nothing changed on screen; keep the views as they are.
            return (no_update, msg, fig, _corr_summary(result), _tide_info_text(result.get("tide")),
                    manual_style, start_lbl, end_lbl, no_update, no_update, no_update, no_update)
        z_min = float(np.nanmin(ds.depth))
        z_max = max(0.0, float(np.nanmax(ds.depth[ds.keep_mask]))) if ds.keep_mask.any() else 0.0
        return (
            (version or 0) + 1,
            msg,
            fig,
            _corr_summary(result),
            _tide_info_text(result.get("tide")),
            manual_style,
            start_lbl,
            end_lbl,
            z_min,
            z_max,
            [z_min, z_max],
            (crv or 0) + 1,
        )

    @app.callback(
        Output("corr-wt-status", "children"),
        Input("btn-corr-wt-save", "n_clicks"),
        Input("btn-corr-wt-test", "n_clicks"),
        State("corr-wt-key", "value"),
        prevent_initial_call=True,
    )
    def _corr_worldtides(_save, _test, key):
        from . import tides

        svc = data_module.get().tide_service()
        try:
            if ctx.triggered_id == "btn-corr-wt-save":
                svc.set_worldtides_key(key or "")
                cfg = svc.public_config()
                return f"saved {cfg['worldtides_key_masked']}" if cfg["worldtides_key_set"] else "key cleared"
            res = svc.test_worldtides_key((key or "").strip() or svc.worldtides_key())
            return f"key works ({res.get('call_count')} credits used so far)"
        except tides.TideError as e:
            return html.Span(str(e), style={"color": "#ff8a80"})
        except OSError as e:
            return html.Span(f"couldn't save the key: {e}", style={"color": "#ff8a80"})

    # Hovering the heave plot marks the boat's position on the map, using the
    # same direct Plotly.restyle as the cross-section hover.
    app.clientside_callback(
        """
        function(hoverData) {
            try {
                var root = document.getElementById('topdown');
                if (!root) return '';
                var gd = root.classList && root.classList.contains('js-plotly-plot')
                    ? root : root.querySelector('.js-plotly-plot');
                if (!gd || !window.Plotly) return '';
                var x = [], y = [];
                if (hoverData && hoverData.points) {
                    for (var i = 0; i < hoverData.points.length; i++) {
                        var cd = hoverData.points[i].customdata;
                        if (cd && cd.length >= 3 && cd[1] !== null) { x = [cd[1]]; y = [cd[2]]; break; }
                    }
                }
                window.Plotly.restyle(gd, {x: [x], y: [y]}, [%d]);
            } catch (e) {}
            return '';
        }
        """ % views.XSEC_HOVER_TRACE,
        Output("corr-hover-sink", "data"),
        Input("corr-figure", "hoverData"),
        prevent_initial_call=True,
    )


# --- entry point ----------------------------------------------------------

def _register_download_endpoint(app: Dash, out_dir: Path) -> None:
    """Serve files from `out_dir` at /contours/download/<name>.

    The output directory is fixed at app construction so path traversal
    cannot reach unrelated parts of the filesystem; each requested file is
    resolved and rechecked to sit strictly under `out_dir`.
    """
    out_dir_resolved = out_dir.resolve()

    @app.server.route("/contours/download/<path:name>")
    def _contour_download(name: str):
        candidate = (out_dir_resolved / name).resolve()
        try:
            candidate.relative_to(out_dir_resolved)
        except ValueError:
            abort(404)
        if not candidate.exists() or not candidate.is_file():
            abort(404)
        return send_from_directory(
            str(out_dir_resolved), candidate.name, as_attachment=True
        )


def _assets_folder() -> Path:
    """Resolve `trimmer/assets` for both source checkouts and a frozen .app."""
    here = Path(__file__).resolve().parent / "assets"
    if here.is_dir():
        return here
    meipass = getattr(sys, "_MEIPASS", None)
    if meipass:
        alt = Path(meipass) / "trimmer" / "assets"
        if alt.is_dir():
            return alt
    return here


def build_app(csv_path: str | Path) -> Dash:
    ds = data_module.load(csv_path)
    assets_path = _assets_folder()
    app = Dash(
        __name__,
        title=f"Omniscan3D Trimmer - {ds.csv_path.name}",
        assets_folder=str(assets_path),
    )
    app.layout = build_layout(ds)
    register_callbacks(app)
    _register_corrections_callbacks(app)
    _register_download_endpoint(app, ds.csv_path.parent)
    return app
