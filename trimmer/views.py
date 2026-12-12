"""Plotly figure builders for the trimmer UI.

The top-down map is rendered server-side with Datashader and embedded into
a Plotly figure as a background image, with the axes set to the data's
local-meter coordinates. Drawn shapes (line, rect) therefore live in real
meters and can be read back directly. Histograms and the cross-section are
built from numpy arrays.
"""

from __future__ import annotations

import base64
import io
from typing import Optional

import datashader as ds
import datashader.transfer_functions as tf
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from PIL import Image

from .geom import Heading

MAP_PIXELS = 800
CROSS_SECTION_PLOT_CAP = 100_000
DEPTH_BINS = 300
POWER_BINS = 200

# Vertex budget for the contour preview trace so browsers stay responsive.
CONTOUR_PREVIEW_VERTEX_CAP = 60_000
# Number of majors to label on the preview.
CONTOUR_PREVIEW_LABEL_CAP = 40
# Max heatmap dimension for the DEM background in the preview.
CONTOUR_PREVIEW_HEATMAP_MAX = 500

# Viridis palette as an explicit hex list. datashader's `tf.shade(cmap=...)`
# takes a list of colors (or a bokeh/colorcet palette object), not a name
# string -- passing "viridis" raises `Unknown color`.
VIRIDIS_HEX: list[str] = [
    "#440154", "#482777", "#3f4a8a", "#31678e", "#26838f",
    "#1f9d8a", "#6cce5a", "#b6de2b", "#fee825",
]

# Trace index of the "X" marker overlaid on the top-down map when the user
# hovers a point in the cross-section. Always present so a Patch-based
# update can address `figure.data[XSEC_HOVER_TRACE]` unconditionally.
XSEC_HOVER_TRACE = 1


def _hover_marker_trace() -> go.Scatter:
    return go.Scatter(
        x=[],
        y=[],
        mode="markers",
        marker=dict(
            symbol="x",
            size=16,
            color="#ff3d77",
            line=dict(color="#ffffff", width=1),
        ),
        name="xsec-hover",
        hoverinfo="skip",
        showlegend=False,
    )


def _empty_figure(title: str) -> go.Figure:
    fig = go.Figure()
    fig.update_layout(
        title=title,
        template="plotly_dark",
        margin=dict(l=40, r=20, t=40, b=40),
    )
    return fig


def _empty_topdown_figure(title: str) -> go.Figure:
    """Empty top-down figure that still carries the hover-marker trace.

    Keeps the trace ordering stable so Patch-based updates can address it.
    """
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=[0, 1],
            y=[0, 1],
            mode="markers",
            marker=dict(size=0.0001, color="rgba(0,0,0,0)"),
            hoverinfo="skip",
            showlegend=False,
        )
    )
    fig.add_trace(_hover_marker_trace())
    fig.update_layout(
        title=title,
        template="plotly_dark",
        margin=dict(l=40, r=20, t=40, b=40),
    )
    return fig


def _png_data_uri(img: Image.Image) -> str:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def top_down_figure(
    east: np.ndarray,
    north: np.ndarray,
    depth: np.ndarray,
    keep_mask: np.ndarray,
    heading: Optional[Heading] = None,
    half_width: float = 0.5,
) -> go.Figure:
    """Datashader-backed top-down map with optional heading line + corridor box."""
    if not keep_mask.any():
        return _empty_topdown_figure("Top-down map (no points)")

    df = pd.DataFrame(
        {
            "x": east[keep_mask],
            "y": north[keep_mask],
            "z": depth[keep_mask],
        }
    )

    x_min, x_max = float(df["x"].min()), float(df["x"].max())
    y_min, y_max = float(df["y"].min()), float(df["y"].max())

    # Pad bounds slightly so points on the edge are not clipped to half-pixels.
    x_pad = max((x_max - x_min) * 0.02, 1.0)
    y_pad = max((y_max - y_min) * 0.02, 1.0)
    x_min -= x_pad
    x_max += x_pad
    y_min -= y_pad
    y_max += y_pad

    # Preserve aspect ratio of meters: square pixels are essential since the
    # user will draw a compass-heading line on this raster.
    width_m = x_max - x_min
    height_m = y_max - y_min
    if width_m >= height_m:
        plot_w = MAP_PIXELS
        plot_h = max(1, int(round(MAP_PIXELS * (height_m / width_m))))
    else:
        plot_h = MAP_PIXELS
        plot_w = max(1, int(round(MAP_PIXELS * (width_m / height_m))))

    canvas = ds.Canvas(
        plot_width=plot_w,
        plot_height=plot_h,
        x_range=(x_min, x_max),
        y_range=(y_min, y_max),
    )
    agg = canvas.points(df, "x", "y", ds.mean("z"))
    img = tf.shade(agg, cmap=VIRIDIS_HEX, how="linear")
    img = tf.set_background(img, "black")
    pil = img.to_pil()
    uri = _png_data_uri(pil)

    fig = go.Figure()
    fig.add_layout_image(
        dict(
            source=uri,
            xref="x",
            yref="y",
            x=x_min,
            y=y_max,
            sizex=x_max - x_min,
            sizey=y_max - y_min,
            sizing="stretch",
            opacity=1.0,
            layer="below",
        )
    )
    # Invisible scatter that anchors the axes to data coordinates so drawn
    # shapes are reported in meters. Stays at trace index 0.
    fig.add_trace(
        go.Scatter(
            x=[x_min, x_max],
            y=[y_min, y_max],
            mode="markers",
            marker=dict(size=0.0001, color="rgba(0,0,0,0)"),
            hoverinfo="skip",
            showlegend=False,
        )
    )
    # Hover-marker trace at index XSEC_HOVER_TRACE; populated by a Patch from
    # the cross-section's hoverData callback.
    fig.add_trace(_hover_marker_trace())

    shapes: list[dict] = []
    if heading is not None:
        rad = np.deg2rad(heading.theta_deg)
        # Direction unit vector for compass azimuth (clockwise from north).
        ux = np.sin(rad)
        uy = np.cos(rad)
        # Perpendicular (left-of-heading) unit vector.
        px = -uy
        py = ux
        L = max(heading.length, 1.0)
        line_x0 = heading.cx - L * ux
        line_y0 = heading.cy - L * uy
        line_x1 = heading.cx + L * ux
        line_y1 = heading.cy + L * uy
        shapes.append(
            dict(
                type="line",
                x0=line_x0,
                y0=line_y0,
                x1=line_x1,
                y1=line_y1,
                line=dict(color="cyan", width=2),
                editable=False,
            )
        )
        # Corridor rectangle as a closed polygon path (handles arbitrary rotation).
        corners = [
            (line_x0 + half_width * px, line_y0 + half_width * py),
            (line_x1 + half_width * px, line_y1 + half_width * py),
            (line_x1 - half_width * px, line_y1 - half_width * py),
            (line_x0 - half_width * px, line_y0 - half_width * py),
        ]
        path = "M " + " L ".join(f"{x},{y}" for x, y in corners) + " Z"
        shapes.append(
            dict(
                type="path",
                path=path,
                line=dict(color="cyan", width=1, dash="dot"),
                fillcolor="rgba(0, 255, 255, 0.08)",
                editable=False,
            )
        )

    fig.update_layout(
        template="plotly_dark",
        margin=dict(l=40, r=20, t=30, b=40),
        xaxis=dict(
            range=[x_min, x_max],
            title="Easting (local m)",
            constrain="domain",
        ),
        yaxis=dict(
            range=[y_min, y_max],
            title="Northing (local m)",
            scaleanchor="x",
            scaleratio=1,
        ),
        dragmode="drawline",
        newshape=dict(line=dict(color="yellow", width=2)),
        shapes=shapes,
        title=f"Top-down map ({int(keep_mask.sum()):,} kept points)",
    )
    return fig


def depth_histogram_figure(
    depth: np.ndarray,
    mask: np.ndarray,
    selected_range: Optional[tuple[float, float]] = None,
    title: str = "Depth distribution",
) -> go.Figure:
    if not mask.any():
        return _empty_figure(title + " (no points)")
    vals = depth[mask]
    finite = vals[np.isfinite(vals)]
    if finite.size == 0:
        return _empty_figure(title + " (no finite values)")
    counts, edges = np.histogram(finite, bins=DEPTH_BINS)
    centers = 0.5 * (edges[:-1] + edges[1:])
    fig = go.Figure(
        go.Bar(
            x=centers,
            y=counts,
            width=edges[1] - edges[0],
            marker=dict(color="#4fc3f7"),
            hovertemplate="depth=%{x:.2f} m<br>count=%{y}<extra></extra>",
        )
    )
    fig.update_layout(
        template="plotly_dark",
        margin=dict(l=40, r=20, t=40, b=40),
        title=f"{title}  (n={finite.size:,})",
        xaxis=dict(title="depth (m)"),
        yaxis=dict(title="count"),
        bargap=0.0,
    )
    if selected_range is not None:
        z_lo, z_hi = selected_range
        fig.add_vrect(
            x0=z_lo,
            x1=z_hi,
            fillcolor="rgba(255, 235, 59, 0.15)",
            line_width=0,
        )
    return fig


def power_histogram_figure(
    power: np.ndarray,
    mask: np.ndarray,
    selected_range: Optional[tuple[float, float]] = None,
) -> go.Figure:
    if not mask.any():
        return _empty_figure("Power distribution (no points)")
    vals = power[mask]
    finite = vals[np.isfinite(vals)]
    if finite.size == 0:
        return _empty_figure("Power distribution (no finite values)")
    counts, edges = np.histogram(finite, bins=POWER_BINS)
    centers = 0.5 * (edges[:-1] + edges[1:])
    fig = go.Figure(
        go.Bar(
            x=centers,
            y=counts,
            width=edges[1] - edges[0],
            marker=dict(color="#ffb74d"),
            hovertemplate="power=%{x:.1f} dB<br>count=%{y}<extra></extra>",
        )
    )
    fig.update_layout(
        template="plotly_dark",
        margin=dict(l=40, r=20, t=40, b=40),
        title=f"Power distribution  (n={finite.size:,})",
        xaxis=dict(title="power (dB)"),
        yaxis=dict(title="count"),
        bargap=0.0,
    )
    if selected_range is not None:
        p_lo, p_hi = selected_range
        fig.add_vrect(
            x0=p_lo,
            x1=p_hi,
            fillcolor="rgba(255, 235, 59, 0.15)",
            line_width=0,
        )
    return fig


def cross_section_figure(
    corridor_idx: np.ndarray,
    along: np.ndarray,
    across: np.ndarray,
    depth: np.ndarray,
    east: np.ndarray,
    north: np.ndarray,
    heading: Heading,
    half_width: float,
    selected_depth_range: Optional[tuple[float, float]] = None,
    rng: Optional[np.random.Generator] = None,
) -> tuple[go.Figure, np.ndarray]:
    """Cross-section plot of depth vs along-track for the current corridor.

    Returns the figure plus the corridor-local indices of the plotted points
    (`sample_local`), so the caller can cache it and translate a lasso
    selection's `pointIndex` back to global row indices.

    `customdata` is (N, 3) per plotted point: ``[local_idx, east, north]``.
    The east/north entries let the top-down hover-marker callback place an
    "X" at the original geographic location without any rotation math.
    """
    n = corridor_idx.size
    if n == 0:
        return _empty_figure("Cross-section (empty corridor)"), np.empty(0, dtype=np.int64)

    z = depth[corridor_idx]
    e_full = east[corridor_idx]
    n_full = north[corridor_idx]

    if n > CROSS_SECTION_PLOT_CAP:
        rng = rng or np.random.default_rng(0)
        sample_local = rng.choice(n, size=CROSS_SECTION_PLOT_CAP, replace=False)
        sample_local.sort()
    else:
        sample_local = np.arange(n)
    sample_local = sample_local.astype(np.int64, copy=False)

    plot_along = along[sample_local]
    plot_across = across[sample_local]
    plot_z = z[sample_local]
    plot_e = e_full[sample_local]
    plot_n = n_full[sample_local]

    # (N, 3) customdata so each point exposes [local_idx, east, north].
    custom = np.column_stack(
        [
            sample_local.astype(np.float64),
            plot_e.astype(np.float64),
            plot_n.astype(np.float64),
        ]
    )

    fig = go.Figure(
        go.Scattergl(
            x=plot_along,
            y=plot_z,
            mode="markers",
            marker=dict(
                size=3,
                color=plot_across,
                colorscale="RdBu",
                cmin=-half_width,
                cmax=half_width,
                showscale=True,
                colorbar=dict(title="across (m)"),
            ),
            customdata=custom,
            hovertemplate=(
                "along=%{x:.2f} m"
                "<br>depth=%{y:.3f} m"
                "<br>across=%{marker.color:.2f} m"
                "<br>E=%{customdata[1]:.2f}  N=%{customdata[2]:.2f}"
                "<extra></extra>"
            ),
        )
    )

    title = (
        f"Cross-section  heading={heading.theta_deg:.1f}\u00b0  "
        f"half-width={half_width:.2f} m  "
        f"({n:,} corridor pts, plotting {sample_local.size:,})"
    )
    fig.update_layout(
        template="plotly_dark",
        margin=dict(l=50, r=20, t=40, b=40),
        title=title,
        xaxis=dict(title="along-track (m)"),
        yaxis=dict(title="depth (m)"),
        dragmode="select",
        hovermode="closest",
        hoverdistance=20,
    )
    if selected_depth_range is not None:
        z_lo, z_hi = selected_depth_range
        fig.add_hrect(
            y0=z_lo,
            y1=z_hi,
            fillcolor="rgba(255, 235, 59, 0.12)",
            line_width=0,
        )
    return fig, sample_local


def transect_3d_figure(
    corridor_idx: np.ndarray,
    along: np.ndarray,
    across: np.ndarray,
    depth: np.ndarray,
    sample_local: np.ndarray,
    half_width: float,
    selected_depth_range: Optional[tuple[float, float]] = None,
) -> go.Figure:
    """Rotatable 3D scatter of the corridor: along / across / depth.

    Uses ``aspectmode='data'`` so all three axes are scaled by their real
    data extents -- a long, thin, shallow transect looks long, thin, and
    shallow. The Plotly modebar lets the user orbit/pan/zoom the view.
    """
    if corridor_idx.size == 0 or sample_local.size == 0:
        fig = _empty_figure("Transect 3D (empty corridor)")
        fig.update_layout(scene=dict(bgcolor="#111"))
        return fig

    plot_along = along[sample_local]
    plot_across = across[sample_local]
    plot_z = depth[corridor_idx][sample_local]

    if selected_depth_range is not None:
        cmin, cmax = float(selected_depth_range[0]), float(selected_depth_range[1])
    else:
        finite_z = plot_z[np.isfinite(plot_z)]
        if finite_z.size:
            cmin = float(finite_z.min())
            cmax = float(finite_z.max())
        else:
            cmin, cmax = -1.0, 0.0

    fig = go.Figure(
        go.Scatter3d(
            x=plot_along,
            y=plot_across,
            z=plot_z,
            mode="markers",
            marker=dict(
                size=2,
                color=plot_z,
                colorscale="Viridis",
                cmin=cmin,
                cmax=cmax,
                showscale=True,
                colorbar=dict(title="depth (m)", thickness=12),
            ),
            hovertemplate=(
                "along=%{x:.2f} m"
                "<br>across=%{y:.2f} m"
                "<br>depth=%{z:.3f} m"
                "<extra></extra>"
            ),
        )
    )
    fig.update_layout(
        template="plotly_dark",
        margin=dict(l=0, r=0, t=10, b=0),
        showlegend=False,
        scene=dict(
            xaxis=dict(title="along (m)"),
            yaxis=dict(
                title="across (m)",
                range=[-half_width, half_width],
            ),
            zaxis=dict(title="depth (m)"),
            aspectmode="data",
            bgcolor="#111",
            camera=dict(eye=dict(x=1.4, y=-1.4, z=0.9)),
        ),
    )
    return fig


# --- Contour preview ------------------------------------------------------


def contour_preview_figure(result) -> go.Figure:
    """Preview of a ContourResult in the UI.

    Renders the smoothed DEM as a downsampled heatmap, the auto-detected
    survey boundary as a bright outline, all minor contours as thin lines,
    all majors as thicker bright lines, and a bounded number of major
    labels. Vertices are capped so the browser stays responsive on dense
    contour sets.
    """
    if result is None:
        return _empty_figure("Contour preview (build contours to see them here)")

    dem = result.dem
    z = result.z_smooth

    # Downsample the DEM to at most CONTOUR_PREVIEW_HEATMAP_MAX on the long axis.
    step_y = max(1, int(np.ceil(dem.ny / CONTOUR_PREVIEW_HEATMAP_MAX)))
    step_x = max(1, int(np.ceil(dem.nx / CONTOUR_PREVIEW_HEATMAP_MAX)))
    z_ds = z[::step_y, ::step_x]
    xs = dem.utm_x_centers()[::step_x]
    ys = dem.utm_y_centers()[::step_y]

    fig = go.Figure()
    fig.add_trace(
        go.Heatmap(
            x=xs,
            y=ys,
            z=z_ds,
            colorscale="Viridis",
            colorbar=dict(title="alt (m)", thickness=12),
            zauto=True,
            hovertemplate=(
                "E=%{x:.1f} m<br>N=%{y:.1f} m<br>alt=%{z:.2f} m<extra></extra>"
            ),
            showscale=True,
            zsmooth="best",
        )
    )

    # Minor lines: pooled into a single scattergl trace to keep the callback fast.
    minor_x: list[float] = []
    minor_y: list[float] = []
    minor_verts = 0
    for L in result.lines:
        if L.is_major:
            continue
        if minor_verts + L.xy.shape[0] + 1 > CONTOUR_PREVIEW_VERTEX_CAP // 2:
            break
        minor_x.extend(L.xy[:, 0].tolist())
        minor_y.extend(L.xy[:, 1].tolist())
        minor_x.append(None)
        minor_y.append(None)
        minor_verts += L.xy.shape[0] + 1
    if minor_x:
        fig.add_trace(
            go.Scattergl(
                x=minor_x,
                y=minor_y,
                mode="lines",
                line=dict(color="rgba(255, 220, 150, 0.55)", width=0.8),
                hoverinfo="skip",
                showlegend=False,
                name="minor",
            )
        )

    # Major lines and labels.
    major_x: list[float] = []
    major_y: list[float] = []
    label_xs: list[float] = []
    label_ys: list[float] = []
    label_texts: list[str] = []
    major_verts = 0
    majors = [L for L in result.lines if L.is_major]
    # Sort majors by length descending so the longest lines get labels first.
    majors_sorted = sorted(majors, key=lambda L: -L.xy.shape[0])
    labels_placed = 0
    for L in majors_sorted:
        if major_verts + L.xy.shape[0] + 1 > CONTOUR_PREVIEW_VERTEX_CAP:
            break
        major_x.extend(L.xy[:, 0].tolist())
        major_y.extend(L.xy[:, 1].tolist())
        major_x.append(None)
        major_y.append(None)
        major_verts += L.xy.shape[0] + 1
        if labels_placed < CONTOUR_PREVIEW_LABEL_CAP and L.xy.shape[0] >= 4:
            mid = L.xy.shape[0] // 2
            label_xs.append(float(L.xy[mid, 0]))
            label_ys.append(float(L.xy[mid, 1]))
            depth_val = -L.level
            label_texts.append(f"{depth_val:.1f}")
            labels_placed += 1

    if major_x:
        fig.add_trace(
            go.Scattergl(
                x=major_x,
                y=major_y,
                mode="lines",
                line=dict(color="rgba(255, 255, 255, 0.95)", width=1.8),
                hoverinfo="skip",
                showlegend=False,
                name="major",
            )
        )
    if label_xs:
        fig.add_trace(
            go.Scattergl(
                x=label_xs,
                y=label_ys,
                mode="text",
                text=label_texts,
                textfont=dict(color="#ffffff", size=11),
                hoverinfo="skip",
                showlegend=False,
                name="labels",
            )
        )

    # Boundary outline on top of the heatmap.
    for r in result.boundary:
        fig.add_trace(
            go.Scattergl(
                x=r[:, 0],
                y=r[:, 1],
                mode="lines",
                line=dict(color="#4fc3f7", width=1.5, dash="dot"),
                hoverinfo="skip",
                showlegend=False,
                name="boundary",
            )
        )

    ux_min, uy_min, ux_max, uy_max = result.utm_bounds()
    n_major = sum(1 for L in result.lines if L.is_major)
    n_minor = sum(1 for L in result.lines if not L.is_major)
    title = (
        f"Contour preview  minor={result.minor_interval:g} m  "
        f"major={result.major_interval:g} m  ({n_major} major / {n_minor} minor)"
    )
    fig.update_layout(
        template="plotly_dark",
        margin=dict(l=50, r=20, t=40, b=40),
        title=title,
        xaxis=dict(title="easting (UTM m)", range=[ux_min, ux_max], constrain="domain"),
        yaxis=dict(
            title="northing (UTM m)",
            range=[uy_min, uy_max],
            scaleanchor="x",
            scaleratio=1,
        ),
        dragmode="pan",
    )
    return fig


# --- Corrections tab --------------------------------------------------------

def _nan_join(parts: list[np.ndarray]) -> np.ndarray:
    """Concatenate pieces with a NaN between them so Plotly breaks the line."""
    out: list[np.ndarray] = []
    for p in parts:
        if out:
            out.append(np.array([np.nan]))
        out.append(np.asarray(p, dtype=float))
    return np.concatenate(out) if out else np.array([])


def _utc(t: np.ndarray) -> pd.DatetimeIndex:
    return pd.to_datetime(t, unit="s", utc=True)


def corrections_figure(groups, east: np.ndarray, north: np.ndarray, result: dict) -> go.Figure:
    """Tide curve and heave traces against UTC time.

    `result` is what `Dataset.apply_corrections` returns. Hovering a heave
    trace carries `[t, east, north]` as customdata so the top-down map can
    mark where the boat was.
    """
    fig = go.Figure()
    fig.update_layout(
        template="plotly_dark",
        margin=dict(l=50, r=50, t=30, b=40),
        legend=dict(orientation="h", y=1.08, x=0),
        hovermode="x unified",
        xaxis=dict(title="UTC"),
        yaxis=dict(title="heave (m, + down)", zeroline=True, zerolinecolor="#444"),
        yaxis2=dict(title="tide (m)", overlaying="y", side="right", showgrid=False),
    )
    if groups is None:
        fig.update_layout(title="Loading ping times...")
        return fig

    tide = result.get("tide") or {}
    if tide.get("curve_t") is not None:
        ct = np.asarray(tide["curve_t"], dtype=float)
        ch = np.asarray(tide["curve_h"], dtype=float)
        lo, hi = groups.t_start - 1800, groups.t_end + 1800
        sel = (ct >= lo) & (ct <= hi)
        if sel.sum() >= 2:
            ct, ch = ct[sel], ch[sel]
        fig.add_trace(go.Scatter(
            x=_utc(ct), y=ch, yaxis="y2", mode="lines", name=f"tide above {tide.get('datum', 'datum')}",
            line=dict(color="#4fc3f7", width=2),
        ))
        fig.add_vrect(
            x0=_utc(np.array([groups.t_start]))[0], x1=_utc(np.array([groups.t_end]))[0],
            fillcolor="#4fc3f7", opacity=0.06, line_width=0,
        )

    series = result.get("series") or []
    if series:
        # Boat position through each recording, for the map hover marker.
        mid = groups.start + groups.length // 2
        gx, gy = east[mid], north[mid]
        cds = []
        for s in series:
            gi = np.flatnonzero(groups.recording == s.recording)
            gi = gi[np.argsort(groups.t[gi], kind="stable")]
            cds.append(np.stack(
                [s.t, np.interp(s.t, groups.t[gi], gx[gi]), np.interp(s.t, groups.t[gi], gy[gi])], 1
            ))
        cd = np.concatenate([np.vstack([c, np.full((1, 3), np.nan)]) for c in cds])[:-1]
        x = _utc(_nan_join([s.t for s in series]))
        fig.add_trace(go.Scattergl(
            x=x, y=_nan_join([s.raw for s in series]), mode="lines", name="sonar offset (raw)",
            line=dict(color="#777", width=1), visible="legendonly",
        ))
        fig.add_trace(go.Scattergl(
            x=x, y=_nan_join([s.sonar for s in series]), mode="lines", name="sonar heave",
            line=dict(color="#ffb74d", width=1),
        ))
        if any(s.bin is not None for s in series):
            fig.add_trace(go.Scattergl(
                x=x, y=_nan_join([s.bin if s.bin is not None else np.full(s.t.size, np.nan) for s in series]),
                mode="lines", name=".BIN heave", line=dict(color="#81c784", width=1),
            ))
        fig.add_trace(go.Scattergl(
            x=x, y=_nan_join([s.applied for s in series]), mode="lines", name="applied",
            line=dict(color="#ff3d77", width=1.5), customdata=cd,
        ))
    if not fig.data:
        fig.update_layout(title="Turn on Tide or Swell to see the corrections")
    return fig
