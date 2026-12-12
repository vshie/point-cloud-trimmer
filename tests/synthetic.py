"""Synthetic SonarView-1.15-style CSVs with known tide and heave."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

T0 = 1_797_033_600.0  # 2026-12-12T00:00:00Z


def heave_up(t: np.ndarray) -> np.ndarray:
    """Known boat heave, positive up (m)."""
    return 0.15 * np.sin(2 * np.pi * t / 5.0) + 0.06 * np.sin(2 * np.pi * t / 13.0 + 1.0)


def seabed(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Seabed altitude (negative, m) with slopes and a few-metre bumps."""
    return -8.0 - 0.02 * x + 0.3 * np.sin(x / 7.0) * np.cos(y / 9.0)


def write_csv(
    path: Path,
    recordings: int = 2,
    seconds: float = 180.0,
    gap: float = 600.0,
    pts: int = 80,
    with_heave: bool = True,
    seed: int = 0,
) -> dict:
    rng = np.random.default_rng(seed)
    frames = []
    for r in range(recordings):
        t_rec = T0 + r * (seconds + gap)
        n_ping = int(seconds * 10)
        ping_t = t_rec + np.arange(n_ping) / 10.0
        # Lawnmower: 1 m/s along x, lines 4 m apart, alternate direction every 40 s.
        el = ping_t - T0
        leg = np.floor(el / 40.0)
        frac = (el % 40.0)
        x = np.where(leg % 2 == 0, frac, 40.0 - frac)
        y = leg * 4.0 % 40.0
        rows = []
        for ch, toff in ((0, 0.0), (1, -0.925)):
            tt = ping_t + toff
            across = np.linspace(-5, 5, pts)
            px = np.repeat(x, pts)
            py = np.repeat(y, pts) + np.tile(across, n_ping)
            pt = np.repeat(tt, pts)
            # Each channel's timestamp is when its ping saw the heave (the real
            # files line up by time, not by ping number).
            h = np.repeat(heave_up(tt - T0), pts) if with_heave else 0.0
            alt = seabed(px, py) - h + rng.normal(0, 0.03, px.size)
            rows.append(pd.DataFrame({
                "latitude": 19.7222 + py * 9e-6,
                "longitude": -156.0577 + px * 9.5e-6,
                "altitude (m above surface)": np.round(alt, 3),
                "northing (local m)": np.round(py, 3),
                "easting (local m)": np.round(px, 3),
                "ping number": np.repeat(np.arange(224, 224 + n_ping), pts),
                "elapsed (s)": np.repeat(np.arange(n_ping) / 10.0, pts),
                "datetime": pd.to_datetime(pt, unit="s", utc=True).strftime("%Y-%m-%dT%H:%M:%S.%f").str[:-3] + "Z",
                "altitude (m above MSL)": "",
                "northing (UTM m)": np.round(2183000 + py, 3),
                "easting (UTM m)": np.round(808000 + px, 3),
                "coordinate projection": "UTM zone 4N",
                "classification": 2,
                "channel": ch,
                "power (dB)": 80.0,
                "GNSS fix type": "",
                "_order": np.repeat(np.arange(n_ping) * 2 + ch, pts),
            }))
        frames.append(pd.concat(rows).sort_values("_order", kind="stable").drop(columns="_order"))
    df = pd.concat(frames, ignore_index=True)
    df.to_csv(path, index=False)
    return {"rows": len(df), "t0": T0}
