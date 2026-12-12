"""Per-ping time table for the vertical corrections.

SonarView writes one row per sounding, grouped: all soundings of one ping on
one channel are contiguous rows sharing a `ping number`, `channel` and
`datetime`. Tide and heave are functions of time only, so they are worked out
once per group (tens of thousands) and expanded to points with `np.repeat`.

`ping number` and `elapsed (s)` restart with each recording in a combined
file, so time comes from `datetime` (UTC).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
from pyarrow import csv as pacsv

TIME_COL = "datetime"
CHANNEL_COL = "channel"
LAT_COL = "latitude"
LON_COL = "longitude"

# A gap in ping times longer than this starts a new recording.
RECORDING_GAP_S = 2.0
# Every Nth row is sampled for the survey's median position.
POSITION_SAMPLE_STEP = 97

ProgressFn = Callable[[str, float], None]


class TimingError(Exception):
    """The CSV can't be timed (no `datetime` column, unparseable times...)."""


@dataclass
class PingGroups:
    """One entry per (ping, channel) run of rows, in file order."""

    start: np.ndarray      # int64 first row of each group
    length: np.ndarray     # int64 rows in each group
    t: np.ndarray          # float64 UTC seconds
    channel: np.ndarray    # int16
    recording: np.ndarray  # int32 recording number, by time across channels
    lat: Optional[float]   # median survey position (None if not in the CSV)
    lon: Optional[float]

    @property
    def n(self) -> int:
        return int(self.start.size)

    @property
    def t_start(self) -> float:
        return float(np.nanmin(self.t))

    @property
    def t_end(self) -> float:
        return float(np.nanmax(self.t))

    def group_of_rows(self, rows: np.ndarray) -> np.ndarray:
        """Group index for each row index."""
        return np.searchsorted(self.start, rows, side="right") - 1

    def expand(self, per_group: np.ndarray, lo: int = 0, hi: Optional[int] = None) -> np.ndarray:
        """Per-group values expanded to rows [lo, hi) as float32."""
        total = int(self.start[-1] + self.length[-1]) if self.n else 0
        hi = total if hi is None else hi
        if lo == 0 and hi == total:
            return np.repeat(per_group.astype(np.float32, copy=False), self.length)
        return per_group.astype(np.float32, copy=False)[self.group_of_rows(np.arange(lo, hi))]


def load_ping_groups(
    csv_path: Path,
    header: list[str],
    ping: np.ndarray,
    progress: Optional[ProgressFn] = None,
) -> PingGroups:
    """Stream time/channel/position and reduce them to per-group arrays.

    `ping` is the already-loaded `ping number` column (one entry per row).
    """
    if TIME_COL not in header:
        raise TimingError(
            "This CSV has no `datetime` column, so tide and swell corrections "
            "can't be timed. Export it again from SonarView 1.15 or newer."
        )
    has_channel = CHANNEL_COL in header
    has_pos = LAT_COL in header and LON_COL in header
    include = [TIME_COL] + ([CHANNEL_COL] if has_channel else []) + (
        [LAT_COL, LON_COL] if has_pos else []
    )
    types = {CHANNEL_COL: pa.int16(), LAT_COL: pa.float64(), LON_COL: pa.float64()}
    reader = pacsv.open_csv(
        str(csv_path),
        # Small blocks read one at a time: this runs while the app already
        # holds the point arrays, and Arrow's read-ahead would otherwise
        # buffer gigabytes of text.
        read_options=pacsv.ReadOptions(block_size=16 * 1024 * 1024, use_threads=False),
        convert_options=pacsv.ConvertOptions(
            include_columns=include,
            column_types={k: v for k, v in types.items() if k in include},
        ),
    )

    n_rows = int(ping.size)
    starts: list[np.ndarray] = []
    times: list[np.ndarray] = []
    chans: list[np.ndarray] = []
    lat_s: list[np.ndarray] = []
    lon_s: list[np.ndarray] = []
    prev = None  # (ping, channel, time) of the previous batch's last row
    cursor = 0
    if progress:
        progress("reading ping times", 0.0)
    for batch in reader:
        b = batch.num_rows
        if cursor + b > n_rows:
            raise TimingError("The CSV has more rows than were loaded; reopen it.")
        t = _utc_seconds(batch.column(TIME_COL))
        ch = (
            batch.column(CHANNEL_COL).to_numpy(zero_copy_only=False).astype(np.int16)
            if has_channel
            else np.zeros(b, dtype=np.int16)
        )
        pg = ping[cursor : cursor + b]
        new = np.empty(b, dtype=bool)
        new[1:] = (pg[1:] != pg[:-1]) | (ch[1:] != ch[:-1]) | (t[1:] != t[:-1])
        if prev is None:
            new[0] = True
        else:
            new[0] = (pg[0] != prev[0]) or (ch[0] != prev[1]) or (t[0] != prev[2])
        idx = np.flatnonzero(new)
        starts.append(idx + cursor)
        times.append(t[idx])
        chans.append(ch[idx])
        if has_pos:
            lat_s.append(batch.column(LAT_COL).to_numpy(zero_copy_only=False)[::POSITION_SAMPLE_STEP])
            lon_s.append(batch.column(LON_COL).to_numpy(zero_copy_only=False)[::POSITION_SAMPLE_STEP])
        prev = (pg[-1], ch[-1], t[-1])
        cursor += b
        if progress and n_rows:
            progress("reading ping times", cursor / n_rows)
    if cursor != n_rows:
        raise TimingError(
            f"Read {cursor:,} rows for timing but {n_rows:,} were loaded; reopen the CSV."
        )
    if not starts:
        raise TimingError("The CSV has no rows.")

    start = np.concatenate(starts).astype(np.int64)
    t = np.concatenate(times)
    channel = np.concatenate(chans)
    length = np.diff(np.r_[start, n_rows]).astype(np.int64)
    if not np.isfinite(t).any():
        raise TimingError("No readable times in the `datetime` column.")

    recording = _recordings(t, channel)

    lat = lon = None
    if has_pos:
        la = np.concatenate(lat_s)
        lo = np.concatenate(lon_s)
        ok = np.isfinite(la) & np.isfinite(lo) & ((la != 0) | (lo != 0))
        if ok.any():
            lat, lon = float(np.median(la[ok])), float(np.median(lo[ok]))
    return PingGroups(start, length, t, channel, recording, lat, lon)


def _utc_seconds(col: pa.ChunkedArray) -> np.ndarray:
    """UTC seconds (float64, NaN for blanks) from a parsed or string datetime column."""
    if pa.types.is_timestamp(col.type):
        ns = pc.cast(pc.cast(col, pa.timestamp("ns", tz="UTC")), pa.int64())
        out = ns.to_numpy(zero_copy_only=False).astype(np.float64) / 1e9
        out[pc.is_null(ns).to_numpy(zero_copy_only=False)] = np.nan
        return out
    import pandas as pd

    parsed = pd.to_datetime(
        pd.Series(pc.cast(col, pa.string()).to_pylist()), utc=True, errors="coerce"
    )
    out = parsed.astype("int64").to_numpy().astype(np.float64) / 1e9
    out[parsed.isna().to_numpy()] = np.nan
    return out


def _recordings(t: np.ndarray, channel: np.ndarray) -> np.ndarray:
    """Recording number per group, from gaps in time across all channels.

    Groups closer than RECORDING_GAP_S to the next ping (on any channel)
    belong to the same recording, so both channels of one recording share
    its number. A channel that pauses inside a recording is split again
    when its heave is filtered.
    """
    del channel  # numbering is shared by all channels
    rec = np.zeros(t.size, dtype=np.int32)
    ok = np.isfinite(t)
    order = np.flatnonzero(ok)[np.argsort(t[ok], kind="stable")]
    if order.size:
        rec[order] = np.r_[0, np.cumsum(np.diff(t[order]) > RECORDING_GAP_S)]
    return rec
