"""Boat heave (swell) estimated from the sonar, optionally augmented by an ArduPilot log.

Sonar estimate
--------------
Heave lifts or drops a whole ping's swath together, while the seabed stays
put. So:

1. Grid the kept soundings in UTM (default 1 m). Each cell's median is the
   reference seabed; with overlapping lines the swell averages out of it.
2. For each (ping, channel) group, the median of `altitude - cell median`
   over its kept soundings is that ping's vertical offset, `s(t)`.
3. Average the channels at their own timestamps (heave belongs to the boat),
   then band-pass `s(t)` to wave periods (default 2-12 s) per recording. Slow
   differences (seabed mismatch, tide) and ping-to-ping noise are left out.
   What remains is the heave that gets removed. A recording whose "heave"
   comes out at metres is flagged unreliable and left alone: that's position
   or data error, not swell.

Steps 1-2 run twice. The second grid is built from soundings that already
had the first estimate removed, so it is sharper.

Sign: everything here is "positive down", like the seabed appearing deeper.
A boat lifted by h shows the seabed h deeper, so `s = +h_down` and the
correction is `altitude - heave`.

ArduPilot augmentation
----------------------
A .BIN adds two independent heave measurements, time-synced through GPS time:

- IMU: attitude-rotated vertical acceleration, double-integrated. This is the
  method from vshie/Odometer `app/sea_state.py`.
- GPS altitude: noisy at short periods but free of integration drift.

These are blended with GPS below 0.15 Hz and IMU above it. The blend is then
**combined with** the sonar estimate rather than replacing it. Per recording:

1. The lag is found by cross-correlation.
2. Each source's noise is estimated with a three-cornered hat over
   (sonar, IMU, GPS).
3. The result is the inverse-variance weighted mean.

When the .BIN and the sonar disagree (correlation < 0.3), that recording
keeps the sonar estimate and is flagged.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Optional

import numpy as np
import pandas as pd
from scipy import signal

from .timing import RECORDING_GAP_S, PingGroups

ProgressFn = Callable[[str, float], None]

FS = 10.0                       # Hz: the grid each recording's heave is filtered on
DEFAULT_BAND_S = (2.0, 12.0)    # wave periods kept (s); longer swell is better left to a .BIN
MIN_RECORDING_S = 60.0          # shorter recordings are left uncorrected
MIN_POINTS_PER_PING = 50
MIN_POINTS_PER_CELL = 3
OUTLIER_K = 3.0                 # soundings beyond k*MAD of their cell are left out of the estimate
OUTLIER_FLOOR_M = 0.15
BUTTER_ORDER = 2
MAX_PLAUSIBLE_STD_M = 0.5       # Hs above 2 m: not swell a survey boat works in; data errors
SESSION_OUTLIER_RATIO = 1.6     # a recording above 1.6x the session's median Hs is held back
MIN_BIN_COVERAGE = 0.8          # fraction of a recording the .BIN must cover
MIN_BIN_CORR = 0.3
BIN_VALIDATED_MIN = 2           # recordings where .BIN and sonar agree before the .BIN is trusted alone
BIN_VALIDATED_CORR = 0.5
MAX_LAG_S = 2.0
TCH_BAND_S = (2.0, 10.0)        # three-cornered-hat band, where sonar, IMU and GPS are all valid
BLEND_CROSSOVER_HZ = 0.15

G = 9.80665
GPS_EPOCH_UNIX = 315964800
GPS_LEAP_SECONDS = 18
IMU_BAND_HZ = (0.08, 2.0)       # below 0.08 Hz IMU double integration drifts (Odometer)
MAX_IMU_GAP_S = 2.0


# --- sonar estimate ---------------------------------------------------------

def ping_offsets(
    groups: PingGroups,
    depth: np.ndarray,
    keep: np.ndarray,
    utm_east: np.ndarray,
    utm_north: np.ndarray,
    cell: float = 1.0,
    progress: Optional[ProgressFn] = None,
) -> np.ndarray:
    """Raw per-group offset `s` from the gridded seabed (NaN where too few soundings)."""
    cell = float(cell) if cell and cell > 0 else 1.0
    rows = np.flatnonzero(keep & np.isfinite(depth) & np.isfinite(utm_east) & np.isfinite(utm_north))
    if rows.size == 0:
        return np.full(groups.n, np.nan)
    # float32 / int32 throughout: millimetre precision is plenty, and this
    # keeps the temporary arrays near 4 bytes per sounding.
    z = depth[rows].astype(np.float32)
    ex = utm_east[rows]
    ny = utm_north[rows]
    ix = np.floor((ex - ex.min()) / cell).astype(np.int64)
    iy = np.floor((ny - ny.min()) / cell).astype(np.int64)
    codes, _ = pd.factorize(iy * (int(ix.max()) + 1) + ix)
    codes = codes.astype(np.int32)
    del ex, ny, ix, iy
    g = groups.group_of_rows(rows).astype(np.int32)
    del rows

    def one_pass(z_ref: np.ndarray) -> np.ndarray:
        cells = pd.Series(z_ref).groupby(codes)
        med = np.array(cells.median().to_numpy(), dtype=np.float32)  # writable (pandas CoW)
        cnt = cells.size().to_numpy()
        med[cnt < MIN_POINTS_PER_CELL] = np.nan
        # Robust spread per cell, so water-column noise and multipath don't
        # drag a ping's median: soundings far from their cell's seabed are
        # ignored here (the keep mask is untouched).
        dev = np.abs(z_ref - med[codes])
        mad = np.array(pd.Series(dev).groupby(codes).median().to_numpy(), dtype=np.float32)
        limit = np.maximum(OUTLIER_K * 1.4826 * mad, OUTLIER_FLOOR_M).astype(np.float32)
        r = z - med[codes]   # raw altitude against the (possibly corrected) seabed
        ok = np.isfinite(r) & (dev <= limit[codes])
        per = pd.Series(r[ok]).groupby(g[ok]).agg(["median", "size"])
        out = np.full(groups.n, np.nan)
        good = per["size"].to_numpy() >= MIN_POINTS_PER_PING
        out[per.index.to_numpy()[good]] = per["median"].to_numpy()[good]
        return out

    if progress:
        progress("gridding seabed (pass 1 of 2)", 0.2)
    s1 = one_pass(z)
    h1, _, _ = filter_recordings(groups, s1, DEFAULT_BAND_S)
    if progress:
        progress("gridding seabed (pass 2 of 2)", 0.6)
    # Rebuild the reference from soundings with the first heave estimate
    # removed; compare the *raw* altitudes against it.
    return one_pass(z - h1[g].astype(np.float32))


# --- filtering --------------------------------------------------------------

@dataclass
class RecordingSeries:
    """One continuous piece of a recording on a uniform grid, for plotting and fusion."""

    recording: int
    t: np.ndarray
    raw: np.ndarray
    sonar: np.ndarray
    applied: np.ndarray
    bin: Optional[np.ndarray] = None


@dataclass
class RecordingStats:
    recording: int
    t_start: float
    t_end: float
    status: str                 # ok | short | sparse | unreliable | suspect
    channels: int = 0
    channel_corr: float = float("nan")   # agreement between the two channels' heave
    std: float = 0.0
    hs: float = 0.0
    tp: float = 0.0
    bin_status: str = ""        # "" | used | bin_only | no_coverage | low_corr
    bin_corr: float = float("nan")
    bin_lag: float = float("nan")
    sonar_weight: float = 1.0
    notes: list[str] = field(default_factory=list)
    series: Optional[RecordingSeries] = field(default=None, repr=False)


def _sos(band_s: tuple[float, float], fs: float = FS):
    lo_s, hi_s = sorted(float(x) for x in band_s)
    f_hi = 1.0 / max(lo_s, 2.5 / fs)   # keep the top edge under Nyquist
    f_lo = 1.0 / hi_s
    return signal.butter(BUTTER_ORDER, [f_lo, f_hi], btype="bandpass", fs=fs, output="sos")


def bandpass(y: np.ndarray, band_s: tuple[float, float], fs: float = FS) -> np.ndarray:
    """Zero-phase Butterworth band-pass with mirrored padding about one long period."""
    if y.size < 8:
        return np.zeros_like(y)
    pad = int(min(y.size - 1, fs * max(band_s)))
    return signal.sosfiltfilt(_sos(band_s, fs), y - np.mean(y), padtype="even", padlen=pad)


def _peak_period(y: np.ndarray, band_s: tuple[float, float], fs: float = FS) -> float:
    nper = int(min(y.size, 64 * fs))
    if nper < 32:
        return 0.0
    f, p = signal.welch(y, fs=fs, nperseg=nper)
    lo_s, hi_s = sorted(band_s)
    sel = (f >= 1 / hi_s) & (f <= 1 / lo_s)
    if not sel.any() or p[sel].max() <= 0:
        return 0.0
    return float(1 / f[sel][np.argmax(p[sel])])


def filter_recordings(
    groups: PingGroups,
    s: np.ndarray,
    band_s: tuple[float, float] = DEFAULT_BAND_S,
    bin_heave: Optional["BinHeave"] = None,
    strength: float = 1.0,
) -> tuple[np.ndarray, list[RecordingStats], list[RecordingSeries]]:
    """Heave per group (positive down, NaN-free) plus per-recording stats and plot series.

    Heave belongs to the boat, not to a channel, so each recording gets one
    estimate: the channels' offsets are averaged at their own timestamps,
    which halves the noise when there are two.
    """
    heave = np.zeros(groups.n)
    stats: list[RecordingStats] = []
    series: list[RecordingSeries] = []
    pieces: list[np.ndarray] = []
    finite_t = np.isfinite(groups.t)
    for r in np.unique(groups.recording[finite_t]):
        rec_idx = np.flatnonzero((groups.recording == r) & finite_t)
        rec_idx = rec_idx[np.argsort(groups.t[rec_idx], kind="stable")]
        cuts = np.flatnonzero(np.diff(groups.t[rec_idx]) > RECORDING_GAP_S) + 1
        for idx in np.split(rec_idx, cuts):
            _filter_piece(groups, s, idx, int(r), band_s, bin_heave, strength, heave, stats, series)
            pieces.append(idx)
    if bin_heave is not None:
        _bin_where_sonar_fails(groups, stats, pieces, heave, strength, bin_heave, band_s)
    _hold_back_outliers(stats, pieces, heave, series)
    return heave, stats, series


def _bin_where_sonar_fails(groups, stats, pieces, heave, strength, bin_heave, band_s) -> None:
    """Use the .BIN alone for a recording whose sonar estimate is broken.

    Only when the .BIN has proven itself against the sonar on other
    recordings of the session (BIN_VALIDATED_MIN recordings, median
    correlation >= BIN_VALIDATED_CORR); the sonar stays in the mix
    everywhere it is usable.
    """
    used = [st for st in stats if st.bin_status == "used"]
    if len(used) < BIN_VALIDATED_MIN or np.median([st.bin_corr for st in used]) < BIN_VALIDATED_CORR:
        return
    # A bad recording's own best lag is meaningless; use the session's.
    lag = float(np.median([st.bin_lag for st in used]))
    for st, idx in zip(stats, pieces):
        ser = st.series
        if ser is None or ser.bin is None:
            continue
        if st.bin_status != "low_corr" and st.status != "unreliable":
            continue
        b = bin_heave.sample("blend", ser.t + lag)
        ok = np.isfinite(b)
        if ok.mean() < MIN_BIN_COVERAGE:
            continue
        b = bandpass(np.interp(ser.t, ser.t[ok], b[ok]), band_s)
        ser.bin = b
        st.bin_lag = lag
        applied = b * float(strength)
        st.status = "ok"
        st.bin_status = "bin_only"
        st.sonar_weight = 0.0
        st.notes.append("sonar estimate unusable here; .BIN heave only")
        st.std = float(np.std(applied))
        st.hs = 4.0 * st.std
        st.tp = _peak_period(applied, band_s)
        ser.applied = applied
        heave[idx] = np.interp(groups.t[idx], ser.t, applied)


def _hold_back_outliers(stats, pieces, heave, series) -> None:
    """Don't apply a recording whose swell is far above the session's.

    Sea state changes little over a survey, so a recording reading more than
    SESSION_OUTLIER_RATIO x the median Hs of the others is almost always
    position or data error being mistaken for heave.
    """
    ok = [st for st in stats if st.status == "ok"]
    if len(ok) < 3:
        return
    typical = float(np.median([st.hs for st in ok]))
    if typical <= 0:
        return
    for st, idx in zip(stats, pieces):
        if st.status == "ok" and st.hs > SESSION_OUTLIER_RATIO * typical:
            st.status = "suspect"
            st.notes.append(f"Hs {st.hs:.2f} m vs {typical:.2f} m typical")
            heave[idx] = 0.0
            for ser in series:
                if ser.recording == st.recording and ser.t[0] >= st.t_start - 1 and ser.t[-1] <= st.t_end + 1:
                    ser.applied = np.zeros_like(ser.applied)


def _filter_piece(groups, s, idx, r, band_s, bin_heave, strength, heave, stats, series) -> None:
    """Filter one continuous piece of a recording; writes into heave/stats/series."""
    t = groups.t[idx]
    st = RecordingStats(int(r), float(t[0]), float(t[-1]), "ok")
    stats.append(st)
    if t[-1] - t[0] < MIN_RECORDING_S:
        st.status = "short"
        return
    grid = np.arange(t[0], t[-1], 1.0 / FS)
    per_channel = []
    for c in np.unique(groups.channel[idx]):
        ci = idx[groups.channel[idx] == c]
        ok = np.isfinite(s[ci])
        if ok.sum() < 0.3 * ci.size or ok.sum() < 8:
            continue
        tc, sc = groups.t[ci][ok], s[ci][ok]
        y = np.interp(grid, tc, sc)
        # Don't bridge this channel's own pauses; the other channel may cover them.
        j = np.clip(np.searchsorted(tc, grid), 1, tc.size - 1)
        near = np.minimum(np.abs(grid - tc[j - 1]), np.abs(tc[j] - grid))
        y[near > 1.0] = np.nan
        per_channel.append(y)
    st.channels = len(per_channel)
    if not per_channel:
        st.status = "sparse"   # most pings filtered out or too thin to give an offset
        return
    stack = np.vstack(per_channel)
    with np.errstate(all="ignore"):
        raw = np.nanmean(stack, axis=0)
    have = np.isfinite(raw)
    if have.mean() < 0.5:
        st.status = "sparse"
        return
    raw = np.interp(grid, grid[have], raw[have])
    sonar = bandpass(raw, band_s)
    if len(per_channel) >= 2:
        a, b = (np.interp(grid, grid[np.isfinite(y)], y[np.isfinite(y)]) for y in per_channel[:2])
        both = np.isfinite(stack[0]) & np.isfinite(stack[1])
        if both.sum() > 100:
            st.channel_corr = float(np.corrcoef(bandpass(a, band_s)[both], bandpass(b, band_s)[both])[0, 1])
    applied = sonar
    b_f = None
    if bin_heave is not None:
        applied, b_f = _fuse(st, grid, sonar, band_s, bin_heave)
    if np.std(applied) > MAX_PLAUSIBLE_STD_M:
        # Metres of "heave" mean position or data errors (e.g. a GPS dropout
        # dragging soundings onto another line), not swell.
        st.status = "unreliable"
        st.std = float(np.std(applied))
        st.hs = 4.0 * st.std
        st.series = RecordingSeries(int(r), grid, raw - np.mean(raw), sonar, np.zeros_like(sonar), b_f)
        series.append(st.series)
        return
    applied = applied * float(strength)
    st.std = float(np.std(applied))
    st.hs = 4.0 * st.std
    st.tp = _peak_period(applied, band_s)
    heave[idx] = np.interp(t, grid, applied)
    st.series = RecordingSeries(int(r), grid, raw - np.mean(raw), sonar, applied, b_f)
    series.append(st.series)


# --- ArduPilot .BIN ---------------------------------------------------------

@dataclass
class BinHeave:
    """Heave from an ArduPilot log on a 10 Hz UTC grid (NaN outside coverage)."""

    t: np.ndarray
    imu: np.ndarray
    gps: np.ndarray
    blend: np.ndarray
    gps_lag_s: float
    name: str
    firmware: str = ""

    def sample(self, which: str, t: np.ndarray) -> np.ndarray:
        y = getattr(self, which)
        out = np.interp(t, self.t, y, left=np.nan, right=np.nan)
        # np.interp bridges NaN gaps by propagating NaN only at exact samples;
        # mark anything near a NaN source sample as missing too.
        nan_src = ~np.isfinite(y)
        if nan_src.any():
            j = np.clip(np.searchsorted(self.t, t), 1, self.t.size - 1)
            out[nan_src[j] | nan_src[j - 1]] = np.nan
        return out


BIN_FIELDS = {
    "IMU": ("TimeUS", "I", "AccX", "AccY", "AccZ"),
    "ATT": ("TimeUS", "Roll", "Pitch"),
    "GPS": ("TimeUS", "I", "Status", "GWk", "GMS", "Alt"),
    "MSG": ("Message",),
}


def _butter_bandpass_gain(f: np.ndarray, fs: float, band, order: int = BUTTER_ORDER) -> np.ndarray:
    """|H(f)| of scipy's digital Butterworth band-pass (from Odometer sea_state.py)."""
    warp = lambda hz: 2 * fs * np.tan(np.pi * np.asarray(hz) / fs)  # noqa: E731
    w1, w2 = warp(band[0]), warp(band[1])
    w = warp(np.clip(f, 0, fs / 2 * 0.999999))
    with np.errstate(divide="ignore", invalid="ignore"):
        lp = (w ** 2 - w1 * w2) / ((w2 - w1) * w)
        gain = 1 / np.sqrt(1 + lp ** (2 * order))
    return np.nan_to_num(gain)


def _imu_heave(acc: np.ndarray, fs: float, band=IMU_BAND_HZ) -> np.ndarray:
    """Positive-down heave from vertical acceleration (Odometer sea_state.heave)."""
    n = len(acc)
    pad = min(n - 1, int(60 * fs))
    x = np.concatenate([acc[pad:0:-1], acc, acc[-2:-pad - 2:-1]]) if pad > 0 else acc
    x = x - x.mean()
    nfft = 1 << (len(x) - 1).bit_length()
    f = np.fft.rfftfreq(nfft, 1 / fs)
    with np.errstate(divide="ignore"):
        integrate2 = np.where(f > 0, -1.0 / (2 * np.pi * f) ** 2, 0.0)
    z = np.fft.irfft(np.fft.rfft(x, nfft) * _butter_bandpass_gain(f, fs, band) ** 6 * integrate2, nfft)
    return z[pad:pad + n]


def _gps_utc_offset(gps: dict) -> Optional[float]:
    if not gps.get("TimeUS"):
        return None
    t = np.asarray(gps["TimeUS"], dtype=float) / 1e6
    week = np.asarray(gps["GWk"], dtype=float)
    ms = np.asarray(gps["GMS"], dtype=float)
    ok = (np.asarray(gps["Status"]) >= 3) & (week > 0)
    if "I" in gps:
        ok &= np.asarray(gps["I"]) == 0
    if ok.sum() < 10:
        return None
    utc = GPS_EPOCH_UNIX + week[ok] * 604800 + ms[ok] / 1000 - GPS_LEAP_SECONDS
    return float(np.median(utc - t[ok]))


def _lowpass(y: np.ndarray, fc: float, fs: float = FS) -> np.ndarray:
    sos = signal.butter(BUTTER_ORDER, fc, btype="lowpass", fs=fs, output="sos")
    pad = int(min(y.size - 1, 3 * fs / fc))
    return signal.sosfiltfilt(sos, y, padtype="even", padlen=pad)


def _best_lag(a: np.ndarray, b_at: Callable[[float], np.ndarray], max_lag: float) -> tuple[float, float]:
    """Lag L (s) maximising corr(a(t), b(t + L)), and that correlation."""
    best = (0.0, -np.inf)
    for lag in np.arange(-max_lag, max_lag + 1e-9, 1.0 / FS):
        b = b_at(float(lag))
        ok = np.isfinite(a) & np.isfinite(b)
        if ok.sum() < 50 or np.std(b[ok]) == 0 or np.std(a[ok]) == 0:
            continue
        c = float(np.corrcoef(a[ok], b[ok])[0, 1])
        if c > best[1]:
            best = (float(lag), c)
    return best


def load_bin(path: Path, progress: Optional[ProgressFn] = None) -> BinHeave:
    """IMU, GPS and blended heave from an ArduPilot DataFlash log, on a 10 Hz UTC grid."""
    from . import dataflash

    path = Path(path)
    if progress:
        progress("reading .BIN", 0.1)
    log = dataflash.read_messages(path, BIN_FIELDS)
    firmware = next((m for m in log["MSG"].get("Message", []) if m.startswith("Ardu")), "")
    offset = _gps_utc_offset(log["GPS"])
    if offset is None:
        raise ValueError("The .BIN has no GPS time (needs a 3D fix), so it can't be synced to the sonar.")
    imu, att, gps = log["IMU"], log["ATT"], log["GPS"]
    if len(imu.get("TimeUS", [])) < 100 or len(att.get("TimeUS", [])) < 2:
        raise ValueError("The .BIN has no IMU or attitude data.")
    if progress:
        progress("integrating IMU heave", 0.4)

    t = np.asarray(imu["TimeUS"], dtype=float) / 1e6
    ax, ay, az = (np.asarray(imu[k], dtype=float) for k in ("AccX", "AccY", "AccZ"))
    if "I" in imu:
        primary = np.asarray(imu["I"]) == 0
        t, ax, ay, az = t[primary], ax[primary], ay[primary], az[primary]
    order = np.argsort(t, kind="stable")
    t, ax, ay, az = t[order], ax[order], ay[order], az[order]
    att_t = np.asarray(att["TimeUS"], dtype=float) / 1e6
    phi = np.radians(np.interp(t, att_t, np.asarray(att["Roll"], dtype=float)))
    theta = np.radians(np.interp(t, att_t, np.asarray(att["Pitch"], dtype=float)))
    acc = -np.sin(theta) * ax + np.sin(phi) * np.cos(theta) * ay + np.cos(phi) * np.cos(theta) * az + G

    grid = np.arange(np.ceil((t[0] + offset) * FS) / FS, t[-1] + offset, 1.0 / FS)
    imu_h = np.full(grid.size, np.nan)
    breaks = np.flatnonzero(np.diff(t) > MAX_IMU_GAP_S) + 1
    for piece in np.split(np.arange(t.size), breaks):
        ts = t[piece]
        if ts.size < 100 or ts[-1] - ts[0] < MIN_RECORDING_S:
            continue
        fs_imu = 1.0 / float(np.median(np.diff(ts)))
        g_imu = np.arange(ts[0], ts[-1], 1.0 / fs_imu)
        h = _imu_heave(np.interp(g_imu, ts, acc[piece]), fs_imu)
        sel = (grid >= ts[0] + offset) & (grid <= ts[-1] + offset)
        imu_h[sel] = np.interp(grid[sel] - offset, g_imu, h)

    if progress:
        progress("reading GPS altitude", 0.7)
    gps_h = np.full(grid.size, np.nan)
    if gps.get("Alt"):
        gt = np.asarray(gps["TimeUS"], dtype=float) / 1e6
        alt = np.asarray(gps["Alt"], dtype=float)
        ok = np.asarray(gps["Status"]) >= 3
        if "I" in gps:
            ok &= np.asarray(gps["I"]) == 0
        gt, alt = gt[ok], alt[ok]
        if gt.size > 10:
            gbreaks = np.flatnonzero(np.diff(gt) > MAX_IMU_GAP_S) + 1
            for piece in np.split(np.arange(gt.size), gbreaks):
                if piece.size < 10 or gt[piece][-1] - gt[piece][0] < MIN_RECORDING_S:
                    continue
                sel = (grid >= gt[piece][0] + offset) & (grid <= gt[piece][-1] + offset)
                down = -np.interp(grid[sel] - offset, gt[piece], alt[piece])
                gps_h[sel] = down - _lowpass(down, 1.0 / 60.0)   # drop drift slower than a minute

    # GPS heights come out a little late; line GPS up with the IMU before blending.
    gps_lag = 0.0
    both = np.isfinite(imu_h) & np.isfinite(gps_h)
    if both.sum() > 600:
        i_b = bandpass(np.where(both, imu_h, 0.0), TCH_BAND_S)
        g_b = bandpass(np.where(both, gps_h, 0.0), TCH_BAND_S)
        shift = lambda L: np.interp(grid + L, grid, g_b)  # noqa: E731
        gps_lag, _ = _best_lag(i_b, shift, 1.0)
        gps_h = np.interp(grid + gps_lag, grid, gps_h, left=np.nan, right=np.nan)

    blend = np.full(grid.size, np.nan)
    both = np.isfinite(imu_h) & np.isfinite(gps_h)
    for run in _true_runs(both):
        if run.size < 3 * FS / BLEND_CROSSOVER_HZ:
            continue
        i_r, g_r = imu_h[run], gps_h[run]
        blend[run] = _lowpass(g_r, BLEND_CROSSOVER_HZ) + (i_r - _lowpass(i_r, BLEND_CROSSOVER_HZ))
    imu_only = np.isfinite(imu_h) & ~np.isfinite(blend)
    blend[imu_only] = imu_h[imu_only]
    if progress:
        progress(".BIN heave ready", 1.0)
    return BinHeave(grid, imu_h, gps_h, blend, float(gps_lag), path.name, firmware)


def _true_runs(mask: np.ndarray) -> list[np.ndarray]:
    idx = np.flatnonzero(mask)
    if idx.size == 0:
        return []
    return np.split(idx, np.flatnonzero(np.diff(idx) > 1) + 1)


def _fuse(
    st: RecordingStats,
    grid: np.ndarray,
    sonar: np.ndarray,
    band_s: tuple[float, float],
    bh: BinHeave,
) -> tuple[np.ndarray, Optional[np.ndarray]]:
    """Inverse-variance mix of the sonar and .BIN heave for one recording."""
    cover = np.isfinite(bh.sample("blend", grid))
    if cover.mean() < MIN_BIN_COVERAGE:
        st.bin_status = "no_coverage"
        return sonar, None

    def filtered(which: str, lag: float) -> np.ndarray:
        y = bh.sample(which, grid + lag)
        ok = np.isfinite(y)
        if ok.sum() < 8:
            return np.full(grid.size, np.nan)
        y = np.interp(grid, grid[ok], y[ok])
        return bandpass(y, band_s)

    lag, corr = _best_lag(sonar, lambda L: filtered("blend", L), MAX_LAG_S)
    st.bin_lag, st.bin_corr = lag, corr
    b = filtered("blend", lag)
    if not np.isfinite(corr) or corr < MIN_BIN_CORR:
        st.bin_status = "low_corr"
        st.notes.append(f".BIN and sonar disagree (r={corr:.2f}); sonar only")
        return sonar, b

    # Three-cornered hat over the band all three sources resolve.
    s_t = bandpass(sonar, TCH_BAND_S)
    i_t = bandpass(_fill(bh.sample("imu", grid + lag)), TCH_BAND_S)
    g_t = bandpass(_fill(bh.sample("gps", grid + lag)), TCH_BAND_S)
    v_si, v_sg, v_ig = np.var(s_t - i_t), np.var(s_t - g_t), np.var(i_t - g_t)
    floor = 1e-6
    var_s = max((v_si + v_sg - v_ig) / 2, floor)
    var_i = max((v_si + v_ig - v_sg) / 2, floor)
    var_g = max((v_sg + v_ig - v_si) / 2, floor)
    if not np.isfinite(g_t).all() or np.allclose(g_t, 0):
        var_b = var_i
    else:
        var_b = var_i * var_g / (var_i + var_g)
    w_s, w_b = 1 / var_s, 1 / var_b
    st.sonar_weight = float(w_s / (w_s + w_b))
    st.bin_status = "used"
    return (w_s * sonar + w_b * b) / (w_s + w_b), b


def _fill(y: np.ndarray) -> np.ndarray:
    ok = np.isfinite(y)
    if ok.all() or not ok.any():
        return np.nan_to_num(y)
    x = np.arange(y.size)
    return np.interp(x, x[ok], y[ok])
