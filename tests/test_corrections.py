"""Tide and heave corrections: timing, sonar heave recovery, tide maths, export columns."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from trimmer import data as D
from trimmer import heave as H
from trimmer import tides

from .synthetic import T0, heave_up, write_csv


@pytest.fixture(scope="module")
def ds(tmp_path_factory):
    path = tmp_path_factory.mktemp("corr") / "synthetic.csv"
    write_csv(path)
    d = D.Dataset(path)
    d._ensure_timing(None)
    return d


def test_ping_groups(ds):
    g = ds.ping_groups
    assert g.n == 2 * 2 * 1800                      # recordings x channels x pings
    assert set(np.unique(g.length)) == {80}
    assert set(np.unique(g.recording)) == {0, 1}    # numbered by time, shared by channels
    assert g.lat is not None and abs(g.lat - 19.7223) < 0.01
    assert abs(g.t_start - (T0 - 0.925)) < 1e-3


def test_sonar_heave_recovers_known_swell(ds):
    ds.start_corrections_job("heave", {"cell": 1.0})
    while ds.is_correcting():
        pass
    assert ds.corr_state["phase"] == "done", ds.corr_state.get("error")
    out = ds.apply_corrections({"swell": True, "band_s": (1.0, 22.0), "strength": 1.0})
    g = ds.ping_groups
    assert all(s.channels == 2 and s.channel_corr > 0.9 for s in out["stats"])
    ch0 = g.channel == 0
    truth_down = -heave_up(g.t[ch0] - T0)
    est = ds.group_heave[ch0]
    # Ignore filter start-up at each recording's ends.
    inner = np.zeros(ch0.sum(), bool)
    for r in (0, 1):
        sel = np.flatnonzero(g.recording[ch0] == r)
        inner[sel[150:-150]] = True
    r = np.corrcoef(est[inner], truth_down[inner])[0, 1]
    gain = np.std(est[inner]) / np.std(truth_down[inner])
    assert r > 0.95, r
    assert 0.85 < gain < 1.15, gain
    assert all(s.status == "ok" for s in out["stats"])

    # Correcting tightens the soundings around the seabed.
    from .synthetic import seabed

    raw_err = ds.depth_raw - seabed(ds.east, ds.north)
    cor_err = ds.depth - seabed(ds.east, ds.north)
    assert np.std(cor_err) < 0.6 * np.std(raw_err)


def test_strength_and_off(ds):
    ds.apply_corrections({"swell": True, "band_s": (1.0, 22.0), "strength": 0.5})
    half = ds.group_heave.copy()
    ds.apply_corrections({"swell": True, "band_s": (1.0, 22.0), "strength": 1.0})
    np.testing.assert_allclose(half * 2, ds.group_heave, atol=1e-9)
    ds.apply_corrections({"swell": False})
    np.testing.assert_array_equal(ds.depth, ds.depth_raw)
    assert ds._correction_snapshot() is None


def test_manual_tide_sign_and_interpolation(ds):
    # Shorter than an hour: start height only.
    ds.apply_corrections({"tide_mode": "manual", "manual_start": "0.4", "manual_end": "0.9"})
    np.testing.assert_allclose(ds.depth - ds.depth_raw, 0.4, atol=1e-6)
    # Elevation above datum = altitude + tide: shallower-looking numbers at high water.
    assert (ds.depth > ds.depth_raw).all()


def test_online_tide_uses_datum_offset(ds):
    g = ds.ping_groups
    ds.tide_result = {
        "provider": "NOAA CO-OPS", "station": {"id": "1", "name": "Test", "distance_km": 3.0},
        "product": "predicted tide", "times": [g.t_start - 600, g.t_end + 600],
        "heights": [0.1, 0.3], "datums": {"msl": 0.0, "mllw": 0.35, "lat": 0.5},
        "warnings": [], "attribution": "x",
    }
    ds.apply_corrections({"tide_mode": "online", "datum": "lat"})
    T = np.interp(g.t, [g.t_start - 600, g.t_end + 600], [0.1, 0.3]) + 0.5
    np.testing.assert_allclose(ds.group_tide, T)
    assert ds.corrections_info["alt_col"] == "altitude (m above LAT)"
    out = ds.apply_corrections({"tide_mode": "online", "datum": "mllw"})
    assert out["tide"]["datum"] == "MLLW"


def test_export_adds_columns(ds, tmp_path):
    ds.apply_corrections({
        "tide_mode": "manual", "manual_start": "0.25",
        "swell": True, "band_s": (1.0, 22.0), "strength": 1.0,
    })
    keep = np.ones(ds.n, bool)
    keep[::3] = False
    ds.keep_mask[:] = keep
    out = tmp_path / "out.csv"
    ds.export(out, chunk_rows=50_000)
    df = pd.read_csv(out)
    assert len(df) == keep.sum()
    for c in ("tide (m)", "heave (m)", "altitude (m above chart datum)", "altitude (m above surface)"):
        assert c in df.columns
    np.testing.assert_allclose(
        df["altitude (m above chart datum)"],
        df["altitude (m above surface)"] + df["tide (m)"] - df["heave (m)"],
        atol=2e-3,
    )
    np.testing.assert_allclose(df["altitude (m above chart datum)"], ds.depth[keep], atol=2e-3)


def test_cosine_interpolation():
    ext = [(0.0, 0.0), (100.0, 1.0)]
    v = tides.cosine_interpolate(ext, [0.0, 50.0, 100.0])
    np.testing.assert_allclose(v, [0.0, 0.5, 1.0])


def test_bandpass_passes_waves_blocks_drift():
    t = np.arange(0, 300, 0.1)
    wave = np.sin(2 * np.pi * t / 5)
    drift = 0.01 * t
    y = H.bandpass(wave + drift, (1.0, 22.0))
    assert np.corrcoef(y[300:-300], wave[300:-300])[0, 1] > 0.99


def test_fusion_weights_sources_and_finds_lag():
    """Sonar noisy, .BIN clean and 0.3 s late: the mix leans on the .BIN."""
    from trimmer.timing import PingGroups

    rng = np.random.default_rng(1)
    t = T0 + np.arange(0, 240, 0.1)
    truth = -heave_up(t - T0)
    n = t.size
    g = PingGroups(
        start=np.arange(n) * 10, length=np.full(n, 10), t=t,
        channel=np.zeros(n, np.int16), recording=np.zeros(n, np.int32), lat=None, lon=None,
    )
    s = truth + rng.normal(0, 0.08, n)
    grid = np.arange(t[0] - 100, t[-1] + 100, 0.1)
    late = -heave_up(grid - 0.3 - T0)
    bh = H.BinHeave(
        t=grid, imu=late + rng.normal(0, 0.01, grid.size), gps=late + rng.normal(0, 0.03, grid.size),
        blend=late + rng.normal(0, 0.01, grid.size), gps_lag_s=0.0, name="x.BIN",
    )
    heave, stats, _ = H.filter_recordings(g, s, (1.0, 22.0), bin_heave=bh)
    st = stats[0]
    assert st.bin_status == "used"
    assert abs(st.bin_lag - 0.3) < 0.15, st.bin_lag
    assert st.sonar_weight < 0.3, st.sonar_weight
    err_sonar_only = np.std(H.filter_recordings(g, s, (1.0, 22.0))[0][300:-300] - truth[300:-300])
    err_fused = np.std(heave[300:-300] - truth[300:-300])
    assert err_fused < err_sonar_only


def test_bad_recording_is_held_back():
    """A recording whose offsets are metres (bad positions) isn't 'corrected'."""
    from trimmer.timing import PingGroups

    rng = np.random.default_rng(2)
    t = np.concatenate([T0 + k * 1000 + np.arange(0, 120, 0.1) for k in range(4)])
    n = t.size
    rec = np.repeat(np.arange(4), n // 4).astype(np.int32)
    g = PingGroups(start=np.arange(n) * 5, length=np.full(n, 5), t=t,
                   channel=np.zeros(n, np.int16), recording=rec, lat=None, lon=None)
    s = -heave_up(t - T0) + rng.normal(0, 0.02, n)
    bad = rec == 2
    s[bad] += 0.9 * np.sin(2 * np.pi * t[bad] / 7.0)   # ~2.5 m 'Hs': position error
    heave, stats, _ = H.filter_recordings(g, s, (2.0, 12.0))
    status = {st.recording: st.status for st in stats}
    assert status[2] in ("suspect", "unreliable")
    assert all(status[r] == "ok" for r in (0, 1, 3))
    assert np.all(heave[bad] == 0)


def test_dem_export_uses_corrected_depth(ds, tmp_path):
    def mean_dem(path):
        lines = path.read_text().splitlines()
        nodata = float(next(l.split()[1] for l in lines[:6] if l.lower().startswith("nodata")))
        vals = np.array([float(v) for l in lines[6:] for v in l.split()])
        return vals[vals != nodata].mean()

    ds.keep_mask[:] = ds.depth_raw < 0
    ds.apply_corrections({})
    raw = tmp_path / "raw.asc"
    ds._run_dem_export(raw, 2.0, "mean", 32604, "asc", 100_000)
    assert ds.export_state["phase"] == "done", ds.export_state.get("error")
    ds.apply_corrections({"tide_mode": "manual", "manual_start": "0.4"})
    cor = tmp_path / "cor.asc"
    ds._run_dem_export(cor, 2.0, "mean", 32604, "asc", 100_000)
    assert abs((mean_dem(cor) - mean_dem(raw)) - 0.4) < 1e-3


def test_bin_covers_recording_where_sonar_fails():
    """Once the .BIN matches the sonar elsewhere, a broken recording uses the .BIN."""
    from trimmer.timing import PingGroups

    rng = np.random.default_rng(3)
    t = np.concatenate([T0 + k * 1000 + np.arange(0, 150, 0.1) for k in range(4)])
    n = t.size
    rec = np.repeat(np.arange(4), n // 4).astype(np.int32)
    g = PingGroups(start=np.arange(n) * 5, length=np.full(n, 5), t=t,
                   channel=np.zeros(n, np.int16), recording=rec, lat=None, lon=None)
    truth = -heave_up(t - T0)
    s = truth + rng.normal(0, 0.05, n)
    bad = rec == 1
    s[bad] = 0.8 * np.sin(2 * np.pi * t[bad] / 6.0)      # broken sonar: unrelated metres
    grid = np.arange(t[0] - 100, t[-1] + 100, 0.1)
    clean = -heave_up(grid - T0)
    bh = H.BinHeave(t=grid, imu=clean, gps=clean + rng.normal(0, 0.02, grid.size),
                    blend=clean, gps_lag_s=0.0, name="x.BIN")
    heave, stats, _ = H.filter_recordings(g, s, (2.0, 12.0), bin_heave=bh)
    st = {x.recording: x for x in stats}
    assert st[1].bin_status == "bin_only" and st[1].status == "ok"
    inner = np.flatnonzero(bad)[200:-200]
    assert np.corrcoef(heave[inner], truth[inner])[0, 1] > 0.95
    assert all(st[r].bin_status == "used" for r in (0, 2, 3))
