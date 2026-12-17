"""Tests for the recording format reader and counter-based sample times (1.4.0)."""
import struct
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src"))
sys.path.insert(0, str(HERE))
import gait_analysis as ga  # noqa: E402
import insole_format as fmt  # noqa: E402
from test_gait_analysis import IDENTITY, synth_walk  # noqa: E402


def write_rec(path, t_ms, counter, F):
    vals = np.zeros((len(F), 15))
    vals[:, 2::3] = F                      # force as the z field, identity calibration
    fmt.write_recording(path, t_ms, counter, vals, np.zeros(15), "SYNTHETIC test recording")


# ---------- reference reader ----------
def test_packet_decode_round_trip():
    vals = np.array([[(-1) ** k * k * 1.25 for k in range(15)], [99.99] * 15])
    cnt = [65535, 0]
    buf = b"".join(struct.pack("<15hH", *[round(v * 100) for v in r], c) for r, c in zip(vals, cnt))
    v, c = fmt.decode_packets(buf)
    assert np.allclose(v, vals) and list(c) == cnt
    assert np.allclose(fmt.decode_baseline(buf[:30]), vals[0])


def test_dline_parsing():
    assert fmt.parse_dline("# Sensor S1: OK") is None
    c, v, sat = fmt.parse_dline("D,65535," + ",".join(["1.00"] * 15) + ",SAT")
    assert c == 65535 and v == [1.0] * 15 and sat
    c, v, sat = fmt.parse_dline("D,7,-0.00,123.45," + ",".join(["0.01"] * 13))
    assert c == 7 and v[:2] == [0.0, 123.45] and not sat
    assert fmt.parse_dline("D,12,1.0,2.0") is None


def test_dline_parsing_rejects_broken_lines():
    v15 = ",".join(["1.00"] * 15)
    v14 = ",".join(["1.00"] * 14)
    for bad in ["D,65537," + v15,                       # counter past uint16
                "D,12," + v14 + ",1.0D,13," + v15,      # line cut, next one ran into it
                "D,12," + v15 + ",1.00",                # extra field that is not SAT
                "D,12,nan," + v14, "D,12,inf," + v14,
                "D,12,1.5," + v14,                      # one decimal: tail lost
                "D,12,," + v14, "D,-1," + v15, "D,1e3," + v15]:
        assert fmt.parse_dline(bad) is None, bad


def test_counter_unwrap_gaps_and_restart():
    c = np.array([65533, 65534, 65535, 0, 3, 4, 7, 7, 8])      # wrap, 2 lost, 2 lost, duplicate (restart)
    s = fmt.unwrap_counter(c)
    assert list(s) == [0, 1, 2, 3, 6, 7, 10, 11, 12]
    rep = fmt.counter_report(c)
    assert rep["lost"] == 4 and rep["restarts"] == 1


def test_recording_round_trip(tmp_path):
    p = tmp_path / "r.csv"
    F = np.arange(30.0).reshape(6, 5)
    write_rec(p, np.arange(6) * 10, np.arange(6), F)
    with open(p, "a") as fh:
        fh.write("# sync_mark 1 at t_ms=40\n")
    r = fmt.read_recording(p)
    assert np.allclose(r["B"][:, :, 2], F) and list(r["counter"]) == list(range(6)) and r["sync_marks"] == [40.0]


# ---------- counter-based times in gait_analysis ----------
def test_counter_time_removes_ble_batching_jitter(tmp_path):
    n = 1000
    true_t = np.arange(n) / 100
    rng = np.random.default_rng(1)
    # BLE delivers notifications in bursts: receive time = end of a 30 ms connection event + jitter
    t_ms = np.ceil((true_t * 1000 + 1) / 30) * 30 + rng.integers(0, 4, n)
    t_ms = np.maximum.accumulate(t_ms)
    p = tmp_path / "P01_normal.csv"
    write_rec(p, t_ms, (np.arange(n) + 500) % 65536, np.zeros((n, 5)))
    t, _, info = ga.load_recording(p, "counter", return_info=True)
    assert info["time_source"] == "counter" and info["lost"] == 0
    assert np.allclose(np.diff(t), 0.01)
    th, _ = ga.load_recording(p, "host")
    assert np.abs(np.diff(th) - 0.01).max() > 0.02          # the host clock really is bursty


def test_lost_samples_filled_and_reported(tmp_path):
    n = 300
    F = np.tile(np.linspace(0, 299, n)[:, None], (1, 5))
    keep = np.ones(n, bool)
    keep[[100, 101, 102, 200]] = False
    p = tmp_path / "x.csv"
    write_rec(p, np.arange(n)[keep] * 10, np.arange(n)[keep], F[keep])
    t, dB, info = ga.load_recording(p, "counter", return_info=True)
    assert len(t) == n and info["lost"] == 4 and info["filled"].sum() == 4 and not info["long_gap"].any()
    assert np.allclose(dB[:, 0, 2], F[:, 0])                  # linear signal: interpolation is exact
    assert info["max_gap_ms"] == 30.0


def test_long_gap_drops_overlapping_steps_only(tmp_path):
    t0, F, hs, to = synth_walk(dur=40, seed=3)
    n = len(t0)
    gap = (t0 > 20.3) & (t0 < 20.6)                           # 300 ms BLE dropout inside one stance
    d = tmp_path / "data"
    d.mkdir()
    write_rec(d / "P01_normal.csv", (t0[~gap] * 1000).round(), np.arange(n)[~gap], F[~gap])
    (tmp_path / "cal.json").write_text(__import__("json").dumps(IDENTITY))
    out = tmp_path / "out"
    sys.argv = ["gait_analysis", str(d), "--calib", str(tmp_path / "cal.json"), "-o", str(out), "--time-source", "counter"]
    ga.main()
    q = pd.read_csv(out / "data_quality.csv")
    assert q.loc[0, "lost"] == gap.sum() and q.loc[0, "steps_dropped_long_gap"] >= 1
    steps = pd.read_csv(out / "steps_features.csv")
    covers = (steps["t_hs_s"] < 20.6) & (steps["t_to_s"] > 20.3)
    assert not covers.any()                                   # no kept stance overlaps the dropout
    assert len(steps) >= len(hs) - 4


def test_default_time_source_is_host(tmp_path):
    """The default stays the receive time so results published with 1.3.0 reproduce exactly
    (the gaitpdb time column is not an exact 10 ms grid)."""
    p = tmp_path / "h.csv"
    write_rec(p, [0, 10, 21, 30], [0, 1, 2, 3], np.zeros((4, 5)))
    t, _, info = ga.load_recording(p, return_info=True)
    assert info["time_source"] == "host" and np.allclose(t, [0, 0.01, 0.021, 0.03])


def test_counter_and_host_times_identical_for_uniform_files(tmp_path):
    """Files written with t_ms = 10*i and counter = i give the same times either way."""
    n = 12000
    p = tmp_path / "u.csv"
    write_rec(p, np.arange(n) * 10, np.arange(n) % 65536, np.zeros((n, 5)))
    tc, _ = ga.load_recording(p, "counter")
    th, _ = ga.load_recording(p, "host")
    assert np.array_equal(tc, th)
