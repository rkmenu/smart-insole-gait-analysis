#!/usr/bin/env python3
"""Unit and end-to-end tests for gait_analysis.py on SYNTHETIC signals with known events.

    python -m pytest -q tests      (or: python tests/test_gait_analysis.py)

Covers the step detector (v1 and noise-aware v2) and the three defects found on public data (2026-12-06) and the core detector:
  1. find_sync_stamps must report no stamps when the recording has none
  2. reliability.csv must have a header (readable by pandas) when there is no retest condition
  3. a pause between steps must not produce an 11 s "stride" that inflates stride CV
the optional outlier-stride filter (--outlier-mad, v1.2.0), and detector v3, the stride-CV confidence
interval and the quality flag (v1.3.0).
"""
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
SRC = HERE.parent / "src"
sys.path.insert(0, str(SRC))
import gait_analysis as ga  # noqa: E402

FS = 100


def synth_walk(dur=60.0, stride=1.1, duty=0.62, pauses=(), stamps=False, noise=0.0, seed=0, bw=700.0):
    """Five-sensor vertical force for right-foot walking with known heel strikes / toe-offs.

    pauses: list of (time_s, length_s); walking stops for that long (no contact) at that time.
    stamps: add three sharp stamps at the start and end (the sync pattern of the pilot protocol).
    Returns t, F [n,5], hs (s), to (s).
    """
    rng = np.random.default_rng(seed)
    t = np.arange(0, dur, 1 / FS)
    F = np.zeros((t.size, 5))
    centre, width, share = [.15, .40, .65, .70, .86], [.12, .15, .12, .12, .07], [.30, .10, .18, .25, .18]
    hs, to = [], []
    t0 = 5.0
    pauses = list(pauses)
    while t0 + stride < dur - 5:
        if pauses and t0 >= pauses[0][0]:
            t0 += pauses.pop(0)[1]
            continue
        st = stride * duty * rng.uniform(0.97, 1.03)
        m = (t >= t0) & (t < t0 + st)
        p = (t[m] - t0) / st
        for i in range(5):
            F[m, i] = share[i] * bw * np.exp(-((p - centre[i]) / width[i]) ** 2) * np.sin(np.pi * p) ** 0.3
        hs.append(t0)
        to.append(t0 + st)
        t0 += stride * rng.uniform(0.98, 1.02)
    if stamps:
        for ts in (1.0, 1.6, 2.2, dur - 3.2, dur - 2.6, dur - 2.0):
            m = np.abs(t - ts) < 0.08
            F[m] += 0.35 * bw * (1 - np.abs(t[m] - ts) / 0.08)[:, None]
    F += rng.normal(0, noise, F.shape)
    return t, F, np.array(hs), np.array(to)


def write_csv(path, t, F):
    """Viewer CSV with force written as a z field (identity calibration: |dB| = F)."""
    with open(path, "w") as fh:
        fh.write("# SYNTHETIC test recording\n# baseline_mT," + ",".join(["0"] * 15) + "\n")
        fh.write("t_ms,counter," + ",".join(f"{s}_{a}_mT" for s in ga.SENSORS for a in "xyz") + "\n")
        for i in range(len(t)):
            fh.write(f"{int(round(t[i] * 1000))},{i % 65536}," + ",".join(f"0,0,{v:.3f}" for v in F[i]) + "\n")


IDENTITY = {"normal": {s: {"a": 1.0, "b": 0.0} for s in ga.SENSORS},
            "shear": {s: {"K": [[1.0, 0.0], [0.0, 1.0]]} for s in ga.SENSORS}}


# ---------- 1. sync stamps ----------
def test_no_stamps_reported_when_none_present():
    t, F, _, _ = synth_walk(stamps=False)
    st = ga.find_sync_stamps(t, F.sum(1), FS)
    assert st == [[], []], st


def test_stamps_found_when_present():
    t, F, _, _ = synth_walk(stamps=True)
    st = ga.find_sync_stamps(t, F.sum(1), FS)
    assert np.allclose(st[0], [1.0, 1.6, 2.2], atol=0.02), st
    assert np.allclose(st[1], [56.8, 57.4, 58.0], atol=0.02), st


def test_stamps_found_with_noise():
    t, F, _, _ = synth_walk(stamps=True, noise=10.0, seed=3)
    st = ga.find_sync_stamps(t, F.sum(1), FS)
    assert len(st[0]) == 3 and len(st[1]) == 3, st


# ---------- core detector ----------
def test_detector_recovers_known_events():
    t, F, hs, to = synth_walk(noise=5.0, seed=1)
    steps, _ = ga.detect_steps(t, F.sum(1), FS)
    assert len(steps) == len(hs), (len(steps), len(hs))
    e_hs = np.array([t[h] for h, _ in steps]) - hs
    e_to = np.array([t[o] for _, o in steps]) - to
    # thresholds of 8 % / 4 % of peak shift events by a few samples; 40 ms bound is checked, not tuned
    assert np.max(np.abs(e_hs)) < 0.04 and np.max(np.abs(e_to)) < 0.04, (e_hs, e_to)


def test_detector_v2_tolerates_noise_floor():
    # clipped noise lifts the swing-phase floor; v1 merged or split contacts here, v2 must not
    t, F, hs, _ = synth_walk(noise=10.0, seed=7)
    F = np.clip(F, 0, None)
    steps, _ = ga.detect_steps(t, F.sum(1), FS, "v2")
    assert abs(len(steps) - len(hs)) <= 1, (len(steps), len(hs))


# ---------- 3. stride upper limit ----------
def test_pause_does_not_create_long_stride():
    t, F, hs, _ = synth_walk(pauses=[(25.0, 9.0)], seed=2)
    steps, _ = ga.detect_steps(t, F.sum(1), FS)
    feats = ga.step_features(t, F, np.zeros((len(t), 5, 2)), steps, FS)
    assert feats["stride_s"].max() < 1.3, feats["stride_s"].max()
    assert (~feats["stride_ok"]).sum() == 2        # the pause interval and the last step (no next step)
    cv = 100 * feats["stride_s"].std() / feats["stride_s"].mean()
    assert cv < 3.0, cv


def test_stride_limit_rule():
    assert ga.stride_limit(np.array([1.0, 1.1, 1.0, 9.0, np.nan])) == 1.5
    assert ga.stride_limit(np.array([2.0, 2.1, 2.0])) == ga.MAX_STRIDE_S


# ---------- 2. reliability.csv, end to end ----------
def run_cli(files, events=None, extra=()):
    tmp = Path(tempfile.mkdtemp())
    d = tmp / "data"
    d.mkdir()
    for name, (t, F) in files.items():
        write_csv(d / f"{name}.csv", t, F)
    (tmp / "calib.json").write_text(json.dumps(IDENTITY))
    cmd = [sys.executable, str(SRC / "gait_analysis.py"), str(d), "--calib", str(tmp / "calib.json"),
           "-o", str(tmp / "out")]
    if events:
        ev = tmp / "ev"
        ev.mkdir()
        for name, (hs, to) in events.items():
            rows = [("HS", x) for x in hs] + [("TO", x) for x in to]
            pd.DataFrame(rows, columns=["event", "time_s"]).to_csv(ev / f"{name}_events.csv", index=False)
        cmd += ["--events-dir", str(ev)]
    cmd += list(extra)
    subprocess.run(cmd, check=True, capture_output=True)
    return tmp / "out"


def test_reliability_header_without_retest_and_summary_columns():
    t, F, hs, to = synth_walk(stamps=True, seed=4)
    out = run_cli({"P01_normal": (t, F)}, events={"P01_normal": (hs, to)})
    rel = pd.read_csv(out / "reliability.csv")
    assert list(rel.columns) == ["measure", "n", "ICC_3_1"] and rel.empty
    summ = pd.read_csv(out / "participant_summary.csv")
    for c in ("n_strides", "n_strides_excluded", "stride_cv_pct", "stance_cv_pct", "swing_cv_pct"):
        assert c in summ.columns, c
    ev = pd.read_csv(out / "event_validity.csv")
    assert set(ev["event"]) == {"HS", "TO"}


def test_event_times_keep_10ms_resolution_after_100s():
    # steps_features.csv used to be written with 4 significant digits: 103.45 s became 103.5 s
    t, F, hs, _ = synth_walk(dur=150.0, seed=5)
    out = run_cli({"P01_normal": (t, F)})
    st = pd.read_csv(out / "steps_features.csv")
    late = st[st.t_hs_s > 100].t_hs_s.to_numpy()
    err = np.array([np.min(np.abs(hs - x)) for x in late])
    assert len(late) > 10 and err.max() < 0.04, err.max()


def test_reliability_with_retest():
    files = {}
    for k in range(1, 5):
        for cond in ("normal", "retest"):
            t, F, _, _ = synth_walk(stride=0.95 + 0.1 * k, seed=10 * k + (cond == "retest"))
            files[f"P0{k}_{cond}"] = (t, F)
    out = run_cli(files)
    rel = pd.read_csv(out / "reliability.csv").set_index("measure")
    assert rel.loc["stride_s", "n"] == 4 and rel.loc["stride_s", "ICC_3_1"] > 0.9


# ---------- optional outlier-stride filter (v1.2.0) ----------
def test_outlier_rule_unit():
    s = np.array([1.0, 1.02, 0.98, 1.01, 0.99, 1.4, np.nan])
    flag = ga.flag_stride_outliers(s, 3.0)
    assert flag.tolist() == [False] * 5 + [True, False], flag
    assert not ga.flag_stride_outliers(s, None).any()                    # off by default
    assert not ga.flag_stride_outliers(np.ones(6), 3.0).any()            # MAD = 0: keep all


def test_turn_like_stride_removed_only_when_asked():
    # a 0.35 s hesitation makes one ~1.45 s stride: under the 1.5 x median limit, so stride_ok stays True
    t, F, _, _ = synth_walk(pauses=[(25.0, 0.35)], seed=6)
    off = pd.read_csv(run_cli({"P01_normal": (t, F)}) / "steps_features.csv")
    assert "stride_outlier" not in off.columns and off.stride_s.max() > 1.35
    out = run_cli({"P01_normal": (t, F)}, extra=["--outlier-mad", "3"])
    on = pd.read_csv(out / "steps_features.csv")
    assert on.stride_outlier.sum() >= 1 and on.stride_s.max() < 1.3, on.stride_s.max()
    assert (on.stride_ok == off.stride_ok).all()                         # length rule unchanged
    summ = pd.read_csv(out / "participant_summary.csv")
    assert summ.loc[0, "n_strides_outlier"] == on.stride_outlier.sum()
    assert summ.loc[0, "n_strides"] == off.stride_s.count() - on.stride_outlier.sum()


# ---------- v1.3.0: baseline drift (detector v3), uncertainty and quality flag ----------
def test_v3_follows_baseline_drift():
    # found on PhysioNet gaitndd: a slowly rising swing-phase baseline kept v2 "in contact" for minutes
    t, F, hs, _ = synth_walk(dur=120.0, seed=8, noise=3.0)
    tot = F.sum(1) + np.linspace(0, 250, len(t))
    s2, _ = ga.detect_steps(t, tot, FS, "v2")
    s3, _ = ga.detect_steps(t, tot, FS, "v3")
    assert len(s2) < 0.5 * len(hs)                                      # the defect
    assert abs(len(s3) - len(hs)) <= 1, (len(s3), len(hs))              # the fix
    e = np.array([t[h] for h, _ in s3])
    err = np.array([np.min(np.abs(hs - x)) for x in e])
    assert np.median(err) < 0.03


def test_v3_equals_v2_without_drift():
    t, F, hs, _ = synth_walk(seed=1, noise=5.0)
    s2, _ = ga.detect_steps(t, F.sum(1), FS, "v2")
    s3, _ = ga.detect_steps(t, F.sum(1), FS, "v3")
    assert len(s2) == len(s3) == len(hs)


def test_cv_bootstrap_ci_and_quality_flag():
    rng = np.random.default_rng(3)
    x = rng.normal(1.1, 0.033, 200)                                     # true CV 3 %
    lo, hi = ga.cv_block_bootstrap_ci(x)
    assert lo < 100 * x.std(ddof=1) / x.mean() < hi and 2.4 < lo and hi < 3.6, (lo, hi)
    assert np.isnan(ga.cv_block_bootstrap_ci(x[:15])[0])               # too few strides
    assert ga.quality_flag(100, 5) == "ok"
    assert ga.quality_flag(20, 0) == "low" and ga.quality_flag(100, 40) == "low"


def test_to_forces_z_calibration_and_coupling():
    """z-based keys: vertical force from |dBz| only; xy_per_z removes compression-induced x/y before shear."""
    n = 4
    dB = np.zeros((n, 5, 3))
    dB[:, 0, 2] = [0.0, 1.0, 2.0, 2.0]
    dB[:, 0, 0] = 0.05 * dB[:, 0, 2] + np.array([0, 0, 0, 0.5])    # coupling + real shear on the last row
    dB[:, 0, 1] = 0.03 * dB[:, 0, 2]
    K = [[10.0, 0.0], [0.0, 10.0]]
    old = {"normal": {"S1": {"a": 20.0, "b": 1.0}}, "shear": {"S1": {"K": K}}}
    new = {"normal": {"S1": {"a": 99.0, "b": 9.0, "a_z": 20.0, "b_z": 1.0, "xy_per_z": [0.05, 0.03]}},
           "shear": {"S1": {"K": K}}}
    Fn_o, Fs_o = ga.to_forces(dB, old)
    Fn_n, Fs_n = ga.to_forces(dB, new)
    z = dB[:, 0, 2]
    assert np.allclose(Fn_n[:, 0], 20 * z + z ** 2)                         # a_z/b_z used, a/b ignored
    assert np.allclose(Fn_o[:, 0], 20 * np.linalg.norm(dB[:, 0], axis=1) + np.linalg.norm(dB[:, 0], axis=1) ** 2)
    assert np.allclose(Fs_n[:3, 0], 0) and np.allclose(Fs_n[3, 0], [5.0, 0.0])   # only the real shear is left
    assert Fs_o[2, 0, 0] > 0.9                                              # old file: coupling reads as shear
    assert np.all(Fn_n[:, 1:] == 0) and np.all(Fs_n[:, 1:] == 0)            # uncalibrated sensors stay zero



def test_partial_calibration_warns_full_or_identity_does_not():
    """A bench file skipped for one sensor must not silently become 0 N for that sensor."""
    import warnings
    dB = np.ones((3, 5, 3))
    partial = {"normal": {s: {"a": 1.0, "b": 0.0} for s in ga.SENSORS if s != "S3"},
               "shear": {"S1": {"K": [[1.0, 0.0], [0.0, 1.0]]}}}
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        ga.to_forces(dB, partial)
    msgs = [str(x.message) for x in w]
    assert any("vertical" in m and "S3" in m for m in msgs), msgs
    assert any("shear" in m and "S2" in m for m in msgs), msgs
    with warnings.catch_warnings():
        warnings.simplefilter("error")                 # identity (as for gaitpdb) and empty: no warning
        ga.to_forces(dB, IDENTITY)
        ga.to_forces(dB, {"normal": {}, "shear": {}})


def test_empty_stand_file_does_not_stop_the_batch():
    t, F, _, _ = synth_walk(stamps=True, seed=6)
    ts = np.arange(0, 20, 1 / FS)
    out = run_cli({"P01_normal": (t, F), "P01_stand": (ts, np.zeros((ts.size, 5)))})
    sway = pd.read_csv(out / "standing_sway.csv")
    assert len(sway) == 1 and sway.drop(columns="participant").isna().all(axis=None)
    assert (out / "participant_summary.csv").exists()


if __name__ == "__main__":
    fails = 0
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn()
                print("PASS", name)
            except AssertionError as e:
                fails += 1
                print("FAIL", name, e)
    print(f"{fails} failed")
    sys.exit(1 if fails else 0)
