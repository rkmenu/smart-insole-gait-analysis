#!/usr/bin/env python3
"""
gait_analysis: gait events, stride / stance / swing times and their variability from in-shoe force signals.

Usage:
    python gait_analysis.py DATA_DIR --calib calibration.json [-o OUT_DIR] [--events-dir REF_DIR]
                            [--detector v1|v2|v3] [--outlier-mad K] [--time-source host|counter]

--time-source counter (recommended for insole recordings) takes sample times from the firmware's
counter instead of the receive time; see docs/DATA_FORMAT.md.

--outlier-mad K (off by default) also removes strides outside median +/- K*1.4826*MAD of the recording,
e.g. turns or speed changes; steps_features.csv then has a stride_outlier column.

DATA_DIR holds viewer recordings named  P01_normal.csv, P01_slow.csv, P01_fast.csv,
P01_wedgeL.csv, P01_wedgeM.csv, P01_retest.csv, P01_stand.csv  (participant code _ condition).
calibration.json holds the bench calibration (format in README.md; identity calibration for force data).

Optional reference gait events (already aligned to the insole clock using the three foot stamps;
see find_sync_stamps output): REF_DIR/P01_normal_events.csv with columns  event,time_s  (event = HS or TO).

Outputs in OUT_DIR (default DATA_DIR/gait_results):
    steps_features.csv     one row per step: timing, per-sensor vertical (v_*) and shear (s_*) features,
                           centre-of-pressure features, labels (participant, condition). Input for ML.
    samples_labelled/      per-recording sample-level CSV with force per sensor and a rule-based
                           gait-phase label (swing / loading / midstance / pushoff) - baseline for ML.
    participant_summary.csv  mean per participant x condition
    reliability.csv        ICC(3,1) normal vs retest for the main measures
    standing_sway.csv      centre-of-pressure sway in quiet standing
    sync_stamps.csv        detected stamp times at the start/end of each walking file
    data_quality.csv       per walking file: time source, samples, lost samples (counter gaps), restarts,
                           longest gap, steps dropped because they overlap a gap > 50 ms, sensors without signal
    event_validity.csv     (if reference events given) timing error of heel strike / toe-off
    fig_*.png

Requires: numpy, pandas, matplotlib.
Notes: vertical force uses the bench curve F = a|dB| + b|dB|^2, shear uses the 2x2 matrix K.
The sum of the five sensor forces is a load index, not total ground reaction force (only five points are measured).
"""
import argparse
import json
import re
import sys
import warnings
from io import StringIO
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

try:
    import insole_format                     # installed alongside (pip) or on the path (src/)
except ImportError:                          # pragma: no cover - running a copied file on its own
    import importlib.util as _ilu
    _spec = _ilu.spec_from_file_location("insole_format", Path(__file__).with_name("insole_format.py"))
    insole_format = _ilu.module_from_spec(_spec)
    _spec.loader.exec_module(insole_format)

SENSORS = ["S1", "S2", "S3", "S4", "S5"]
# sensor positions on a right insole, normalised: x = medial(0) -> lateral(1), y = heel(0) -> toe(1)
POS = {"S1": (0.50, 0.12), "S2": (0.72, 0.42), "S3": (0.76, 0.66), "S4": (0.30, 0.68), "S5": (0.26, 0.90)}
HEEL, LATERAL, MEDIAL_FF = ["S1"], ["S2", "S3"], ["S4", "S5"]
FOREFOOT = ["S3", "S4", "S5"]


TIME_SOURCE = "host"       # default, as in all earlier versions, so published results reproduce exactly;
                           # use "counter" for insole recordings (docs/DATA_FORMAT.md)
SAMPLE_HZ = 100.0          # firmware sample rate; the counter numbers 1/SAMPLE_HZ slots
MAX_FILL_SLOTS = 5         # lost-sample gaps up to this many slots are filled; longer ones mark steps unusable


def load_recording(path, time_source=None, fs=SAMPLE_HZ, return_info=False):
    """Read one viewer CSV: returns t (s) and dB [n, 5, 3] (field change in mT, baseline removed).

    time_source "counter" (recommended for insole recordings): times come from the firmware's sample counter, the sensor's own
    clock (docs/DATA_FORMAT.md). Lost samples (counter gaps) are filled by linear interpolation so the
    signal stays evenly sampled; info["filled"] marks them and info["long_gap"] marks gaps longer than
    MAX_FILL_SLOTS. Falls back to "host" when the file has no usable counter column.
    time_source "host" (default, the only behaviour before 1.4.0): times are the receive times t_ms written
    by the viewer, which carry BLE batching jitter of a few ms. Kept as the default so that results
    published with earlier versions reproduce exactly.
    A failed or missing sensor streams exactly 0, 0, 0 (docs/DATA_FORMAT.md). Where that sensor has a
    baseline, those samples are set to the baseline (no load); otherwise minus the baseline, about 12 mT,
    would read as a large false force. Files without a baseline offset (force data) are not affected.
    With return_info=True a third value is returned: a dict with time_source, samples, lost, restarts,
    lost_fraction, max_gap_ms, filled [n] bool, long_gap [n] bool, sensor_off [5] share of samples in
    which the sensor gave no signal.
    """
    time_source = time_source or TIME_SOURCE
    text = Path(path).read_text().splitlines()
    base = None
    for ln in text:
        if ln.startswith("# baseline_mT,"):
            base = np.array([float(v) for v in ln.split(",")[1:16]]).reshape(5, 3)
    rows = [ln for ln in text if ln and not ln.startswith("#")]
    df = pd.read_csv(StringIO("\n".join(rows)))
    t = df["t_ms"].to_numpy(float) / 1000.0
    B = df[[f"{s}_{a}_mT" for s in SENSORS for a in "xyz"]].to_numpy(float).reshape(-1, 5, 3)
    if base is None:
        base = np.median(B[: max(10, len(B) // 50)], axis=0)
    n = len(t)
    zero = np.all(B == 0, axis=2)
    off = zero & (np.any(base != 0, axis=1) | zero.all(axis=0))
    B = np.where(off[:, :, None], base, B)
    info = {"sensor_off": off.mean(axis=0), "time_source": "host", "samples": n, "lost": 0, "restarts": 0, "lost_fraction": 0.0,
            "max_gap_ms": 0.0, "filled": np.zeros(n, bool), "long_gap": np.zeros(n, bool)}
    cnt = df["counter"] if "counter" in df else None
    if time_source == "counter" and cnt is not None and cnt.notna().all() and n > 1:
        rep = insole_format.counter_report(cnt.to_numpy(np.int64))
        slot = insole_format.unwrap_counter(cnt.to_numpy(np.int64))
        info.update(rep, time_source="counter")
        step = np.diff(slot)
        info["max_gap_ms"] = float((step.max() - 1) * 1000.0 / fs) if step.size else 0.0
        if rep["lost"]:
            full = np.arange(slot[0], slot[-1] + 1)
            Bf = np.empty((full.size, 5, 3))
            for k in range(15):
                Bf[:, k // 3, k % 3] = np.interp(full, slot, B[:, k // 3, k % 3])
            filled = ~np.isin(full, slot)
            long_gap = np.zeros(full.size, bool)
            for i in np.flatnonzero(step - 1 > MAX_FILL_SLOTS):
                long_gap[(full > slot[i]) & (full < slot[i + 1])] = True
            B, slot = Bf, full
            info["filled"], info["long_gap"] = filled, long_gap
        t = t[0] + slot / fs        # same start as the host clock, so sync stamps and reference events line up
    out = (t, B - base)
    return out + (info,) if return_info else out


def drop_steps_in_long_gaps(steps, long_gap):
    """Remove (hs, to) steps whose stance or following swing overlaps samples of a long counter gap."""
    if not long_gap.any():
        return steps, 0
    bad = np.concatenate([[0], np.cumsum(long_gap)])     # bad[j] - bad[i] = gap samples in [i, j)
    keep = []
    for k, (h, o) in enumerate(steps):
        end = steps[k + 1][0] if k + 1 < len(steps) else o + 1
        if bad[min(end, len(long_gap))] - bad[h] == 0:
            keep.append((h, o))
    return keep, len(steps) - len(keep)


def to_forces(dB, calib):
    """dB [n,5,3] mT -> Fn [n,5] N (vertical), Fs [n,5,2] N (shear x=lateral+, y=toe+)."""
    n = dB.shape[0]
    Fn = np.zeros((n, 5))
    Fs = np.zeros((n, 5, 2))
    # A sensor left out of the calibration gives 0 N. That is right for a deliberate identity or
    # all-missing file, but if only some sensors are calibrated (a bench file was skipped), the zeros
    # would silently bias CoP, the lateral index and that sensor's features, so say so.
    has_n = [bool(calib.get("normal", {}).get(s)) for s in SENSORS]
    has_s = [bool(calib.get("shear", {}).get(s)) for s in SENSORS]
    for kind, has in (("vertical", has_n), ("shear", has_s)):
        if any(has) and not all(has):
            missing = [s for s, h in zip(SENSORS, has) if not h]
            warnings.warn(f"calibration has no {kind} entry for {', '.join(missing)}: "
                          f"those sensors read 0 N {kind} force", stacklevel=2)
    for i, s in enumerate(SENSORS):
        c = calib["normal"].get(s)
        xy = dB[:, i, :2]
        if c:
            if "a_z" in c:
                # z-based calibration (analyze_bench, 2026-12-17 on): vertical force from |dBz| only, so
                # sideways magnet movement under shear does not read as extra vertical force
                mag, a, b = np.abs(dB[:, i, 2]), c["a_z"], c["b_z"]
            else:
                mag, a, b = np.linalg.norm(dB[:, i, :], axis=1), c["a"], c["b"]
            Fn[:, i] = np.maximum(a * mag + b * mag ** 2, 0)
            if "xy_per_z" in c:
                # the part of dBx / dBy that vertical compression alone causes (measured on the bench)
                xy = xy - np.outer(dB[:, i, 2], np.asarray(c["xy_per_z"], float))
        K = calib.get("shear", {}).get(s)
        if K:
            Fs[:, i, :] = xy @ np.array(K["K"])
    return Fn, Fs


def smooth(x, w):
    """Centred moving average over w samples (edges padded with the edge value)."""
    if w <= 1:
        return x
    k = np.ones(w) / w
    return np.convolve(np.pad(x, (w // 2, w - 1 - w // 2), mode="edge"), k, mode="valid")


DETECTOR = "v3"          # default since 1.3.0; "v2" = global noise-floor thresholds (1.1-1.2), "v1" = original
MIN_EVENT_S = 0.08       # v2: contacts and gaps shorter than this are treated as noise


LOCAL_WIN_S = 10.0       # v3: window for the local floor / peak (baseline drift)


def _hysteresis(sm, on, off):
    """on / off may be scalars or per-sample arrays (v3)."""
    on = np.broadcast_to(on, sm.shape)
    off = np.broadcast_to(off, sm.shape)
    contact = np.zeros(len(sm), bool)
    state = False
    for i, v in enumerate(sm):
        state = v > on[i] if not state else v > off[i]
        contact[i] = state
    return contact


def _local_percentiles(sm, fs, qs, win_s=LOCAL_WIN_S, hop_s=1.0):
    """Percentiles of sm in a moving window (centre every hop_s), linearly interpolated to every sample.
    Recordings shorter than the window get the global percentiles."""
    n = len(sm)
    w, hop = int(round(win_s * fs)), max(1, int(round(hop_s * fs)))
    if n <= w:
        return [np.full(n, v) for v in np.percentile(sm, qs)]
    centres = np.arange(w // 2, n - w // 2 + hop, hop).clip(max=n - 1 - w // 2)
    vals = np.array([np.percentile(sm[c - w // 2:c + w // 2], qs) for c in centres])
    idx = np.arange(n)
    return [np.interp(idx, centres, vals[:, j]) for j in range(len(qs))]


def detect_steps(t, total, fs, detector=None):
    """Heel strike / toe-off from the summed load index with hysteresis thresholds.

    v1: 30 ms moving average; on/off at 8 % / 4 % of the 95th percentile.
    v2: thresholds measured from the noise floor (on/off = floor + 8 % / 4 % of the range, floor = 5th
        percentile, range = 95th - 5th percentile); the off threshold is also kept at least 3 noise SD above
        the floor (noise SD from the median absolute first difference); contacts and gaps shorter than
        MIN_EVENT_S are removed. Identical to v1 on noise-free data with a zero floor, apart from the cleaning.
    v3 (default): as v2, but floor and range are the 5th / 95th percentiles in a moving LOCAL_WIN_S window, so
        the thresholds follow a drifting baseline (found on PhysioNet gaitndd). Same as v2 without drift.
    All keep stances of 0.25-2.0 s. Returns ([(heel-strike index, toe-off index), ...], contact boolean array).
    """
    detector = detector or DETECTOR
    sm = smooth(total, max(1, int(0.03 * fs)))
    if detector == "v1":
        peak = np.percentile(sm, 95)
        contact = _hysteresis(sm, 0.08 * peak, 0.04 * peak)
    else:
        if detector == "v3":                            # local floor / peak: follows baseline drift
            floor, peak = _local_percentiles(sm, fs, [5, 95])
        else:
            floor, peak = np.percentile(sm, [5, 95])
        rng = peak - floor
        sd = 1.4826 * np.median(np.abs(np.diff(sm))) / np.sqrt(2)
        off = floor + np.maximum(0.04 * rng, 3 * sd)
        on = np.maximum(floor + 0.08 * rng, off + 0.04 * rng)
        contact = _hysteresis(sm, on, off)
        n = max(1, int(round(MIN_EVENT_S * fs)))
        for val in (False, True):                       # fill short gaps, then drop short contacts
            c = np.r_[False, contact == val, False]
            st = np.where(~c[:-1] & c[1:])[0]
            en = np.where(c[:-1] & ~c[1:])[0]
            for a, b in zip(st, en):
                if b - a < n and a > 0 and b < len(contact):
                    contact[a:b] = not val
    edges = np.diff(contact.astype(int))
    hs = np.where(edges == 1)[0] + 1
    to = np.where(edges == -1)[0] + 1
    steps = []
    for h in hs:
        nxt = to[to > h]
        if not len(nxt):
            break
        o = nxt[0]
        stance = t[o] - t[h]
        if 0.25 <= stance <= 2.0:
            steps.append((h, o))
    return steps, contact


STAMP_GAP_S = (0.25, 0.90)      # spacing between consecutive stamps of the three-stamp sync pattern
STAMP_MAX_CONTACT_S = 0.35      # one stamp is a brief contact; a walking stance lasts longer


def find_sync_stamps(t, total, fs, window_s=15, n_stamps=3):
    """Times of the three-stamp sync pattern in the first and last window_s seconds.

    Contacts are runs where the load index exceeds 10 % of the window maximum. A stamp is a contact
    no longer than STAMP_MAX_CONTACT_S whose peak exceeds 60 % of the window maximum. The pattern is
    n_stamps such contacts in a row with peaks STAMP_GAP_S apart. Walking does not match because a
    stance is longer than a stamp. Returns [start_times, end_times]; an empty list means no pattern was
    found, and nothing is trimmed.
    """
    out = []
    for lo, hi in ((t[0], t[0] + window_s), (t[-1] - window_s, t[-1])):
        m = (t >= lo) & (t <= hi)
        x = total[m]
        tt = t[m]
        if len(x) < 5 or x.max() <= 0:
            out.append([])
            continue
        c = np.r_[False, x > 0.10 * x.max(), False]
        on = np.where(~c[:-1] & c[1:])[0]
        off = np.where(c[:-1] & ~c[1:])[0]              # contact = samples on .. off-1
        cand = []                                       # (peak time, is_stamp) per contact
        for a, b in zip(on, off):
            i = a + int(np.argmax(x[a:b]))
            dur = tt[b - 1] - tt[a]
            cand.append((tt[i], dur <= STAMP_MAX_CONTACT_S and x[i] > 0.6 * x.max()))
        found = []
        starts = range(len(cand) - n_stamps + 1)
        for k in (starts if not out else reversed(starts)):   # start window: first pattern; end: last
            grp = cand[k:k + n_stamps]
            gaps = np.diff([g[0] for g in grp])
            if all(g[1] for g in grp) and np.all((gaps >= STAMP_GAP_S[0]) & (gaps <= STAMP_GAP_S[1])):
                found = [float(g[0]) for g in grp]
                break
        out.append(found)
    return out


def cop(F):
    """Centre of pressure from five sensor forces, normalised insole coordinates."""
    xs = np.array([POS[s][0] for s in SENSORS])
    ys = np.array([POS[s][1] for s in SENSORS])
    tot = F.sum(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return (F @ xs) / tot, (F @ ys) / tot


def phase_labels(Fn, contact, steps):
    """Rule-based phases: loading (until heel peak), midstance (until forefoot > heel), pushoff."""
    lab = np.where(contact, "stance", "swing").astype(object)
    heel = Fn[:, 0]
    ff = Fn[:, [2, 3, 4]].sum(axis=1)
    for h, o in steps:
        hp = h + int(np.argmax(heel[h:o]))
        cross = np.where(ff[hp:o] > heel[hp:o])[0]
        c = hp + (cross[0] if len(cross) else (o - hp) // 2)
        lab[h:hp] = "loading"
        lab[hp:c] = "midstance"
        lab[c:o] = "pushoff"
    lab[lab == "stance"] = "midstance"
    return lab


MAX_STRIDE_S = 2.5       # absolute upper limit for one stride (heel strike to next heel strike, same foot)
MAX_STRIDE_REL = 1.5     # ... and at most this multiple of the recording's median stride


def stride_limit(raw_strides):
    """Upper stride limit for one recording: min(MAX_STRIDE_S, MAX_STRIDE_REL x median stride)."""
    ok = raw_strides[np.isfinite(raw_strides) & (raw_strides <= MAX_STRIDE_S)]
    return min(MAX_STRIDE_S, MAX_STRIDE_REL * np.median(ok)) if len(ok) else MAX_STRIDE_S


def flag_stride_outliers(stride_s, k):
    """Optional outlier rule for one recording (off by default): a valid stride is an outlier when it lies
    outside median +/- k * 1.4826 * MAD of the recording's valid strides (e.g. a turn or a speed change
    that is still under stride_limit()). Returns a boolean array, True = outlier; NaN strides are never flagged."""
    s = np.asarray(stride_s, float)
    out = np.zeros(s.size, bool)
    v = np.isfinite(s)
    if k is None or v.sum() < 3:
        return out
    med = np.median(s[v])
    mad = 1.4826 * np.median(np.abs(s[v] - med))
    if mad > 0:
        out[v] = np.abs(s[v] - med) > k * mad
    return out


def apply_outlier_filter(feats, k):
    """Add column stride_outlier and blank stride_s / swing_s of outlier strides (stride_ok is kept as the
    stride_limit() result, so excluded-for-length and outlier strides are counted separately)."""
    flag = flag_stride_outliers(feats["stride_s"].to_numpy(), k) if len(feats) else np.zeros(0, bool)
    feats["stride_outlier"] = flag
    feats.loc[flag, ["stride_s", "swing_s"]] = np.nan
    return feats


MIN_STRIDES_OK = 30      # quality flag: fewer valid strides than this -> "low"
MAX_EXCLUDED_OK = 0.20   # quality flag: more than this share of strides excluded (limit + outliers) -> "low"


def cv_block_bootstrap_ci(x, n_boot=1000, block=10, seed=0):
    """95 % CI of the coefficient of variation (%) of a stride series by moving-block bootstrap.
    Blocks (default 10 strides) keep the stride-to-stride correlation of gait; NaN strides are dropped first.
    Returns (low, high), NaN for fewer than 2 blocks of strides."""
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    n = len(x)
    if n < 2 * block:
        return np.nan, np.nan
    rng = np.random.default_rng(seed)
    starts = np.arange(n - block + 1)
    k = int(np.ceil(n / block))
    cvs = np.empty(n_boot)
    for b in range(n_boot):
        idx = (rng.choice(starts, k)[:, None] + np.arange(block)).ravel()[:n]
        y = x[idx]
        cvs[b] = 100 * y.std(ddof=1) / y.mean()
    return tuple(np.percentile(cvs, [2.5, 97.5]))


def quality_flag(n_valid, n_excluded):
    """'ok' or 'low': low when there are fewer than MIN_STRIDES_OK valid strides or more than MAX_EXCLUDED_OK of
    the strides were excluded. A screening aid with fixed, documented thresholds, not a validated score."""
    tot = n_valid + n_excluded
    if n_valid < MIN_STRIDES_OK or (tot and n_excluded / tot > MAX_EXCLUDED_OK):
        return "low"
    return "ok"


def step_features(t, Fn, Fs, steps, fs):
    """One row per stance phase. stride_s / swing_s are NaN (stride_ok = False) when the interval to the
    next heel strike exceeds stride_limit(): a pause, turn or missed step, not a real stride."""
    rows = []
    raw = np.array([t[steps[k + 1][0]] - t[h] for k, (h, _) in enumerate(steps[:-1])] + [np.nan]) \
        if steps else np.array([])
    lim = stride_limit(raw)
    for k, (h, o) in enumerate(steps):
        ok = bool(np.isfinite(raw[k]) and raw[k] <= lim)
        r = {"step": k + 1, "t_hs_s": t[h], "t_to_s": t[o], "stance_s": t[o] - t[h],
             "stride_s": raw[k] if ok else np.nan, "stride_ok": ok}
        r["swing_s"] = r["stride_s"] - r["stance_s"]
        seg = slice(h, o)
        tot = Fn[seg].sum(axis=1)
        r["v_total_peak_N"] = tot.max()
        r["v_total_impulse_Ns"] = tot.sum() / fs
        for i, s in enumerate(SENSORS):
            f = Fn[seg, i]
            r[f"v_{s}_peak_N"] = f.max()
            r[f"v_{s}_tpeak_pct"] = 100 * np.argmax(f) / max(1, len(f))
            r[f"v_{s}_impulse_Ns"] = f.sum() / fs
            sh = Fs[seg, i, :]
            mag = np.linalg.norm(sh, axis=1)
            j = int(np.argmax(mag))
            r[f"s_{s}_peak_N"] = mag[j]
            r[f"s_{s}_ml_at_peak_N"] = sh[j, 0]      # + lateral
            r[f"s_{s}_ap_at_peak_N"] = sh[j, 1]      # + toward toes (propulsive)
            r[f"s_{s}_ap_min_N"] = sh[:, 1].min()    # braking
            r[f"s_{s}_ap_max_N"] = sh[:, 1].max()    # propulsion
        lat = Fn[seg][:, [1, 2]].sum()
        med = Fn[seg][:, [3, 4]].sum()
        r["v_lateral_index"] = (lat - med) / (lat + med) if lat + med > 0 else np.nan
        cx, cy = cop(Fn[seg])
        ok = np.isfinite(cx)
        if ok.sum() > 3:
            r["cop_ml_mean"] = np.nanmean(cx)
            r["cop_ml_mid"] = cx[ok][ok.sum() // 2]
            r["cop_ap_range"] = np.nanmax(cy) - np.nanmin(cy)
            r["cop_path_len"] = np.nansum(np.hypot(np.diff(cx[ok]), np.diff(cy[ok])))
        rows.append(r)
    return pd.DataFrame(rows)


def icc_3_1(x, y):
    """ICC(3,1), two-way mixed, consistency, single measures, for paired arrays."""
    d = np.column_stack([x, y])
    d = d[np.all(np.isfinite(d), axis=1)]
    n, k = d.shape
    if n < 3:
        return np.nan
    gm = d.mean()
    ssr = k * ((d.mean(1) - gm) ** 2).sum()
    ssc = n * ((d.mean(0) - gm) ** 2).sum()
    sse = ((d - gm) ** 2).sum() - ssr - ssc
    msr, mse = ssr / (n - 1), sse / ((n - 1) * (k - 1))
    return (msr - mse) / (msr + (k - 1) * mse)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("data_dir")
    ap.add_argument("--calib", required=True)
    ap.add_argument("-o", "--out")
    ap.add_argument("--events-dir")
    ap.add_argument("--detector", choices=["v1", "v2", "v3"], default=DETECTOR,
                    help="step detector: v2 (default, noise-floor aware), v3 (v2 with a local floor and peak over "
                         "10 s windows, for baseline drift) or v1 (original)")
    ap.add_argument("--outlier-mad", type=float, metavar="K", default=None,
                    help="optional: drop strides outside median +/- K*1.4826*MAD of the recording (e.g. 3); "
                         "off by default")
    ap.add_argument("--time-source", choices=["counter", "host"], default=TIME_SOURCE,
                    help="host (default, as before 1.4.0): sample times from the receive time t_ms; counter "
                         "(recommended for insole recordings): from the firmware's sample counter, lost samples "
                         "filled and reported in data_quality.csv")
    a = ap.parse_args(argv)
    data = Path(a.data_dir)
    out = Path(a.out) if a.out else data / "gait_results"
    (out / "samples_labelled").mkdir(parents=True, exist_ok=True)
    calib = json.loads(Path(a.calib).read_text())

    all_steps, sway, syncs, validity, quality = [], [], [], [], []
    example_done = False
    for f in sorted(data.glob("P*_*.csv")):
        m = re.match(r"(P\d+)_([A-Za-z]+)$", f.stem)
        if not m:
            continue
        pid, cond = m.groups()
        t, dB, info = load_recording(f, a.time_source, return_info=True)
        fs = (len(t) - 1) / (t[-1] - t[0])
        quality.append({"participant": pid, "condition": cond, "time_source": info["time_source"],
                        "samples": info["samples"], "lost": info["lost"],
                        "lost_pct": round(100 * info["lost_fraction"], 3), "restarts": info["restarts"],
                        "max_gap_ms": info["max_gap_ms"], "steps_dropped_long_gap": 0,
                        "sensor_off_pct": " ".join(f"{s}:{100 * v:.1f}" for s, v in zip(SENSORS, info["sensor_off"]) if v)})
        Fn, Fs = to_forces(dB, calib)
        total = Fn.sum(axis=1)

        if cond == "stand":
            cx, cy = cop(Fn)
            ok = np.isfinite(cx) & (total > 0.2 * np.median(total))
            if not ok.any():           # all-zero or unloaded stand file: report NaN instead of stopping the batch
                print(f"warning: {f.name}: no loaded samples, standing sway left empty", file=sys.stderr)
                sway.append({"participant": pid, "cop_ml_range": np.nan, "cop_ap_range": np.nan,
                             "cop_path_per_s": np.nan, "heel_share_pct": np.nan})
                continue
            sway.append({"participant": pid, "cop_ml_range": np.ptp(cx[ok]), "cop_ap_range": np.ptp(cy[ok]),
                         "cop_path_per_s": np.sum(np.hypot(np.diff(cx[ok]), np.diff(cy[ok]))) / (t[-1] - t[0]),
                         "heel_share_pct": 100 * Fn[ok, 0].sum() / total[ok].sum()})
            continue

        st = find_sync_stamps(t, total, fs)
        syncs.append({"participant": pid, "condition": cond,
                      "start_stamps_s": " ".join(f"{v:.3f}" for v in st[0]),
                      "end_stamps_s": " ".join(f"{v:.3f}" for v in st[1])})
        steps, contact = detect_steps(t, total, fs, a.detector)
        # drop the stamps: ignore steps in the first/last 3 s around detected stamps
        lo = (st[0][-1] + 0.5) if st[0] else t[0]
        hi = (st[1][0] - 0.5) if st[1] else t[-1]
        steps = [(h, o) for h, o in steps if t[h] > lo and t[o] < hi]
        steps, quality[-1]["steps_dropped_long_gap"] = drop_steps_in_long_gaps(steps, info["long_gap"])
        feats = step_features(t, Fn, Fs, steps, fs)
        if a.outlier_mad is not None:
            feats = apply_outlier_filter(feats, a.outlier_mad)
        feats.insert(0, "condition", cond)
        feats.insert(0, "participant", pid)
        all_steps.append(feats)

        lab = phase_labels(Fn, contact, steps)
        smp = pd.DataFrame({"t_s": t, "phase": lab})
        for i, s in enumerate(SENSORS):
            smp[f"{s}_Fn_N"] = Fn[:, i]
            smp[f"{s}_Fml_N"] = Fs[:, i, 0]
            smp[f"{s}_Fap_N"] = Fs[:, i, 1]
        smp.to_csv(out / "samples_labelled" / f"{pid}_{cond}_labelled.csv", index=False, float_format="%.3f")

        if a.events_dir:
            ef = Path(a.events_dir) / f"{pid}_{cond}_events.csv"
            if ef.exists():
                ev = pd.read_csv(ef)
                for kind, ins in (("HS", [t[h] for h, _ in steps]), ("TO", [t[o] for _, o in steps])):
                    ins = np.array(ins)
                    for rt in ev.loc[ev.event == kind, "time_s"]:
                        if len(ins):
                            d = ins[np.argmin(np.abs(ins - rt))] - rt
                            if abs(d) < 0.15:
                                validity.append({"participant": pid, "condition": cond, "event": kind, "error_ms": 1000 * d})

        if not example_done and cond == "normal" and len(steps) > 3:
            h0, o3 = steps[1][0], steps[3][1]
            fig, axs = plt.subplots(2, 1, figsize=(8, 5), sharex=True)
            for i, s in enumerate(SENSORS):
                axs[0].plot(t[h0:o3], Fn[h0:o3, i], label=s)
                axs[1].plot(t[h0:o3], Fs[h0:o3, i, 1], label=s)
            for h, o in steps[1:4]:
                for ax in axs:
                    ax.axvspan(t[h], t[o], color="0.9", zorder=0)
            axs[0].set_ylabel("Vertical (N)")
            axs[1].set_ylabel("A-P shear (N)\n+ propulsive")
            axs[1].set_xlabel("Time (s)")
            axs[0].legend(ncol=5, fontsize=7)
            axs[0].set_title(f"{pid} normal walking, three steps (grey = stance)", fontsize=9)
            fig.tight_layout()
            fig.savefig(out / "fig_example_steps.png", dpi=160)
            plt.close(fig)
            example_done = True

    steps_df = pd.concat(all_steps, ignore_index=True) if all_steps else pd.DataFrame()
    steps_df.to_csv(out / "steps_features.csv", index=False, float_format="%.6g")   # times > 100 s need 6 digits
    pd.DataFrame(syncs).to_csv(out / "sync_stamps.csv", index=False)
    pd.DataFrame(quality).to_csv(out / "data_quality.csv", index=False)
    if sway:
        pd.DataFrame(sway).to_csv(out / "standing_sway.csv", index=False, float_format="%.4g")

    if steps_df.empty:
        pd.DataFrame(columns=["measure", "n", "ICC_3_1"]).to_csv(out / "reliability.csv", index=False)
    else:
        num = steps_df.select_dtypes("number").columns.drop(["step", "t_hs_s", "t_to_s", "stride_ok", "stride_outlier"], errors="ignore")
        summ = steps_df.groupby(["participant", "condition"])[list(num)].mean()
        summ.insert(0, "n_steps", steps_df.groupby(["participant", "condition"]).size())
        g = steps_df.groupby(["participant", "condition"])
        summ.insert(1, "n_strides", g["stride_s"].count())
        summ.insert(2, "n_strides_excluded", g["stride_ok"].apply(lambda x: int((~x.astype(bool)).sum())) - 1)
        if "stride_outlier" in steps_df:
            summ.insert(3, "n_strides_outlier", g["stride_outlier"].apply(lambda x: int(x.astype(bool).sum())))
        for c in ("stride_s", "stance_s", "swing_s"):          # within-recording variability, CV = 100 SD / mean
            summ[c.replace("_s", "_cv_pct")] = 100 * g[c].std() / g[c].mean()
        summ["cadence_steps_per_min"] = 120.0 / summ["stride_s"]
        ci = g["stride_s"].apply(lambda x: cv_block_bootstrap_ci(x.to_numpy()))
        summ["stride_cv_ci95_low"] = [c[0] for c in ci]
        summ["stride_cv_ci95_high"] = [c[1] for c in ci]
        n_out = summ["n_strides_outlier"] if "n_strides_outlier" in summ else 0
        summ["quality"] = [quality_flag(nv, ne) for nv, ne in
                           zip(summ["n_strides"], summ["n_strides_excluded"] + n_out)]
        summ.to_csv(out / "participant_summary.csv", float_format="%.4g")

        rel = []
        measures = ["stance_s", "stride_s", "v_total_peak_N", "v_S1_peak_N", "v_S4_peak_N",
                    "s_S1_ap_min_N", "s_S4_ap_max_N", "v_lateral_index"]
        if {"normal", "retest"} <= set(steps_df.condition):
            p = summ.reset_index()
            a1 = p[p.condition == "normal"].set_index("participant")
            a2 = p[p.condition == "retest"].set_index("participant")
            common = a1.index.intersection(a2.index)
            for mname in measures:
                if mname in a1:
                    rel.append({"measure": mname, "n": len(common),
                                "ICC_3_1": icc_3_1(a1.loc[common, mname].to_numpy(), a2.loc[common, mname].to_numpy())})
        pd.DataFrame(rel, columns=["measure", "n", "ICC_3_1"]).to_csv(out / "reliability.csv", index=False,
                                                                      float_format="%.3f")

        # condition comparison figure: lateral index and medio-lateral shear at the 5th MT
        conds = [c for c in ["normal", "slow", "fast", "wedgeL", "wedgeM", "retest"] if c in set(steps_df.condition)]
        fig, axs = plt.subplots(1, 2, figsize=(9, 3.4))
        for ax, col, yl in ((axs[0], "v_lateral_index", "Lateral load index\n(+ lateral, - medial)"),
                            (axs[1], "s_S3_ml_at_peak_N", "5th MT M-L shear at peak (N)\n+ lateral")):
            vals = [summ.reset_index().query("condition == @c")[col].dropna().to_numpy() for c in conds]
            ax.boxplot(vals, tick_labels=conds)
            ax.set_ylabel(yl)
            ax.grid(alpha=.3)
        fig.tight_layout()
        fig.savefig(out / "fig_conditions.png", dpi=160)
        plt.close(fig)

    if validity:
        v = pd.DataFrame(validity)
        v.to_csv(out / "event_validity_all.csv", index=False, float_format="%.1f")
        v.groupby("event")["error_ms"].agg(["count", "mean", "std", lambda x: np.mean(np.abs(x))]) \
            .rename(columns={"<lambda_0>": "MAE"}).to_csv(out / "event_validity.csv", float_format="%.1f")
    print(f"Done: {len(steps_df)} steps from {steps_df.participant.nunique() if len(steps_df) else 0} participants. Results in {out}")


if __name__ == "__main__":
    main()
