#!/usr/bin/env python3
"""Second validation: PhysioNet "Gait in Neurodegenerative Disease" (gaitndd 1.0.0), against the stride times
published WITH the dataset by its authors (their own algorithm, not ours).

    python -I validate_gaitndd.py RAW_DIR OUT_DIR

RAW_DIR: the downloaded gaitndd files (RECORDS, subject-description.txt, <rec>.hea/.let/.rit/.ts).
Reads WFDB records with the `wfdb` package (pip install wfdb).

Data (doi:10.13026/C27G6C, ODC-By 1.0): one force-sensitive resistor signal per foot (whole-foot load), 300 Hz,
5 min of walking at the usual pace; 16 controls, 15 Parkinson's, 20 Huntington's, 13 ALS. The .ts file of each record lists, per left
stride, the time of the left heel strike that ends it (column 1, s) and the left/right stride, swing and stance
times (columns 2-5, 8-9) computed by the dataset's authors. That is the reference here (REFTS). The table keeps
strides that span turns or pauses, so REFTS applies the software's stride limit to the reference strides too
(REFTS_raw: without it).

Compared (each foot's signal alone, as the software's load index):
  v2, v3, v1   gait_analysis.detect_steps with each detector, stride limit applied
Outputs: per_recording_gaitndd.csv, table_gaitndd_events.csv (left heel strikes against the .ts times,
+/-100 ms), table_gaitndd_agreement.csv (per-recording means and CVs against REFTS, with bootstrap 95 % CIs
over recordings), table_gaitndd_per_stride.csv (left stride time, stride by stride), summary_gaitndd.json.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import wfdb

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "src"))
sys.path.insert(0, str(HERE.parent / "tests"))
import gait_analysis as ga  # noqa: E402
import validate_gaitpdb as vg  # noqa: E402

DETECTORS = ["v2", "v3", "v1"]
COLS = {"L": {"stride": 1, "swing": 3, "stance": 7}, "R": {"stride": 2, "swing": 4, "stance": 8}}
N_BOOT = 2000


def boot_ci(per_rec_fn, n_rec, rng, n=N_BOOT):
    """Percentile 95 % CI of a statistic by resampling recordings with replacement."""
    vals = []
    for _ in range(n):
        idx = rng.integers(0, n_rec, n_rec)
        try:
            vals.append(per_rec_fn(idx))
        except Exception:
            continue
    vals = np.array([v for v in vals if np.isfinite(v)])
    return (np.percentile(vals, 2.5), np.percentile(vals, 97.5)) if len(vals) else (np.nan, np.nan)


def ref_measures(ts, side, limit=True):
    """Reference means / CVs. The published .ts lists every stride, including those that span a turn or a pause
    (up to several seconds), so by default the same stride limit as the software is applied to the reference
    strides (and their swing / stance); limit=False gives the raw table."""
    ok = np.ones(len(ts), bool)
    if limit:
        s = ts[:, COLS[side]["stride"]]
        ok = s <= ga.stride_limit(s)
    out = {}
    for m, c in COLS[side].items():
        v = ts[ok, c]
        out[f"{m}_mean_s"] = v.mean()
        out[f"{m}_cv_pct"] = 100 * v.std(ddof=1) / v.mean()
    out["n_strides"] = int(ok.sum())
    out["n_excluded"] = int((~ok).sum())
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("raw")
    ap.add_argument("out")
    a = ap.parse_args()
    raw, out = Path(a.raw), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    recs = (raw / "RECORDS").read_text().split()

    rows, ev_rows, stride_rows, skipped = [], [], [], []
    for rec in recs:
        r = wfdb.rdrecord(str(raw / rec))
        x, fs = r.p_signal, r.fs
        t = np.arange(len(x)) / fs
        ts = np.loadtxt(raw / f"{rec}.ts", ndmin=2)
        E = ts[:, 0]                                         # left heel strikes ending each left stride
        lo, hi = E[0] - ts[0, 1], E[-1]
        group = rec.rstrip("0123456789")                       # als / control / hunt / park
        for k, side in enumerate(("L", "R")):
            sig = x[:, k]
            bad = np.isnan(sig).mean()
            if bad > 0.01:
                skipped.append({"record": rec, "side": side, "nan_fraction": bad})
                continue
            if bad:
                sig = pd.Series(sig).interpolate(limit_direction="both").to_numpy()
            base = {"record": rec, "group": group, "side": side}
            rows.append({**base, "method": "REFTS", **ref_measures(ts, side)})
            rows.append({**base, "method": "REFTS_raw", **ref_measures(ts, side, limit=False)})
            for det in DETECTORS:
                steps, _ = ga.detect_steps(t, sig, fs, det)
                hs = np.array([t[h] for h, _ in steps])
                to = np.array([t[o] for _, o in steps])
                keep = (hs >= lo - 0.15) & (hs <= hi + 0.15)
                m = vg.gait_measures(hs[keep], to[keep], limit=True)
                strides = np.diff(hs[keep])
                lim = ga.stride_limit(strides) if len(strides) else np.inf
                valid = strides[strides <= lim]
                m["stride_cv_ci95_low"], m["stride_cv_ci95_high"] = ga.cv_block_bootstrap_ci(valid)
                m["quality"] = ga.quality_flag(len(valid), len(strides) - len(valid))
                rows.append({**base, "method": det, **m})
                if side == "L":
                    d = hs[(hs >= lo + 0.5) & (hs <= hi + 0.5)]      # E[0] is the first reference event
                    err, nr, nd = vg.match(E, d, 0.10)
                    ev_rows.append({**base, "method": det, "n_ref": nr, "n_det": nd, "matched": len(err),
                                    "abs_err_sum_ms": 1000 * np.abs(err).sum(), "err_sum_ms": 1000 * err.sum()})
                    # stride by stride: reference stride ending at E[i] vs ours ending at the matched heel strike
                    for i in range(len(E)):
                        j = np.argmin(np.abs(hs - E[i])) if len(hs) else None
                        if j is None or j == 0 or abs(hs[j] - E[i]) > 0.10 or abs(hs[j - 1] - (E[i] - ts[i, 1])) > 0.10:
                            continue
                        stride_rows.append({**base, "method": det, "ref_stride_s": ts[i, 1],
                                            "stride_s": hs[j] - hs[j - 1]})

    pr = pd.DataFrame(rows)
    pr.to_csv(out / "per_recording_gaitndd.csv", index=False, float_format="%.5g")
    ev = pd.DataFrame(ev_rows)
    ev.to_csv(out / "per_recording_gaitndd_events.csv", index=False, float_format="%.5g")
    rng = np.random.default_rng(2026)

    evt = []
    for det, g in ev.groupby("method", sort=False):
        g = g.reset_index(drop=True)

        def f1(idx, g=g):
            s = g.iloc[idx][["n_ref", "n_det", "matched"]].sum()
            rec, prec = s.matched / s.n_ref, s.matched / s.n_det
            return 2 * rec * prec / (rec + prec)
        s = g[["n_ref", "n_det", "matched", "abs_err_sum_ms", "err_sum_ms"]].sum()
        rec, prec = s.matched / s.n_ref, s.matched / s.n_det
        per = g.matched / g.n_ref
        lo_, hi_ = boot_ci(f1, len(g), rng)
        evt.append({"method": det, "recordings": len(g), "n_ref": int(s.n_ref), "n_det": int(s.n_det),
                    "matched": int(s.matched), "recall": rec, "precision": prec,
                    "F1": 2 * rec * prec / (rec + prec), "F1_ci_low": lo_, "F1_ci_high": hi_,
                    "bias_ms": s.err_sum_ms / s.matched, "MAE_ms": s.abs_err_sum_ms / s.matched,
                    "n_rec_recall_below_0p9": int((per < 0.9).sum()),
                    "groups_recall_below_0p9": "; ".join(f"{k} {v}" for k, v in
                                                         g[per < 0.9].group.value_counts().items())})
    pd.DataFrame(evt).to_csv(out / "table_gaitndd_events.csv", index=False, float_format="%.4g")

    agr = []
    for side in ("L", "R"):
        w = pr[pr.side == side].pivot_table(index="record", columns="method",
                                            values=["stride_mean_s", "stride_cv_pct", "stance_mean_s",
                                                    "swing_cv_pct", "stance_cv_pct"])
        for meas in ["stride_mean_s", "stride_cv_pct", "stance_mean_s", "stance_cv_pct", "swing_cv_pct"]:
            for det in DETECTORS:
                x_, y_ = w[(meas, det)].to_numpy(), w[(meas, "REFTS")].to_numpy()
                ok = np.isfinite(x_) & np.isfinite(y_)
                xa, ya = x_[ok], y_[ok]
                lo_, hi_ = boot_ci(lambda idx: vg.icc_a1(xa[idx], ya[idx]), len(xa), rng)
                agr.append({"side": side, "measure": meas, "method": det, **vg.agreement(x_, y_),
                            "icc_ci_low": lo_, "icc_ci_high": hi_,
                            "median_abs_diff": np.median(np.abs(xa - ya)), "median_ref": np.median(ya)})
    pd.DataFrame(agr).to_csv(out / "table_gaitndd_agreement.csv", index=False, float_format="%.4g")

    st = pd.DataFrame(stride_rows)
    st["diff_ms"] = 1000 * (st.stride_s - st.ref_stride_s)
    st.groupby("method", sort=False).diff_ms.agg(
        n="size", bias_ms="mean", sd_ms="std", MAE_ms=lambda d: np.abs(d).mean(),
        P95_abs_ms=lambda d: np.percentile(np.abs(d), 95)).to_csv(out / "table_gaitndd_per_stride.csv",
                                                                  float_format="%.3g")
    # does the software's own 95 % CI of stride CV contain the reference CV? and does the quality flag help?
    unc = []
    ref = pr[pr.method == "REFTS"].set_index(["record", "side"])
    for det in DETECTORS:
        d = pr[pr.method == det].set_index(["record", "side"])
        j = d.join(ref[["stride_cv_pct"]], rsuffix="_ref").dropna(subset=["stride_cv_ci95_low", "stride_cv_pct_ref"])
        inside = (j.stride_cv_pct_ref >= j.stride_cv_ci95_low) & (j.stride_cv_pct_ref <= j.stride_cv_ci95_high)
        ad = (j.stride_cv_pct - j.stride_cv_pct_ref).abs()
        unc.append({"method": det, "n": len(j), "ref_cv_inside_ci": int(inside.sum()),
                    "coverage": inside.mean(), "median_ci_width": (j.stride_cv_ci95_high - j.stride_cv_ci95_low).median(),
                    "n_quality_low": int((j.quality == "low").sum()),
                    "median_absdiff_ok": ad[j.quality == "ok"].median(),
                    "median_absdiff_low": ad[j.quality == "low"].median()})
    pd.DataFrame(unc).to_csv(out / "table_gaitndd_uncertainty.csv", index=False, float_format="%.4g")
    print(pd.DataFrame(unc).to_string())
    summ = {"records": len(recs), "feet_analysed": int(len(pr[pr.method == "REFTS"])),
            "feet_skipped_invalid_signal": skipped, "reference_strides": int(pr[pr.method == "REFTS"].n_strides.sum())}
    (out / "summary_gaitndd.json").write_text(json.dumps(summ, indent=1, default=float))
    print(json.dumps(summ, indent=1, default=float))
    print(pd.read_csv(out / "table_gaitndd_events.csv").to_string())
    print(pd.read_csv(out / "table_gaitndd_per_stride.csv").to_string())
    a_ = pd.read_csv(out / "table_gaitndd_agreement.csv")
    print(a_[["side", "measure", "method", "n", "bias", "icc_a1", "icc_ci_low", "icc_ci_high", "median_abs_diff",
              "median_ref"]].to_string())


if __name__ == "__main__":
    main()
