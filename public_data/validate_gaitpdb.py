#!/usr/bin/env python3
"""Validation analyses for the software paper, on PhysioNet gaitpdb 1.0.0 and on synthetic ground truth.

    python -I validate_gaitpdb.py RAW_DIR GAIT_RESULTS_DIR SUBJECTS_CSV OUT_DIR [--old-gait OLD_gait_analysis.py]

RAW_DIR           downloaded gaitpdb .txt files (walks 01 and 10)
GAIT_RESULTS_DIR  output of gait_analysis.py run on adapt_gaitpdb.py output (steps_features.csv)
SUBJECTS_CSV      subjects.csv written by adapt_gaitpdb.py (P-code -> source file, study, group)
--old-gait        optional copy of the pre-fix gait_analysis.py, to count false sync-stamp detections

Methods compared (right foot):
  REF   reference events: the dataset's own total right-foot force (column 19, all 8 sensors), contact when
        above 5 % of the recording's 95th percentile, contacts and gaps shorter than 0.10 s removed.
        This is a threshold rule on a richer signal, NOT an independent gold standard (no force plate).
  OURS  gait_analysis.py on the 5-sensor reduction, as run by the CLI (default detector v2: noise-floor
        aware hysteresis, contact/gap cleaning, stance 0.25-2.0 s, stride limit).
  OURS_v1  the original detector (fixed 8 %/4 % of 95th percentile), same stride limit.
  B20   naive baseline on the same 5-sensor sum: contact when > 20 N, no smoothing, no hysteresis,
        no duration checks, no stride limit.
  B5    naive relative baseline: contact when > 5 % of the 95th percentile of the 5-sensor sum, otherwise as B20.
All outputs are CSV tables; nothing is typed in by hand.
"""
import argparse
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src"))
sys.path.insert(0, str(HERE.parent / "tests"))
import gait_analysis as ga  # noqa: E402
import test_gait_analysis as tga  # noqa: E402  (synthetic generator with known events)

FS = 100
TOL = 0.10            # event matching tolerance (s)
EDGE = 1.0            # ignore events within 1 s of the start/end of a recording
MAP = {"S1": [1], "S2": [2, 4], "S3": [6], "S4": [7], "S5": [8]}
COND = {"normal": "01", "dualtask": "10"}


def load_raw(path):
    x = np.loadtxt(path)
    t = x[:, 0]
    F5 = np.clip(np.column_stack([x[:, [8 + n for n in MAP[s]]].sum(1) for s in MAP]), 0, None)
    return t, F5, x[:, 18]


def edges(contact):
    d = np.diff(np.r_[0, contact.astype(int), 0])
    return np.where(d == 1)[0], np.where(d == -1)[0]          # onset index, offset index (exclusive)


def ref_events(t, tot):
    c = tot > 0.05 * np.percentile(tot, 95)
    on, off = edges(c)
    min_n = int(0.10 * FS)
    for a, b in zip(off[:-1], on[1:]):                       # fill short gaps
        if b - a < min_n:
            c[a:b] = True
    on, off = edges(c)
    keep = (off - on) >= min_n                               # drop short contacts
    on, off = on[keep], off[keep]
    return t[on], t[np.minimum(off, len(t) - 1)]


def naive_events(t, tot, thr):
    on, off = edges(tot > thr)
    n = min(len(on), len(off))
    return t[on[:n]], t[np.minimum(off[:n], len(t) - 1)]


def ours_events(t, F5, det="v2"):
    steps, _ = ga.detect_steps(t, F5.sum(1), FS, det)
    return np.array([t[h] for h, _ in steps]), np.array([t[o] for _, o in steps])


def match(ref, det, tol=TOL):
    """Greedy one-to-one matching by time; returns errors (det - ref) of matched pairs, n_ref, n_det."""
    ref, det = np.asarray(ref), np.asarray(det)
    used = np.zeros(len(det), bool)
    err = []
    for r in ref:
        if not len(det):
            break
        d = np.abs(det - r)
        d[used] = np.inf
        j = int(np.argmin(d))
        if d[j] <= tol:
            used[j] = True
            err.append(det[j] - r)
    return np.array(err), len(ref), len(det)


def window(ev, t):
    ev = np.asarray(ev)
    return ev[(ev >= t[0] + EDGE) & (ev <= t[-1] - EDGE)]


def gait_measures(hs, to, limit=True):
    """Mean and CV of stride, stance, swing from heel strikes and toe-offs of one recording."""
    hs, to = np.asarray(hs), np.asarray(to)
    stride = np.diff(hs)
    if limit and len(stride):
        lim = ga.stride_limit(stride)
        n_excl = int((stride > lim).sum())
        stride = np.where(stride <= lim, stride, np.nan)
    else:
        n_excl = 0
    stance = np.array([to[to > h][0] - h if np.any(to > h) else np.nan for h in hs[:-1]])
    swing = stride - stance
    out = {"n_strides": int(np.isfinite(stride).sum()), "n_excluded": n_excl}
    for name, v in (("stride", stride), ("stance", stance), ("swing", swing)):
        v = v[np.isfinite(v)]
        out[f"{name}_mean_s"] = v.mean() if len(v) > 2 else np.nan
        out[f"{name}_cv_pct"] = 100 * v.std(ddof=1) / v.mean() if len(v) > 2 else np.nan
    out["stance_pct"] = 100 * out["stance_mean_s"] / out["stride_mean_s"]
    return out


def icc_a1(x, y):
    """ICC(2,1) absolute agreement, two-way random, single measures."""
    d = np.column_stack([x, y])
    d = d[np.all(np.isfinite(d), 1)]
    n, k = d.shape
    gm = d.mean()
    msr = k * ((d.mean(1) - gm) ** 2).sum() / (n - 1)
    msc = n * ((d.mean(0) - gm) ** 2).sum() / (k - 1)
    sse = ((d - gm) ** 2).sum() - (n - 1) * msr - (k - 1) * msc
    mse = sse / ((n - 1) * (k - 1))
    return (msr - mse) / (msr + (k - 1) * mse + k * (msc - mse) / n)


def agreement(a, b):
    """Bland-Altman bias and 95 % limits (a - b), ICC(2,1), Pearson r, n."""
    m = np.isfinite(a) & np.isfinite(b)
    d = a[m] - b[m]
    return {"n": int(m.sum()), "bias": d.mean(), "loa_low": d.mean() - 1.96 * d.std(ddof=1),
            "loa_high": d.mean() + 1.96 * d.std(ddof=1), "icc_a1": icc_a1(a[m], b[m]),
            "r": stats.pearsonr(a[m], b[m])[0], "median_diff": np.median(d),
            "iqr_low": np.percentile(d, 25), "iqr_high": np.percentile(d, 75),
            "n_absdiff_gt_0p05": int((np.abs(d) > 0.05 * np.nanmedian(np.abs(b[m]))).sum())}


def event_row(name, kind, err, n_ref, n_det):
    tp = len(err)
    rec = tp / n_ref if n_ref else np.nan
    prec = tp / n_det if n_det else np.nan
    return {"method": name, "event": kind, "n_ref": n_ref, "n_det": n_det, "matched": tp,
            "recall": rec, "precision": prec, "F1": 2 * rec * prec / (rec + prec) if tp else 0.0,
            "bias_ms": 1000 * err.mean() if tp else np.nan,
            "MAE_ms": 1000 * np.abs(err).mean() if tp else np.nan,
            "P95_abs_ms": 1000 * np.percentile(np.abs(err), 95) if tp else np.nan}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("raw")
    ap.add_argument("gait")
    ap.add_argument("subjects")
    ap.add_argument("out")
    ap.add_argument("--old-gait")
    ap.add_argument("--noise", default="0,5,10,25,50")
    a = ap.parse_args()
    raw, out = Path(a.raw), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    subj = pd.read_csv(a.subjects).set_index("participant")
    cli = pd.read_csv(Path(a.gait) / "steps_features.csv")
    old = None
    if a.old_gait:
        spec = importlib.util.spec_from_file_location("old_gait", a.old_gait)
        old = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(old)
    noise_levels = [float(v) for v in a.noise.split(",")]
    rng = np.random.default_rng(2026)

    per_rec, ev_acc, noise_acc, stamps, split = [], {}, {}, [], []
    for (pid, cond), g in cli.groupby(["participant", "condition"]):
        info = subj.loc[pid]
        f = raw / f"{info.source_id}_{COND[cond]}.txt"
        t, F5, tot8 = load_raw(f)
        R = [window(e, t) for e in ref_events(t, tot8)]
        meth = {"OURS": [window(g.t_hs_s, t), window(g.t_to_s, t)],
                "OURS_v1": [window(e, t) for e in ours_events(t, F5, "v1")],
                "B20": [window(e, t) for e in naive_events(t, F5.sum(1), 20.0)],
                "B5": [window(e, t) for e in naive_events(t, F5.sum(1), 0.05 * np.percentile(F5.sum(1), 95))]}
        base = {"participant": pid, "condition": cond, "source_id": info.source_id, "study": info.study,
                "group": info.group, "duration_s": t[-1] - t[0]}
        rows = {"REF": gait_measures(*R)}
        for m, (hs, to) in meth.items():
            rows[m] = gait_measures(hs, to, limit=m.startswith("OURS"))
            for k, (r, d) in enumerate(zip(R, (hs, to))):
                e, nr, nd = match(r, d)
                acc = ev_acc.setdefault((m, "HS TO".split()[k]), [[], 0, 0])
                acc[0].extend(e)
                acc[1] += nr
                acc[2] += nd
        rows["OURS_nolimit"] = gait_measures(*meth["OURS"], limit=False)
        # CLI stride values (what users get) for cross-check with the re-derived OURS row
        rows["OURS"]["cli_stride_mean_s"] = g.stride_s.mean()
        for m, v in rows.items():
            per_rec.append({**base, "method": m, **v})

        # split-half (first vs second half of the strides of this recording), OURS
        hs, to = meth["OURS"]
        h = len(hs) // 2
        if h > 10:
            split.append({**base, **{f"{k}_1": v for k, v in gait_measures(hs[:h], to[to < hs[h]]).items()},
                          **{f"{k}_2": v for k, v in gait_measures(hs[h:], to[to >= hs[h]]).items()}})

        # sync stamps: no stamps exist in gaitpdb, so every detection is false
        st_new = ga.find_sync_stamps(t, F5.sum(1), FS)
        row = {**base, "new_start": len(st_new[0]), "new_end": len(st_new[1])}
        if old is not None:
            st_old = old.find_sync_stamps(t, F5.sum(1), FS)
            row.update(old_start=len(st_old[0]), old_end=len(st_old[1]))
        stamps.append(row)

        # noise robustness: white noise per sensor added to the 5-sensor input, reference stays clean
        for sd in noise_levels:
            Fn = np.clip(F5 + rng.normal(0, sd, F5.shape), 0, None) if sd > 0 else F5
            dets = {"OURS": ours_events(t, Fn), "OURS_v1": ours_events(t, Fn, "v1"), "B20": naive_events(t, Fn.sum(1), 20.0),
                    "B5": naive_events(t, Fn.sum(1), 0.05 * np.percentile(Fn.sum(1), 95))}
            for m, (hs_n, to_n) in dets.items():
                hs_n, to_n = window(hs_n, t), window(to_n, t)
                e, nr, nd = match(R[0], hs_n)
                acc = noise_acc.setdefault((sd, m), {"err": [], "nr": 0, "nd": 0, "cv_d": []})
                acc["err"].extend(e)
                acc["nr"] += nr
                acc["nd"] += nd
                acc["cv_d"].append(gait_measures(hs_n, to_n, limit=m.startswith("OURS"))["stride_cv_pct"]
                                   - rows["REF"]["stride_cv_pct"])

    pr = pd.DataFrame(per_rec)
    pr.to_csv(out / "per_recording.csv", index=False, float_format="%.5g")

    # Table: event detection vs REF
    pd.DataFrame([event_row(m, k, np.array(v[0]), v[1], v[2]) for (m, k), v in sorted(ev_acc.items())]) \
        .to_csv(out / "table_events_vs_ref.csv", index=False, float_format="%.4g")

    # Table: per-recording agreement of gait measures with REF
    wide = pr.pivot_table(index=["participant", "condition"], columns="method",
                          values=["stride_mean_s", "stride_cv_pct", "stance_mean_s", "swing_cv_pct", "stance_pct"])
    agr = []
    for meas in ["stride_mean_s", "stance_mean_s", "stance_pct", "stride_cv_pct", "swing_cv_pct"]:
        for m in ["OURS", "OURS_v1", "OURS_nolimit", "B20", "B5"]:
            agr.append({"measure": meas, "method": m,
                        **agreement(wide[(meas, m)].to_numpy(), wide[(meas, "REF")].to_numpy())})
    pd.DataFrame(agr).to_csv(out / "table_agreement_vs_ref.csv", index=False, float_format="%.4g")

    # Table: group summaries (OURS and REF)
    grp = []
    for m in ["OURS", "REF"]:
        d = pr[pr.method == m]
        for (study, group, cond), x in d.groupby(["study", "group", "condition"]):
            r = {"method": m, "study": study, "group": group, "condition": cond, "n": len(x)}
            for c in ["stride_mean_s", "stride_cv_pct", "swing_cv_pct", "stance_pct", "n_excluded"]:
                r[f"{c}_mean"] = x[c].mean()
                r[f"{c}_sd"] = x[c].std(ddof=1)
                r[f"{c}_median"] = x[c].median()
            grp.append(r)
    pd.DataFrame(grp).to_csv(out / "table_groups.csv", index=False, float_format="%.4g")

    # Tests: PD vs control within each study (walk 01), dual task vs usual in Ga (paired)
    tests = []
    for m in ["OURS", "REF"]:
        d = pr[(pr.method == m) & (pr.condition == "normal")]
        for study, x in d.groupby("study"):
            for c in ["stride_mean_s", "stride_cv_pct", "swing_cv_pct"]:
                pt, co = x[x.group == "Pt"][c].dropna(), x[x.group == "Co"][c].dropna()
                u = stats.mannwhitneyu(pt, co, alternative="two-sided")
                tests.append({"method": m, "comparison": f"{study}: Pt vs Co (usual walk)", "measure": c,
                              "n1": len(pt), "n2": len(co), "median1": pt.median(), "median2": co.median(),
                              "stat": u.statistic, "p": u.pvalue,
                              "effect_r_rank_biserial": 2 * u.statistic / (len(pt) * len(co)) - 1})
        d = pr[(pr.method == m) & (pr.study == "Ga")]
        for group, x in d.groupby("group"):
            w = x.pivot_table(index="participant", columns="condition", values=["stride_mean_s", "stride_cv_pct",
                                                                                "swing_cv_pct"])
            for c in ["stride_mean_s", "stride_cv_pct", "swing_cv_pct"]:
                p = w[c].dropna()
                if len(p) >= 5:
                    s = stats.wilcoxon(p["dualtask"], p["normal"])
                    tests.append({"method": m, "comparison": f"Ga {group}: dual task vs usual (paired)",
                                  "measure": c, "n1": len(p), "n2": len(p), "median1": p["dualtask"].median(),
                                  "median2": p["normal"].median(), "stat": s.statistic, "p": s.pvalue})
    pd.DataFrame(tests).to_csv(out / "table_group_tests.csv", index=False, float_format="%.4g")

    # Split-half reliability
    sp = pd.DataFrame(split)
    sp.to_csv(out / "split_half_raw.csv", index=False, float_format="%.5g")
    rel = []
    for c in ["stride_mean_s", "stance_mean_s", "stance_pct", "stride_cv_pct", "swing_cv_pct"]:
        x, y = sp[f"{c}_1"].to_numpy(), sp[f"{c}_2"].to_numpy()
        rel.append({"measure": c, "n_recordings": int(np.isfinite(x + y).sum()), "ICC_3_1": ga.icc_3_1(x, y),
                    "ICC_A_1": icc_a1(x, y)})
    pd.DataFrame(rel).to_csv(out / "table_split_half.csv", index=False, float_format="%.3f")

    # Sync stamps
    st = pd.DataFrame(stamps)
    st.to_csv(out / "sync_stamps_check.csv", index=False)
    summ = {"recordings": len(st), "new_any_detection": int(((st.new_start > 0) | (st.new_end > 0)).sum())}
    if old is not None:
        summ["old_any_detection"] = int(((st.old_start > 0) | (st.old_end > 0)).sum())
    # Stride limit effect
    o = pr[pr.method == "OURS"]
    summ["strides_total"] = int(o.n_strides.sum() + o.n_excluded.sum())
    summ["strides_excluded_by_limit"] = int(o.n_excluded.sum())
    summ["recordings_with_exclusions"] = int((o.n_excluded > 0).sum())
    nl = pr[pr.method == "OURS_nolimit"].set_index(["participant", "condition"])
    oo = o.set_index(["participant", "condition"])
    summ["stride_cv_median_with_limit"] = float(oo.stride_cv_pct.median())
    summ["stride_cv_median_without_limit"] = float(nl.stride_cv_pct.median())
    summ["stride_cv_max_with_limit"] = float(oo.stride_cv_pct.max())
    summ["stride_cv_max_without_limit"] = float(nl.stride_cv_pct.max())
    summ["max_raw_stride_s"] = float(cli.groupby(["participant", "condition"]).t_hs_s.apply(
        lambda x: np.diff(np.sort(x.to_numpy())).max()).max())
    summ["cli_vs_rederived_stride_mean_maxdiff_s"] = float(np.nanmax(np.abs(oo.cli_stride_mean_s - oo.stride_mean_s)))
    (out / "summary.json").write_text(json.dumps(summ, indent=1))

    # Noise robustness on real data
    nz = []
    for (sd, m), v in sorted(noise_acc.items()):
        e = np.array(v["err"])
        r = event_row(m, "HS", e, v["nr"], v["nd"])
        cvd = np.array(v["cv_d"])
        nz.append({"noise_sd_N_per_sensor": sd, **r, "stride_cv_diff_median": np.nanmedian(cvd),
                   "stride_cv_absdiff_median": np.nanmedian(np.abs(cvd))})
    pd.DataFrame(nz).to_csv(out / "table_noise_real.csv", index=False, float_format="%.4g")

    # Synthetic ground truth (known events): OURS vs naive baselines, 20 walks per noise level
    syn = []
    for sd in noise_levels:
        acc = {}
        for seed in range(20):
            t, F, hs, to = tga.synth_walk(noise=sd, seed=100 + seed, pauses=[(30.0, 4.0)])
            F = np.clip(F, 0, None)
            dets = {"OURS": ours_events(t, F), "OURS_v1": ours_events(t, F, "v1"), "B20": naive_events(t, F.sum(1), 20.0),
                    "B5": naive_events(t, F.sum(1), 0.05 * np.percentile(F.sum(1), 95))}
            for m, (dh, dt) in dets.items():
                for k, (r, d) in enumerate(((hs, dh), (to, dt))):
                    e, nr, nd = match(r, d)
                    c = acc.setdefault((m, "HS TO".split()[k]), [[], 0, 0])
                    c[0].extend(e)
                    c[1] += nr
                    c[2] += nd
        for (m, k), v in sorted(acc.items()):
            syn.append({"noise_sd_N_per_sensor": sd, **event_row(m, k, np.array(v[0]), v[1], v[2])})
    pd.DataFrame(syn).to_csv(out / "table_synthetic_truth.csv", index=False, float_format="%.4g")
    print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main()
