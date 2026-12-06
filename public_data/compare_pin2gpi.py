#!/usr/bin/env python3
"""Head-to-head on PhysioNet gaitpdb: gait_analysis.py (OURS) vs a Python port of PIN2GPI (pin2gpi_port.py).

    python -I compare_pin2gpi.py RAW_DIR GAIT_RESULTS_DIR SUBJECTS_CSV OUT_DIR

Same recordings, reference (REF), event matching (+/-100 ms), edge rule and agreement statistics as
validate_gaitpdb.py. Right foot only.

Methods
  OURS            gait_analysis.py default (detector v2 + stride limit) on the 5-sensor reduction, as run by the CLI
  OURS+MAD3       OURS with the optional outlier-stride filter (--outlier-mad 3); events are identical to OURS
  P2G-5           PIN2GPI as released (4-level signal, every swing<->stance transition is an event), same 5 inputs:
                  heel = S1 (R1); 5th MT head = S2 (R2+R4), S3 (R6); 1st MT head = S4 (R7), S5 (R8)
  P2G-5+cycle     P2G-5 with the paper's gait-cycle merging rule (a = 0.8, b = 1.2 x median)
  P2G-8, P2G-8+cycle   the same on all 8 dataset sensors mapped by position (heel = R1, R2, R3;
                  5th MT head = R4, R6; 1st MT head = R7, R8; R5 medial midfoot has no cluster, as in PIN2GPI's layout)
  P2G-5+cycle+limit    P2G-5+cycle strides passed through our stride_limit() rule, to separate detector and
                  stride handling
Noise: white noise (SD 0/10/25/50 N per sensor) added to the inputs; REF stays clean.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "src"))
sys.path.insert(0, str(HERE.parent / "tests"))
import gait_analysis as ga  # noqa: E402
import pin2gpi_port as p2g  # noqa: E402
import validate_gaitpdb as vg  # noqa: E402

FS = vg.FS
CL5 = {"heel": [0], "head5": [1, 2], "head1": [3, 4]}
R8 = {"heel": [1, 2, 3], "head5": [4, 6], "head1": [7, 8]}          # dataset right-foot sensor numbers


def load8(path):
    x = np.loadtxt(path)
    cols = sorted({n for v in R8.values() for n in v})
    F8 = np.clip(x[:, [8 + n for n in cols]], 0, None)
    cl = {k: [cols.index(n) for n in v] for k, v in R8.items()}
    return F8, cl


def p2g_events(t, data, cl, cycles):
    ph = p2g.phases(data, cl)
    return p2g.events(ph, FS, t[0], cycles=cycles)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("raw")
    ap.add_argument("gait")
    ap.add_argument("subjects")
    ap.add_argument("out")
    ap.add_argument("--noise", default="0,10,25,50")
    a = ap.parse_args()
    raw, out = Path(a.raw), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    subj = pd.read_csv(a.subjects).set_index("participant")
    cli = pd.read_csv(Path(a.gait) / "steps_features.csv")
    noise_levels = [float(v) for v in a.noise.split(",")]
    rng = np.random.default_rng(2026)

    per_rec, ev_acc, noise_acc, rec_hs = [], {}, {}, []
    for (pid, cond), g in cli.groupby(["participant", "condition"]):
        info = subj.loc[pid]
        f = raw / f"{info.source_id}_{vg.COND[cond]}.txt"
        t, F5, tot8 = vg.load_raw(f)
        F8, cl8 = load8(f)
        R = [vg.window(e, t) for e in vg.ref_events(t, tot8)]
        meth = {"OURS": [vg.window(g.t_hs_s, t), vg.window(g.t_to_s, t)]}
        for name, data, cl in (("P2G-5", F5, CL5), ("P2G-8", F8, cl8)):
            for cyc in (False, True):
                meth[name + ("+cycle" if cyc else "")] = [vg.window(e, t) for e in p2g_events(t, data, cl, cyc)]
        base = {"participant": pid, "condition": cond, "study": info.study, "group": info.group}
        rows = {"REF": vg.gait_measures(*R)}
        for m, (hs, to) in meth.items():
            rows[m] = vg.gait_measures(hs, to, limit=(m == "OURS"))
            for k, (r, d) in enumerate(zip(R, (hs, to))):
                e, nr, nd = vg.match(r, d)
                if k == 0:
                    rec_hs.append({**base, "method": m, "n_ref": nr, "n_det": nd, "matched": len(e),
                                   "recall": len(e) / nr if nr else np.nan,
                                   "precision": len(e) / nd if nd else np.nan})
                acc = ev_acc.setdefault((m, ("HS", "TO")[k]), [[], 0, 0])
                acc[0].extend(e)
                acc[1] += nr
                acc[2] += nd
        rows["P2G-5+cycle+limit"] = vg.gait_measures(*meth["P2G-5+cycle"], limit=True)
        # OURS+MAD3: same events, strides filtered as gait_analysis.py --outlier-mad 3 does
        hs, to = meth["OURS"]
        stride = np.diff(hs)
        lim = ga.stride_limit(stride)
        stride = np.where(stride <= lim, stride, np.nan)
        stride[ga.flag_stride_outliers(stride, 3.0)] = np.nan
        sv = stride[np.isfinite(stride)]
        rows["OURS+MAD3"] = {"n_strides": len(sv),
                             "stride_mean_s": sv.mean() if len(sv) > 2 else np.nan,
                             "stride_cv_pct": 100 * sv.std(ddof=1) / sv.mean() if len(sv) > 2 else np.nan}
        for m, v in rows.items():
            per_rec.append({**base, "method": m, **v})

        for sd in noise_levels:
            n5 = np.clip(F5 + rng.normal(0, sd, F5.shape), 0, None) if sd > 0 else F5
            n8 = np.clip(F8 + rng.normal(0, sd, F8.shape), 0, None) if sd > 0 else F8
            dets = {"OURS": vg.ours_events(t, n5),
                    "P2G-5+cycle": p2g_events(t, n5, CL5, True),
                    "P2G-8+cycle": p2g_events(t, n8, cl8, True)}
            for m, (hs_n, to_n) in dets.items():
                hs_n, to_n = vg.window(hs_n, t), vg.window(to_n, t)
                e, nr, nd = vg.match(R[0], hs_n)
                acc = noise_acc.setdefault((sd, m), {"err": [], "nr": 0, "nd": 0, "cv_d": []})
                acc["err"].extend(e)
                acc["nr"] += nr
                acc["nd"] += nd
                acc["cv_d"].append(vg.gait_measures(hs_n, to_n, limit=(m == "OURS"))["stride_cv_pct"]
                                   - rows["REF"]["stride_cv_pct"])

    pr = pd.DataFrame(per_rec)
    pr.to_csv(out / "per_recording_pin2gpi.csv", index=False, float_format="%.5g")
    pd.DataFrame([vg.event_row(m, k, np.array(v[0]), v[1], v[2]) for (m, k), v in ev_acc.items()]) \
        .to_csv(out / "table_pin2gpi_events.csv", index=False, float_format="%.4g")

    rh = pd.DataFrame(rec_hs)
    rh.to_csv(out / "per_recording_hs_detection.csv", index=False, float_format="%.4g")
    rh.groupby("method").agg(recordings=("recall", "size"), recall_median=("recall", "median"),
                             precision_median=("precision", "median"),
                             n_recall_below_0p9=("recall", lambda x: int((x < 0.9).sum())),
                             n_recall_below_0p5=("recall", lambda x: int((x < 0.5).sum()))) \
        .to_csv(out / "table_pin2gpi_per_recording.csv", float_format="%.4g")
    print(pd.read_csv(out / "table_pin2gpi_per_recording.csv").to_string())
    methods = [m for m in pr.method.unique() if m != "REF"]
    wide = pr.pivot_table(index=["participant", "condition"], columns="method",
                          values=["stride_mean_s", "stride_cv_pct", "stance_pct"])
    agr = []
    for meas in ["stride_mean_s", "stride_cv_pct", "stance_pct"]:
        for m in methods:
            if (meas, m) in wide:
                x, y = wide[(meas, m)].to_numpy(), wide[(meas, "REF")].to_numpy()
                agr.append({"measure": meas, "method": m, **vg.agreement(x, y),
                            "median_abs_diff": np.nanmedian(np.abs(x - y)),
                            "median_value": np.nanmedian(x)})
    pd.DataFrame(agr).to_csv(out / "table_pin2gpi_agreement.csv", index=False, float_format="%.4g")

    nz = []
    for (sd, m), v in sorted(noise_acc.items()):
        r = vg.event_row(m, "HS", np.array(v["err"]), v["nr"], v["nd"])
        cvd = np.array(v["cv_d"])
        nz.append({"noise_sd_N_per_sensor": sd, **r, "stride_cv_diff_median": np.nanmedian(cvd),
                   "stride_cv_absdiff_median": np.nanmedian(np.abs(cvd))})
    pd.DataFrame(nz).to_csv(out / "table_pin2gpi_noise.csv", index=False, float_format="%.4g")
    print(pd.read_csv(out / "table_pin2gpi_events.csv").to_string())
    print(pd.read_csv(out / "table_pin2gpi_agreement.csv")[["measure", "method", "n", "bias", "icc_a1",
                                                              "median_abs_diff", "median_value"]].to_string())
    print(pd.DataFrame(nz)[["noise_sd_N_per_sensor", "method", "recall", "precision", "F1", "MAE_ms",
                            "stride_cv_absdiff_median"]].to_string())


if __name__ == "__main__":
    main()
