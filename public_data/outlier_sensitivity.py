"""Sensitivity check: stride/swing CV after removing outlier strides (turns, speed changes).

The source studies of the gaitpdb dataset computed variability "using previously described methods that filter
out outliers, like those caused by turns" (Hausdorff et al. 2007). Their exact rule is not given there. This
script applies one simple robust rule to the software's own output and compares group values with the published
means: a valid stride (stride_ok) is kept when it lies within median +/- K * 1.4826 * MAD of the recording's
valid strides (K = 3 by default); swing times of removed strides are removed too.

Usage: python -I outlier_sensitivity.py STEPS_FEATURES.csv SUBJECTS.csv OUT_DIR [K]
"""
import sys, os
import numpy as np, pandas as pd
from scipy.stats import mannwhitneyu, wilcoxon

steps_path, subj_path, out = sys.argv[1:4]
K = float(sys.argv[4]) if len(sys.argv) > 4 else 3.0
os.makedirs(out, exist_ok=True)
st = pd.read_csv(steps_path)
st = st[st["stride_ok"].astype(str) == "True"].dropna(subset=["stride_s"])
subj = pd.read_csv(subj_path)

def cv(x):
    x = np.asarray(x, float)
    return 100 * x.std(ddof=1) / x.mean() if len(x) > 2 else np.nan

rows = []
for (p, c), g in st.groupby(["participant", "condition"]):
    s = g["stride_s"].to_numpy()
    med = np.median(s); mad = 1.4826 * np.median(np.abs(s - med))
    keep = np.abs(s - med) <= K * mad if mad > 0 else np.ones(len(s), bool)
    rows.append(dict(participant=p, condition=c, n_valid=len(s), n_kept=int(keep.sum()),
                     stride_cv_pct=cv(s), stride_cv_filtered_pct=cv(s[keep]),
                     swing_cv_pct=cv(g["swing_s"].to_numpy()),
                     swing_cv_filtered_pct=cv(g["swing_s"].to_numpy()[keep])))
rec = pd.DataFrame(rows).merge(subj[["participant", "study", "group"]], on="participant")
rec.to_csv(os.path.join(out, "per_recording_outlier_filtered.csv"), index=False)

def summ(x):
    x = pd.Series(x).dropna()
    return f"{x.mean():.2f} +/- {x.std(ddof=1):.2f}", f"{x.median():.2f}", len(x)

res = []
usual = rec[rec.condition == "normal"] if "normal" in set(rec.condition) else rec[rec.condition == rec.condition.unique()[0]]
conds = sorted(rec.condition.unique())
for study in ["Ga", "Ju", "Si"]:
    for m in ["stride_cv_pct", "stride_cv_filtered_pct", "swing_cv_pct", "swing_cv_filtered_pct"]:
        a = usual[(usual.study == study) & (usual.group == "Pt")][m].dropna()
        b = usual[(usual.study == study) & (usual.group == "Co")][m].dropna()
        p = mannwhitneyu(a, b).pvalue
        res.append(dict(comparison=f"{study}: Pt vs Co (usual walk)", measure=m,
                        mean_sd_1=summ(a)[0], median_1=summ(a)[1], n1=len(a),
                        mean_sd_2=summ(b)[0], median_2=summ(b)[1], n2=len(b), p=f"{p:.3g}"))
dual = [c for c in conds if c != usual.condition.iloc[0]]
for grp in ["Pt", "Co"]:
    for m in ["stride_cv_pct", "stride_cv_filtered_pct", "swing_cv_pct", "swing_cv_filtered_pct"]:
        for dc in dual:
            w = rec[(rec.study == "Ga") & (rec.group == grp)].pivot(index="participant", columns="condition", values=m).dropna()
            if dc not in w or len(w) < 3:
                continue
            p = wilcoxon(w[dc], w[usual.condition.iloc[0]]).pvalue
            res.append(dict(comparison=f"Ga {grp}: dual task ({dc}) vs usual (paired)", measure=m,
                            mean_sd_1=summ(w[dc])[0], median_1=summ(w[dc])[1], n1=len(w),
                            mean_sd_2=summ(w[usual.condition.iloc[0]])[0], median_2=summ(w[usual.condition.iloc[0]])[1],
                            n2=len(w), p=f"{p:.3g}"))
r = pd.DataFrame(res)
r.to_csv(os.path.join(out, "table_outlier_sensitivity.csv"), index=False)
kept = rec.n_kept.sum(); tot = rec.n_valid.sum()
with open(os.path.join(out, "outlier_sensitivity_summary.txt"), "w") as f:
    f.write(f"K={K}; strides kept {kept} of {tot} valid ({100*(tot-kept)/tot:.1f} % removed); "
            f"median stride CV all recordings: {rec.stride_cv_pct.median():.2f} % before, "
            f"{rec.stride_cv_filtered_pct.median():.2f} % after\n")
print(open(os.path.join(out, "outlier_sensitivity_summary.txt")).read())
print(r.to_string())
