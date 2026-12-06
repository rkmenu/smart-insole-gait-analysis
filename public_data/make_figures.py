#!/usr/bin/env python3
"""Figures for the software paper, drawn only from validate_gaitpdb.py output and the raw data.

    python -I make_figures.py RAW_DIR VAL_DIR SUBJECTS_CSV FIG_DIR
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src"))
sys.path.insert(0, str(HERE.parent / "tests"))
sys.path.insert(0, str(HERE))
import validate_gaitpdb as v  # noqa: E402

C = {"OURS": "#257de0", "OURS_v1": "#f47230", "B20": "#00b894", "B5": "#f2a600", "REF": "#191919"}
LAB = {"OURS": "This software (v2 detector)", "OURS_v1": "This software (v1 detector)",
       "B20": "Baseline: fixed 20 N", "B5": "Baseline: 5 % of P95", "REF": "Reference (8-sensor total)"}
MK = {"OURS": "o", "OURS_v1": "s", "B20": "^", "B5": "D"}
plt.rcParams.update({"font.size": 8.5, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#666666", "axes.labelcolor": "#191919", "xtick.color": "#666666",
                     "ytick.color": "#666666", "lines.linewidth": 2, "legend.frameon": False})


def grid(ax):
    ax.grid(color="#e6e6e6", lw=0.6)
    ax.set_axisbelow(True)


def main():
    raw, val, subj_csv, out = (Path(p) for p in sys.argv[1:5])
    out.mkdir(parents=True, exist_ok=True)
    subj = pd.read_csv(subj_csv).set_index("participant")

    # Fig 2: example segment
    pid = "P01"
    t, F5, tot8 = v.load_raw(raw / f"{subj.loc[pid, 'source_id']}_01.txt")
    hs, to = v.ours_events(t, F5)
    rhs, rto = v.ref_events(t, tot8)
    lo, hi = 30.0, 36.0
    m = (t >= lo) & (t <= hi)
    fig, axs = plt.subplots(2, 1, figsize=(7.0, 4.2), sharex=True, gridspec_kw={"height_ratios": [1.3, 1]})
    names = ["S1 heel", "S2 lateral midfoot", "S3 5th MT", "S4 1st MT", "S5 hallux"]
    cols = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"]
    for i in range(5):
        axs[0].plot(t[m], F5[m, i], color=cols[i], lw=1.4, label=names[i])
    axs[0].set_ylabel("Vertical force (N)")
    axs[0].legend(ncol=3, fontsize=7, loc="upper left", bbox_to_anchor=(0, 1.22))
    axs[1].plot(t[m], tot8[m], color="#999999", lw=1.2, label="Dataset total (8 sensors)")
    axs[1].plot(t[m], F5[m].sum(1), color="#191919", lw=1.6, label="5-sensor load index")
    for h, o in zip(hs, to):
        if lo <= h <= hi:
            for ax in axs:
                ax.axvspan(h, min(o, hi), color="#257de0", alpha=0.10, lw=0)
    for x in rhs[(rhs >= lo) & (rhs <= hi)]:
        axs[1].axvline(x, color="#f47230", lw=1, ls="--")
    axs[1].plot([], [], color="#f47230", lw=1, ls="--", label="Reference heel strike")
    axs[1].fill_between([], [], color="#257de0", alpha=0.10, label="Stance detected by this software")
    axs[1].set_ylabel("Load (N)")
    axs[1].set_xlabel("Time (s)")
    axs[1].legend(fontsize=7, loc="upper right", ncol=2, bbox_to_anchor=(1, 1.28))
    for ax in axs:
        grid(ax)
    fig.tight_layout()
    fig.savefig(out / "fig1_example.png", dpi=600)
    fig.savefig(out / "fig1_example.pdf")              # vector copy for the journal
    plt.close(fig)

    # Fig 3: noise robustness, real data (vs reference) and synthetic (vs known events)
    nz = pd.read_csv(val / "table_noise_real.csv")
    sy = pd.read_csv(val / "table_synthetic_truth.csv")
    sy = sy[sy.event == "HS"]
    fig, axs = plt.subplots(1, 3, figsize=(7.4, 2.7))
    for meth in ["OURS", "OURS_v1", "B20", "B5"]:
        a = nz[nz.method == meth]
        axs[0].plot(a.noise_sd_N_per_sensor, a.F1, color=C[meth], marker=MK[meth], ms=5, label=LAB[meth])
        axs[1].plot(a.noise_sd_N_per_sensor, a.stride_cv_absdiff_median, color=C[meth], marker=MK[meth], ms=5)
        b = sy[sy.method == meth]
        axs[2].plot(b.noise_sd_N_per_sensor, b.F1, color=C[meth], marker=MK[meth], ms=5)
    axs[0].set_title("A  Public data: heel strikes", fontsize=8.5, loc="left")
    axs[1].set_title("B  Public data: stride CV", fontsize=8.5, loc="left")
    axs[2].set_title("C  Synthetic: heel strikes", fontsize=8.5, loc="left")
    axs[0].set_ylabel("F1 score")
    axs[2].set_ylabel("F1 score")
    axs[1].set_ylabel("Median |CV - CV_ref| (% points)")
    axs[1].set_yscale("symlog", linthresh=1)
    for ax in axs:
        ax.set_xlabel("Added noise SD per sensor (N)")
        grid(ax)
    axs[0].set_ylim(0, 1.03)
    axs[2].set_ylim(0, 1.03)
    fig.legend(*axs[0].get_legend_handles_labels(), loc="lower center", ncol=4, fontsize=7.5)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(out / "fig3_noise.png", dpi=600)
    fig.savefig(out / "fig3_noise.pdf")              # vector copy for the journal
    plt.close(fig)

    # Fig 4: stride CV per recording vs reference, with and without the stride limit
    pr = pd.read_csv(val / "per_recording.csv")
    w = pr.pivot_table(index=["participant", "condition"], columns="method", values="stride_cv_pct")
    fig, axs = plt.subplots(1, 3, figsize=(7.4, 2.6))
    for ax, meth, title in ((axs[0], "OURS", "A  This software (stride limit on)"),
                            (axs[1], "OURS_nolimit", "B  Same events, no stride limit"),
                            (axs[2], "B20", "C  Baseline: fixed 20 N")):
        ax.scatter(w["REF"], w[meth], s=10, color=C.get(meth, "#257de0"), alpha=0.7, lw=0)
        ax.plot([1, 400], [1, 400], color="#999999", lw=1)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlim(1, 400)
        ax.set_ylim(1, 400)
        ax.set_xlabel("Reference stride CV (%)")
        ax.set_title(title, fontsize=8.5, loc="left")
        grid(ax)
    axs[0].set_ylabel("Stride CV (%)")
    fig.tight_layout()
    fig.savefig(out / "fig2_stride_cv.png", dpi=600)
    fig.savefig(out / "fig2_stride_cv.pdf")              # vector copy for the journal
    plt.close(fig)

    # Fig 5: stride-time CV and swing-time CV by study, group and condition (this software)
    o = pr[pr.method == "OURS"]
    cells = [("Ga", "normal"), ("Ga", "dualtask"), ("Ju", "normal"), ("Si", "normal")]
    fig, axs = plt.subplots(1, 2, figsize=(7.4, 2.8))
    for ax, col, yl in ((axs[0], "stride_cv_pct", "Stride time CV (%)"), (axs[1], "swing_cv_pct", "Swing time CV (%)")):
        pos, data, colors, ticks = [], [], [], []
        for k, (study, cond) in enumerate(cells):
            for j, grp in enumerate(["Co", "Pt"]):
                x = o[(o.study == study) & (o.condition == cond) & (o.group == grp)][col].dropna()
                pos.append(3 * k + j)
                data.append(x.to_numpy())
                colors.append("#999999" if grp == "Co" else "#257de0")
            ticks.append((3 * k + 0.5, f"{study}\n{'dual task' if cond == 'dualtask' else 'usual'}"))
        bp = ax.boxplot(data, positions=pos, widths=0.7, patch_artist=True, showfliers=True,
                        medianprops={"color": "#191919", "lw": 1.5}, flierprops={"ms": 3})
        for patch, c in zip(bp["boxes"], colors):
            patch.set_facecolor(c)
            patch.set_alpha(0.5)
            patch.set_edgecolor(c)
        for i, d in enumerate(data):
            ax.text(pos[i], 0.3, f"n={len(d)}", ha="center", fontsize=6.5, color="#666666")
        ax.set_xticks([p for p, _ in ticks], [s for _, s in ticks])
        ax.set_ylabel(yl)
        ax.set_ylim(0, None)
        grid(ax)
    from matplotlib.patches import Patch
    axs[1].legend(handles=[Patch(facecolor="#999999", alpha=0.5, label="Controls"),
                           Patch(facecolor="#257de0", alpha=0.5, label="Parkinson's disease")],
                  fontsize=7.5, loc="upper right")
    fig.tight_layout()
    fig.savefig(out / "fig4_groups.png", dpi=600)
    fig.savefig(out / "fig4_groups.pdf")              # vector copy for the journal
    plt.close(fig)
    print("figures in", out)


if __name__ == "__main__":
    main()
