#!/usr/bin/env python3
"""insole: from recorded CSV files to one readable report.

    insole demo   [FOLDER]                          write synthetic example recordings to try the tool
    insole report FILES_OR_FOLDERS [--calib calibration.json] [-o OUT_DIR] [--open]
    insole start  [FILES_OR_FOLDERS]                what the double-click starters run: a report on the folder
                                                    "recordings", or on the example if that folder is empty

`report` takes the CSV files the dashboard saves, under any file name, checks each one (lost samples, sensors
without signal, saturation, baseline, enough steps), runs gait_analysis on them with the insole's own sample
clock, and writes OUT_DIR/report.html (one self-contained file) and OUT_DIR/data/ (all result tables).

Files named <participant>_<condition>.csv (P01_normal.csv, P01_stand.csv) keep that participant and condition.
Other files are analysed as separate walking recordings; data/file_map.csv lists the code each one received.
Without --calib the load is the field change in mT, not newtons. Timing results do not need a calibration.

Research software, not a clinical or diagnostic tool.
"""
import argparse
import base64
import contextlib
import html
import io
import json
import re
import shutil
import sys
import tempfile
import warnings
import webbrowser
from pathlib import Path

import numpy as np
import pandas as pd

import gait_analysis as ga               # sets the matplotlib backend
import insole_format as fmt
import matplotlib.pyplot as plt

NAMES = {"S1": "heel", "S2": "lateral midfoot", "S3": "5th metatarsal", "S4": "1st metatarsal", "S5": "hallux"}
NAMED = re.compile(r"(P\d+)_([A-Za-z]+)$")
SAT_MT = 98.0                # within 2 % of the +-100 mT range, as the firmware's SAT flag
MIN_SECONDS = 5.0
LOST_CHECK_PCT = 1.0         # screening limits: chosen for this report, not validated scores
SENSOR_OFF_CHECK = 0.001
SENSOR_OFF_BAD = 0.05
SWING_FLOOR_CHECK = 0.30
IDENTITY = {"normal": {s: {"a": 1.0, "b": 0.0} for s in ga.SENSORS},
            "shear": {s: {"K": [[1.0, 0.0], [0.0, 1.0]]} for s in ga.SENSORS}}
RANK = {"bad": 0, "check": 1, "info": 2}
VERDICT = {"bad": "Do not use", "check": "Check first", "good": "Good"}


# ------------------------------------------------------------------ reading and checking
def clean_copy(src, dst):
    """Copy one recording, leaving out broken rows (a row cut short by a crash). Returns (rows, dropped)."""
    lines = Path(src).read_text(encoding="utf-8-sig", errors="replace").splitlines()
    out, header, dropped, rows = [], None, 0, 0
    for ln in lines:
        if not ln.strip():
            continue
        if ln.startswith("#"):
            out.append(ln.rstrip(","))            # Excel pads comment lines with commas
            continue
        f = [v.strip() for v in ln.split(",")]
        if header is None:
            header = f
            missing = [c for c in ["t_ms"] + fmt.COLUMNS if c not in header]
            if missing:
                raise ValueError("not an insole recording (missing column " + ", ".join(missing[:3]) + ")")
            need = [header.index(c) for c in ["t_ms"] + (["counter"] if "counter" in header else []) + fmt.COLUMNS]
            out.append(",".join(header))
            continue
        try:
            ok = len(f) == len(header) and all(np.isfinite(float(f[i])) for i in need)
        except ValueError:
            ok = False
        if ok:
            out.append(",".join(f))
            rows += 1
        else:
            dropped += 1
    if header is None or rows == 0:
        raise ValueError("no samples in the file")
    Path(dst).write_text("\n".join(out) + "\n", encoding="utf-8")
    return rows, dropped


def check_signal(rec):
    """Problems visible in the raw recording: list of (level, text)."""
    p = []
    B, base = rec["B"], rec["baseline"]
    zero = np.all(B == 0, axis=2)
    if base is None:
        p.append(("check", "The file has no baseline line, so its first samples were used as zero load. "
                           "That is only right if the foot was off the insole at the start."))
    elif not base.any() and np.median(np.abs(B[:, :, 2])) > 5:
        p.append(("bad", "The baseline is zero although the magnets are clearly there. "
                         "Press Calibrate with the foot off, then record again."))
    for i, s in enumerate(ga.SENSORS):
        name = f"{s} ({NAMES[s]})"
        off = zero[:, i].mean()
        if off == 1:
            p.append(("bad", f"{name} gave no signal in the whole recording. Its load counts as 0."))
            continue
        if base is not None and base[i].any() and off > SENSOR_OFF_CHECK:
            p.append(("bad" if off > SENSOR_OFF_BAD else "check",
                      f"{name} dropped out for {100 * off:.1f} % of the recording. Its load counts as 0 there."))
        if base is not None and base.any() and not base[i].any():
            p.append(("bad", f"{name} has no baseline (it was probably off during calibration). "
                             "Its load is wrong. Calibrate again with the foot off."))
        n_sat = int((np.abs(B[:, i]) >= SAT_MT).any(axis=1).sum())
        if n_sat:
            p.append(("check", f"{name} reached the end of its range in {n_sat} samples. "
                               "Peaks there are cut off; the magnet is too close or too strong."))
    return p


def check_walk(row, quality, load, stamps=("", "")):
    p = []
    ends = [w for w, x in zip(("start", "end"), stamps) if x]
    if ends:
        p.append(("info", f"Three sync stamps were found at the {' and the '.join(ends)}. "
                          "Steps before the first set and after the last set are not counted."))
    if quality["lost_pct"] > LOST_CHECK_PCT:
        p.append(("check", f"{quality['lost_pct']:.1f} % of samples were lost on the way to the laptop "
                           f"(longest gap {quality['max_gap_ms']:.0f} ms). Keep the laptop closer."))
    if quality["restarts"]:
        p.append(("check", f"The sample counter jumped {int(quality['restarts'])} time(s): the insole restarted, "
                           "or more than 10 s was lost."))
    if quality["steps_dropped_long_gap"]:
        p.append(("info", f"{int(quality['steps_dropped_long_gap'])} step(s) left out because they overlap a data gap."))
    lo, hi = np.percentile(load, [5, 95])
    if hi > 0 and lo / hi > SWING_FLOOR_CHECK:
        p.append(("check", "The load does not fall back near zero between steps. The baseline is probably old: "
                           "calibrate with the foot off."))
    if row is None or row["n_steps"] < 3:
        p.append(("bad", "Fewer than 3 steps were found, so there are no gait results."))
    elif row["quality"] == "low":
        p.append(("check", f"Only {int(row['n_strides'])} usable strides ({int(row['n_strides_excluded'])} excluded). "
                           "Stride variability needs at least 30."))
    return p


# ------------------------------------------------------------------ figures
INK, MUTE, GRID, BLUE = "#191919", "#666666", "#e4e4e4", "#257de0"


def _png(fig):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=150)
    plt.close(fig)
    return base64.b64encode(buf.getvalue()).decode()


def _bare(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(GRID)
    ax.tick_params(colors=MUTE, labelsize=8, length=0)


def load_figure(smp, unit):
    """Load at each site over about 8 s from the middle of the recording; grey = foot on the ground."""
    t = smp["t_s"].to_numpy()
    contact = (smp["phase"] != "swing").to_numpy() if "phase" in smp else np.zeros(t.size, bool)
    mid = 0.5 * (t[0] + t[-1])
    m = (t >= mid - 4) & (t <= mid + 4)
    F = np.column_stack([smp[f"{s}_Fn_N"] for s in ga.SENSORS])
    top = max(F[m].max() * 1.08, 1e-6)
    fig, axs = plt.subplots(5, 1, figsize=(8, 4.6), sharex=True, sharey=True)
    for i, (ax, s) in enumerate(zip(axs, ga.SENSORS)):
        ax.fill_between(t[m], 0, top, where=contact[m], color="#f0f0f0", lw=0, step="mid")
        ax.plot(t[m], F[m, i], color=BLUE, lw=1.5)
        ax.set_ylim(0, top)
        ax.set_xlim(t[m][0], t[m][-1])
        ax.set_ylabel(f"{s}\n{NAMES[s]}", rotation=0, ha="right", va="center", fontsize=8, color=INK)
        ax.yaxis.set_major_locator(plt.MaxNLocator(2))
        _bare(ax)
    axs[-1].set_xlabel("Time (s)", fontsize=8, color=MUTE)
    axs[0].set_title(f"Load at each sensor ({unit})", fontsize=9, color=INK, loc="left")
    fig.tight_layout(h_pad=0.4)
    return _png(fig)


def stride_figure(steps):
    s = steps.dropna(subset=["stride_s"])
    if len(s) < 3:
        return None
    fig, ax = plt.subplots(figsize=(8, 1.9))
    ax.plot(s["t_hs_s"], s["stride_s"], "o", ms=4, color=BLUE, mec="white", mew=0.5)
    med = s["stride_s"].median()
    ax.axhline(med, color=MUTE, lw=0.8)
    span = max(0.1, 1.3 * (s["stride_s"] - med).abs().max())
    ax.set_ylim(med - span, med + span)
    ax.set_xlabel("Time (s)", fontsize=8, color=MUTE)
    ax.set_title("Time of each stride (s), line = median", fontsize=9, color=INK, loc="left")
    _bare(ax)
    fig.tight_layout()
    return _png(fig)


# ------------------------------------------------------------------ report
CSS = """
body{margin:0 auto;max-width:980px;padding:28px 20px 60px;font:16px/1.55 system-ui,"Segoe UI","Noto Sans KR",sans-serif;color:#191919;background:#fff}
h1{font-size:28px;line-height:1.2;margin:0 0 4px}h2{font-size:20px;margin:44px 0 6px;padding-top:18px;border-top:1px solid #ddd}
.sub{color:#666;margin:0 0 18px}.banner{background:#fff3d6;border:1px solid #e2b64a;padding:10px 14px;border-radius:6px;margin:14px 0}
.scroll{overflow-x:auto}table{border-collapse:collapse;width:100%;font-size:14px;font-variant-numeric:tabular-nums}
th,td{text-align:right;padding:7px 10px;border-bottom:1px solid #e4e4e4;white-space:nowrap}th{font-weight:500;color:#666}
th:first-child,td:first-child{text-align:left}td.file{white-space:normal;overflow-wrap:anywhere;min-width:130px}
.v{font-weight:600}.v.good{color:#006b12}.v.check{color:#8a5a00}.v.bad{color:#b3261e}
ul{margin:8px 0 14px;padding-left:22px}img{max-width:100%;height:auto;display:block;margin:12px 0}
dl{display:grid;grid-template-columns:repeat(auto-fit,minmax(135px,1fr));gap:14px;margin:14px 0}dt{color:#666;font-size:13px}dd{margin:0;font-size:22px;font-weight:600}
.note{color:#666;font-size:14px}@media print{h2{break-before:page}body{padding:0}}
"""
MARK = {"good": "✓", "check": "!", "bad": "✕"}


def _f(v, dp=2, unit=""):
    return "–" if v is None or not np.isfinite(v) else f"{v:.{dp}f}{unit}"


def _verdict(problems):
    lv = min((RANK[k] for k, _ in problems), default=2)
    return {0: "bad", 1: "check"}.get(lv, "good")


def render(items, unit, calib_name, notes):
    e = html.escape
    n = {k: sum(i["verdict"] == k for i in items) for k in VERDICT}
    h = ["<!DOCTYPE html><html lang='en'><head><meta charset='utf-8'><meta name='viewport' "
         f"content='width=device-width, initial-scale=1'><title>Insole report</title><style>{CSS}</style></head><body>",
         "<h1>Insole recording report</h1>",
         f"<p class='sub'>{len(items)} file(s): {n['good']} good, {n['check']} to check, {n['bad']} not usable. "
         + (f"Forces from {e(calib_name)}." if calib_name else "No calibration given: load is the field change in mT, "
            "not newtons. Timing results are not affected.") + "</p>"]
    if any(i["synthetic"] for i in items):
        h.append("<div class='banner'><b>Synthetic data.</b> Files marked “synthetic” hold invented signals for "
                 "trying the software. They say nothing about a real person or the real insole.</div>")
    h += [f"<div class='banner'>{e(x)}</div>" for x in notes]
    h.append("<div class='scroll'><table><tr><th>File</th><th>Result</th><th>Length</th><th>Steps</th>"
             "<th>Cadence /min</th><th>Stride s</th><th>Stance %</th><th>Stride CV %</th><th>Lost %</th></tr>")
    for i in items:
        r = i["row"] or {}
        g = r.get
        h.append(f"<tr><td class='file'>{e(i['label'])}{' (synthetic)' if i['synthetic'] else ''}</td>"
                 f"<td class='v {i['verdict']}'>{MARK[i['verdict']]} {VERDICT[i['verdict']]}</td>"
                 f"<td>{_f(i.get('seconds'), 0, ' s')}</td><td>{_f(g('n_steps', np.nan), 0)}</td>"
                 f"<td>{_f(g('cadence_steps_per_min', np.nan), 0)}</td><td>{_f(g('stride_s', np.nan))}</td>"
                 f"<td>{_f(100 * g('stance_s', np.nan) / g('stride_s', np.nan), 0)}</td>"
                 f"<td>{_f(g('stride_cv_pct', np.nan), 1)}</td><td>{_f(i.get('lost_pct'), 1)}</td></tr>")
    h.append("</table></div>")
    for i in items:
        r = i["row"]
        h.append(f"<h2>{e(i['label'])} <span class='v {i['verdict']}'>{MARK[i['verdict']]} {VERDICT[i['verdict']]}</span></h2>")
        if i["problems"]:
            h.append("<ul>" + "".join(f"<li>{e(t)}</li>" for _, t in sorted(i["problems"], key=lambda x: RANK[x[0]])) + "</ul>")
        else:
            h.append("<p class='note'>No problems found by the automatic checks.</p>")
        if r:
            kv = [("Cadence, steps/min", _f(r["cadence_steps_per_min"], 0)), ("Stride time", _f(r["stride_s"], 2, " s")),
                  ("Stance time", _f(r["stance_s"], 2, " s")), ("Swing time", _f(r["swing_s"], 2, " s")),
                  ("Stride variability (CV)", _f(r["stride_cv_pct"], 1, " %")),
                  ("Peak summed load", _f(r["v_total_peak_N"], 0, " " + unit))]
            h.append("<dl>" + "".join(f"<div><dt>{k}</dt><dd>{v}</dd></div>" for k, v in kv) + "</dl>")
            if np.isfinite(r["stride_cv_ci95_low"]):
                h.append(f"<p class='note'>95 % interval of the stride CV: {r['stride_cv_ci95_low']:.1f} to "
                         f"{r['stride_cv_ci95_high']:.1f} %.</p>")
            h.append("<div class='scroll'><table><tr><th>Mean peak per step</th>" + "".join(
                f"<th>{s} {NAMES[s]}</th>" for s in ga.SENSORS) + "</tr>")
            for lab, k in (("Vertical", "v"), ("Shear", "s")):
                h.append(f"<tr><td>{lab} ({unit})</td>" + "".join(f"<td>{_f(r[f'{k}_{s}_peak_N'], 1)}</td>" for s in ga.SENSORS) + "</tr>")
            h.append("</table></div>")
        if i.get("sway"):
            w = i["sway"]
            h.append(f"<dl><div><dt>Heel share of load</dt><dd>{_f(w['heel_share_pct'], 0, ' %')}</dd></div>"
                     f"<div><dt>Sway heel–toe, share of insole length</dt><dd>{_f(100 * w['cop_ap_range'], 1, ' %')}</dd></div>"
                     f"<div><dt>Sway side to side, share of insole width</dt><dd>{_f(100 * w['cop_ml_range'], 1, ' %')}</dd></div></dl>")
        for img, alt in i.get("figs", []):
            h.append(f"<img alt='{e(alt)}' src='data:image/png;base64,{img}'>")
        if i.get("figs") and r:
            h.append("<p class='note'>Grey bands: foot on the ground.</p>")
    h.append("<h2>How to read this</h2><p class='note'>Results are for one foot. Cadence assumes both feet step equally. "
             "The summed load of five points is not the total force under the foot. Timing methods were tested on two "
             "public walking datasets from other sensors; this insole itself has not been validated yet. The limits behind "
             "“Good” and “Check first” are screening aids, not clinical scores. This is research software and must not be "
             "used for diagnosis. All tables are in the data folder next to this file.</p></body></html>")
    return "\n".join(h)


def collect(inputs):
    files = []
    for p in map(Path, inputs):
        if p.is_dir():
            files += sorted(f for f in p.iterdir() if f.suffix.lower() == ".csv")
        elif p.exists():
            files.append(p)
        else:
            raise SystemExit(f"Not found: {p}")
    return list(dict.fromkeys(f.resolve() for f in files))


def build_report(inputs, calib_path=None, out=None):
    """Analyse the recordings and write OUT/report.html and OUT/data/. Returns (report path, items)."""
    files = collect(inputs)
    if not files:
        raise SystemExit("No CSV files found. Save a recording from the dashboard first, or run: insole demo")
    first = Path(inputs[0]).resolve()
    out = Path(out) if out else (first if first.is_dir() else first.parent) / "insole_report"
    calib = IDENTITY
    if calib_path:
        try:
            calib = json.loads(Path(calib_path).read_text(encoding="utf-8"))
        except (OSError, ValueError) as ex:
            raise SystemExit(f"Could not read the calibration file {calib_path}: {ex}")
        if not isinstance(calib, dict) or not calib.get("normal"):
            raise SystemExit(f"{calib_path} is not a calibration file (no \"normal\" section)")
    unit = "N" if calib_path else "mT"

    items, used, next_id = [], set(), 901
    with tempfile.TemporaryDirectory() as tmp:
        stage = Path(tmp) / "in"
        stage.mkdir()
        for f in files:
            it = {"label": f.name, "problems": [], "row": None, "synthetic": False}
            items.append(it)
            m = NAMED.match(f.stem)
            key = m.groups() if m else None
            if key is None or key in used:
                while (f"P{next_id}", "normal") in used or any(NAMED.match(g.stem) and g.stem.startswith(f"P{next_id}_") for g in files):
                    next_id += 1
                key = (f"P{next_id}", "normal")
                it["problems"].append(("info", "The file name is not <participant>_<condition>.csv, or that name was already "
                                               f"used, so it is listed as {key[0]} in the data folder."))
            used.add(key)
            staged = stage / f"{key[0]}_{key[1]}.csv"
            try:
                _, dropped = clean_copy(f, staged)
                rec = fmt.read_recording(staged)
                it["seconds"] = float(rec["t_ms"][-1] - rec["t_ms"][0]) / 1000
                if it["seconds"] < MIN_SECONDS:
                    raise ValueError(f"only {it['seconds']:.1f} s long, at least {MIN_SECONDS:.0f} s is needed")
            except (ValueError, OSError) as ex:
                staged.unlink(missing_ok=True)
                it["problems"] = [("bad", f"Skipped: {ex}.")]
                continue
            it["key"] = key
            it["synthetic"] = bool(re.search(r"synthetic|invented|simulat|demo", " ".join(rec["comments"]), re.I))
            if dropped:
                it["problems"].append(("check", f"{dropped} broken row(s) left out."))
            if rec["counter"] is None:
                it["problems"].append(("check", "The file has no sample counter, so lost samples cannot be seen and times "
                                                "come from the laptop clock."))
            it["problems"] += check_signal(rec)

        data = out / "data"
        if (data / "file_map.csv").exists():          # only ever remove a folder this tool made
            shutil.rmtree(data)
        data.mkdir(parents=True, exist_ok=True)
        cal = Path(tmp) / "calibration.json"
        cal.write_text(json.dumps(calib))
        notes = []
        ok = [i for i in items if "key" in i]
        if ok:
            with warnings.catch_warnings(record=True) as caught, contextlib.redirect_stdout(io.StringIO()), \
                    contextlib.redirect_stderr(io.StringIO()):
                warnings.simplefilter("always")
                ga.main([str(stage), "--calib", str(cal), "-o", str(data), "--time-source", "counter"])
            notes = sorted({str(w.message)[0].upper() + str(w.message)[1:] + "." for w in caught
                            if "calibration has no" in str(w.message)})
            _attach(ok, stage, data, calib, unit)
        pd.DataFrame([{"file": i["label"], "participant": i.get("key", ("", ""))[0],
                       "condition": i.get("key", ("", ""))[1], "load_unit": unit} for i in items]
                     ).to_csv(data / "file_map.csv", index=False)
    for i in items:
        i["verdict"] = _verdict(i["problems"])
    path = out / "report.html"
    path.write_text(render(items, unit, Path(calib_path).name if calib_path else None, notes), encoding="utf-8")
    return path, items


def _attach(items, stage, data, calib, unit):
    """Read gait_analysis' result tables back and add rows, checks and figures to each item."""
    def table(name):
        try:
            return pd.read_csv(data / name)
        except (OSError, pd.errors.EmptyDataError):
            return pd.DataFrame(columns=["participant", "condition"])
    summ, qual, sway, steps, sync = (table(n) for n in ("participant_summary.csv", "data_quality.csv", "standing_sway.csv",
                                                        "steps_features.csv", "sync_stamps.csv"))
    pick = lambda df, k: df[(df.participant == k[0]) & (df.condition == k[1])]
    for it in items:
        k = it["key"]
        q = pick(qual, k).iloc[0].to_dict()
        it["lost_pct"] = q["lost_pct"]
        if k[1] == "stand":
            t, dB = ga.load_recording(stage / f"{k[0]}_stand.csv", "counter")
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                Fn, _ = ga.to_forces(dB, calib)
            smp = pd.DataFrame({"t_s": t, **{f"{s}_Fn_N": Fn[:, i] for i, s in enumerate(ga.SENSORS)}})
            it["sway"] = sway[sway.participant == k[0]].iloc[0].to_dict()
            if not np.isfinite(it["sway"]["heel_share_pct"]):
                it["problems"].append(("bad", "No load was found: nobody seems to stand on the insole."))
        else:
            smp = pd.read_csv(data / "samples_labelled" / f"{k[0]}_{k[1]}_labelled.csv")
            row = pick(summ, k)
            it["row"] = row.iloc[0].to_dict() if len(row) else None
            st = pick(sync, k).iloc[0].fillna("")
            it["problems"] += check_walk(it["row"], q, smp[[f"{s}_Fn_N" for s in ga.SENSORS]].sum(axis=1).to_numpy(),
                                         (st["start_stamps_s"], st["end_stamps_s"]))
        it["figs"] = [(load_figure(smp, unit), "Load at each of the five sensors over eight seconds")]
        sf = stride_figure(pick(steps, k)) if it["row"] else None
        if sf:
            it["figs"].append((sf, "Time of each stride through the recording"))


# ------------------------------------------------------------------ synthetic example
DEMO_BASE = np.array([[0.4 * i, -0.3 * i, 12.0 + i] for i in range(5)])
DEMO_CALIB = {"note": "SYNTHETIC example values, not a measured calibration",
              "normal": {s: {"a": 8.0, "b": 0.15, "a_z": 8.0, "b_z": 0.15, "xy_per_z": [0.0, 0.0]} for s in ga.SENSORS},
              "shear": {s: {"K": [[8.0, 0.0], [0.0, 8.0]]} for s in ga.SENSORS}}


def _demo_walk(rng, stride, seconds, bw=650.0):
    t = np.arange(0, seconds, 0.01)
    F, Fs = np.zeros((t.size, 5)), np.zeros((t.size, 5, 2))
    centre, width, share = [.15, .40, .65, .70, .86], [.12, .15, .12, .12, .07], [.30, .10, .18, .25, .18]
    t0 = 2.0
    while t0 + stride < seconds - 1:
        st = stride * 0.62 * rng.normal(1, 0.01)
        m = (t >= t0) & (t < t0 + st)
        p = (t[m] - t0) / st
        for i in range(5):
            f = share[i] * bw * rng.uniform(.94, 1.06) * np.exp(-((p - centre[i]) / width[i]) ** 2) * np.sin(np.pi * p) ** .3
            F[m, i], Fs[m, i, 0], Fs[m, i, 1] = f, 0.03 * f, np.where(p < .35, -.2, .18) * f
        t0 += stride * rng.normal(1, 0.015)
    return t, F, Fs


def write_demo(folder):
    """Synthetic recordings in the dashboard's format, one of them with typical faults."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(3)

    def save(name, t, F, Fs, start=60000, keep=None, off=None):
        a, b = 8.0, 0.15
        B = np.tile(DEMO_BASE, (t.size, 1, 1))
        B[:, :, 2] += (-a + np.sqrt(a * a + 4 * b * F)) / (2 * b)
        B[:, :, :2] += Fs / 8.0
        B += rng.normal(0, 0.02, B.shape)
        if off:
            B[off[1], off[0]] = 0
        keep = np.ones(t.size, bool) if keep is None else keep
        host = np.ceil(t * 1000 / 15) * 15                       # Bluetooth delivers in bursts
        fmt.write_recording(folder / f"{name}.csv", host[keep], ((start + np.arange(t.size)) % 65536)[keep],
                            B.reshape(-1, 15)[keep], DEMO_BASE, "Smart Insole v1 recording, SYNTHETIC example, not real data")
    save("P01_normal", *_demo_walk(rng, 1.12, 60))
    save("P01_fast", *_demo_walk(rng, 0.98, 60))
    t = np.arange(0, 30, 0.01)
    F = np.tile(np.array([.30, .10, .18, .25, .18]) * 520, (t.size, 1))
    F[:, 0] *= 1 + .05 * np.sin(1.9 * t)
    F[:, 3] *= 1 + .05 * np.cos(1.6 * t)
    save("P01_stand", t, F, np.zeros((t.size, 5, 2)))
    t, F, Fs = _demo_walk(rng, 1.20, 60)
    keep = rng.random(t.size) > 0.02
    keep[3000:3030] = False
    save("P02_normal", t, F, Fs, keep=keep, off=(1, slice(4000, 5000)))
    (folder / "calibration_SYNTHETIC.json").write_text(json.dumps(DEMO_CALIB, indent=1))
    return folder


def find_calibration(inputs, home):
    """calibration.json next to the recordings, else in the starter's folder; None if there is none."""
    first = Path(inputs[0])
    for d in (first if first.is_dir() else first.parent, Path(home)):
        if (d / "calibration.json").exists():
            return d / "calibration.json"
    return None


def main(argv=None):
    for s in (sys.stdout, sys.stderr):                    # Korean file names on an English Windows console
        if hasattr(s, "reconfigure"):
            s.reconfigure(errors="replace")
    ap = argparse.ArgumentParser(prog="insole", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("demo", help="write synthetic example recordings")
    d.add_argument("folder", nargs="?", default="insole_demo")
    r = sub.add_parser("report", help="check and analyse recordings, write report.html")
    r.add_argument("inputs", nargs="+", metavar="FILE_OR_FOLDER")
    r.add_argument("--calib", help="calibration.json from the bench analysis; without it load is in mT")
    r.add_argument("-o", "--out", help="output folder (default: insole_report next to the recordings)")
    r.add_argument("--open", action="store_true", help="open the report in the browser")
    s = sub.add_parser("start", help="report on the folder 'recordings', or on the example")
    s.add_argument("inputs", nargs="*", metavar="FILE_OR_FOLDER")
    s.add_argument("--no-open", action="store_true", help="do not open the report in the browser")
    a = ap.parse_args(argv)
    if a.cmd == "start":
        a.out, a.open, a.calib = None, not a.no_open, None
        rec = Path("recordings")
        rec.mkdir(exist_ok=True)
        if not a.inputs and collect([rec]):
            a.inputs = [str(rec)]
        if a.inputs:
            a.calib = find_calibration(a.inputs, ".")
        else:
            print("The folder 'recordings' is empty, so this is the SYNTHETIC example.\n"
                  "Put your own CSV files in 'recordings' and start again.\n")
            demo = write_demo("example_SYNTHETIC")
            a.inputs, a.calib = [str(demo)], demo / "calibration_SYNTHETIC.json"
        print(f"Calibration: {a.calib or 'none found, load is shown in mT'}\n")
    if a.cmd == "demo":
        f = write_demo(a.folder)
        print(f"Synthetic example recordings written to {f}\nNow run:  insole report \"{f}\" "
              f"--calib \"{f / 'calibration_SYNTHETIC.json'}\" --open")
        return 0
    path, items = build_report(a.inputs, a.calib, a.out)
    for i in items:
        print(f"{VERDICT[i['verdict']]:<12} {i['label']}")
        for lv, text in i["problems"]:
            if lv != "info":
                print(f"{'':<12}   - {text}")
    print(f"\nReport: {path}")
    if a.open:
        webbrowser.open(path.resolve().as_uri())
    return 0 if any(i["verdict"] != "bad" for i in items) else 1


if __name__ == "__main__":
    sys.exit(main())
