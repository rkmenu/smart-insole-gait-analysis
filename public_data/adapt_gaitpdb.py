#!/usr/bin/env python3
"""Convert PhysioNet "Gait in Parkinson's Disease" (gaitpdb 1.0.0) files to Smart Insole viewer CSVs.

    python -I adapt_gaitpdb.py SRC_DIR OUT_DIR [--walks 01,10] [--studies Ga,Ju,Si]

SRC_DIR holds the downloaded GaCo01_01.txt ... files and demographics.txt.
OUT_DIR gets  P01_normal.csv, P01_dualtask.csv ...  plus
  calibration_identity.json   use with gait_analysis.py --calib
  subjects.csv                P-code -> original ID, study, group (Co/Pt), age, sex, walking speed

What the conversion does (RIGHT foot only; gait_analysis.py assumes a right insole):
  gaitpdb right-foot sensor (X,Y)        -> our sensor
  R1 heel (500,-800)                     -> S1 heel
  R2 (700,-400) + R4 (700,0) lateral mid -> S2 lateral midfoot
  R6 (700,400) lateral forefoot          -> S3 5th metatarsal
  R7 (300,400) medial forefoot           -> S4 1st metatarsal
  R8 (500,800) toe                       -> S5 hallux
  R3, R5 (medial midfoot / arch)         -> dropped; their share of load is reported in subjects.csv
Force (N) is written as a field along z only, with an identity calibration (|dB| = F, K = identity),
so vertical force passes through unchanged and every shear channel is exactly zero.
The data are VERTICAL FORCE ONLY. No shear, no magnetometer, not our insole.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

MAP = {"S1": [1], "S2": [2, 4], "S3": [6], "S4": [7], "S5": [8]}   # right-foot sensor numbers
DROPPED = [3, 5]
WALK_COND = {"01": "normal", "10": "dualtask"}


def right_col(n):          # column index of right-foot sensor n (1-based sensors, col 0 = time)
    return 8 + n


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("src")
    ap.add_argument("out")
    ap.add_argument("--walks", default="01,10")
    ap.add_argument("--studies", default="Ga,Ju,Si")
    a = ap.parse_args()
    src, out = Path(a.src), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    walks = a.walks.split(",")
    studies = a.studies.split(",")

    lines = [ln.rstrip("\n").split("\t") for ln in (src / "demographics.txt").read_text().splitlines() if ln.strip()]
    hdr = [h for h in lines[0] if h]
    demo = pd.DataFrame([ln[:len(hdr)] for ln in lines[1:] if ln and ln[0]], columns=hdr).set_index("ID")
    demo = demo.apply(pd.to_numeric, errors="coerce")
    ids = sorted({f.stem.split("_")[0] for f in src.glob("*_*.txt") if f.stem[:2] in studies})
    rows = []
    for k, sid in enumerate(ids, 1):
        pid = f"P{k:02d}"
        info = {"participant": pid, "source_id": sid, "study": sid[:2], "group": sid[2:4]}
        if sid in demo.index:
            d = demo.loc[sid]
            info.update(sex={1: "M", 2: "F"}.get(d.get("Gender"), ""), age=d.get("Age"),
                        weight_kg=d.get("Weight"), speed_01_mps=d.get("Speed_01"), speed_10_mps=d.get("Speed_10"))
        for w in walks:
            f = src / f"{sid}_{w}.txt"
            if not f.exists():
                continue
            x = np.loadtxt(f)
            if x.ndim != 2 or x.shape[1] != 19:
                print("skip (unexpected shape)", f.name, x.shape)
                continue
            t = x[:, 0]
            F = np.column_stack([x[:, [right_col(n) for n in MAP[s]]].sum(axis=1) for s in MAP])
            F = np.clip(F, 0, None)
            tot = x[:, [right_col(n) for n in range(1, 9)]].sum()
            info[f"dropped_share_pct_{w}"] = round(100 * x[:, [right_col(n) for n in DROPPED]].sum() / tot, 1) if tot > 0 else np.nan
            info[f"duration_s_{w}"] = round(t[-1] - t[0], 1)
            cond = WALK_COND.get(w, f"walk{w}")
            with open(out / f"{pid}_{cond}.csv", "w") as fh:
                fh.write(f"# converted from PhysioNet gaitpdb {f.name} (right foot, vertical force only, NOT insole data)\n")
                fh.write("# baseline_mT," + ",".join(["0"] * 15) + "\n")
                fh.write("t_ms,counter," + ",".join(f"{s}_{ax}_mT" for s in MAP for ax in "xyz") + "\n")
                for i in range(len(t)):
                    vals = ",".join(f"0,0,{v:.2f}" for v in F[i])
                    fh.write(f"{int(round(t[i] * 1000))},{i % 65536},{vals}\n")
        rows.append(info)
    pd.DataFrame(rows).to_csv(out / "subjects.csv", index=False)
    calib = {"normal": {s: {"a": 1.0, "b": 0.0} for s in MAP},
             "shear": {s: {"K": [[1.0, 0.0], [0.0, 1.0]]} for s in MAP},
             "note": "identity calibration for converted public force data; not a real insole calibration"}
    (out / "calibration_identity.json").write_text(json.dumps(calib, indent=1))
    print(f"converted {len(rows)} subjects to {out}")


if __name__ == "__main__":
    main()
