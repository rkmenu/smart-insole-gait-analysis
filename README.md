# smart-insole-gait-analysis

A general tool for gait events, stride / stance / swing times, their variability (CV) and per-step load
features from in-shoe force signals. Written for a five-point instrumented insole (heel, lateral midfoot,
5th and 1st metatarsal heads, hallux); any in-shoe vertical-force recording can be used. Validated on a public
PhysioNet gait dataset of healthy adults and people with Parkinson's disease ("Gait in Parkinson's Disease").
It is research software, not a clinical or diagnostic tool.

Version 1.1.0, archived on Zenodo: [doi:10.5281/zenodo.24883892](https://doi.org/10.5281/zenodo.24883892). License: MIT. Python 3, depends on NumPy, pandas, Matplotlib (SciPy for the validation script).

## Install and test

```
pip install -r requirements.txt
python test_gait_analysis.py        # or: python -m pytest -q test_gait_analysis.py   (10 tests)
```

## Use

```
python gait_analysis.py DATA_DIR --calib calibration.json -o OUT_DIR [--detector v2|v1] [--events-dir REF_DIR]
```

`DATA_DIR` holds one CSV per recording, named `<participant>_<condition>.csv` (for example `P01_normal.csv`,
`P01_retest.csv`, `P01_stand.csv`). Each file has optional `#` comment lines, an optional
`# baseline_mT,<15 values>` line, then a header `t_ms,counter,S1_x_mT,S1_y_mT,S1_z_mT,...,S5_z_mT`.

`calibration.json` converts each sensor's field change to force:

```
{"normal": {"S1": {"a": 1.0, "b": 0.0}, ...},          # vertical force F = a|dB| + b|dB|^2
 "shear":  {"S1": {"K": [[1, 0], [0, 1]]}, ...}}        # shear (ml, ap) = dB_xy @ K
```

For data that are already force in newtons, write the force as the z field and use an identity calibration
(as `public_data/adapt_gaitpdb.py` does).

Outputs in `OUT_DIR`: `steps_features.csv` (one row per stance phase), `participant_summary.csv` (means, stride /
stance / swing CV, valid and excluded stride counts), `samples_labelled/` (per-sample forces and gait phase),
`reliability.csv` (ICC(3,1) normal vs retest), `sync_stamps.csv`, `standing_sway.csv`, `event_validity.csv`
(when reference events are given) and figures.

Main rules: 30 ms moving average of the summed load; hysteresis thresholds set from the recording's noise
floor (detector v2; v1 = fixed 8 % / 4 % of the 95th percentile); contacts and gaps shorter than 80 ms removed;
stance 0.25-2.0 s; strides longer than min(2.5 s, 1.5 x median) excluded from means and CVs.

## Reproduce the validation on public data

Data: PhysioNet "Gait in Parkinson's Disease" 1.0.0, doi:10.13026/C24H3N, Open Data Commons Attribution
License 1.0 (not redistributed here; download it from PhysioNet).

```
aws s3 sync --no-sign-request s3://physionet-open/gaitpdb/1.0.0/ RAW --exclude "*" --include "*_01.txt" --include "*_10.txt" --include "demographics.txt"
python public_data/adapt_gaitpdb.py RAW CONV
python gait_analysis.py CONV --calib CONV/calibration_identity.json -o GAIT
python public_data/validate_gaitpdb.py RAW GAIT CONV/subjects.csv VAL
python public_data/make_figures.py RAW VAL CONV/subjects.csv FIGS
python public_data/outlier_sensitivity.py GAIT/steps_features.csv CONV/subjects.csv VAL   # optional sensitivity check
```

About one minute after download. The results of our run are in `public_data/gaitpdb_validation/`
(192 recordings, 165 participants, 19,047 stance phases). The dataset has vertical force only, so shear
features are zero there, and its eight sensors per foot are reduced to the insole's five positions.

## Cite

See `CITATION.cff`. Cite version 1.1.0 as: Ra J. smart-insole-gait-analysis: gait events and stride variability from in-shoe vertical force sensors, version 1.1.0. Zenodo; 2026. https://doi.org/10.5281/zenodo.24883892. A paper describing the software and its validation is in preparation.
