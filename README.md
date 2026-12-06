# smart-insole-gait-analysis

A general tool for gait events, stride / stance / swing times, their variability (CV) and per-step load
features from in-shoe force signals. Written for a five-point instrumented insole (heel, lateral midfoot,
5th and 1st metatarsal heads, hallux); any in-shoe vertical-force recording can be used. Validated on a public
PhysioNet gait dataset of healthy adults and people with Parkinson's disease ("Gait in Parkinson's Disease").
It is research software, not a clinical or diagnostic tool.

Version 1.2.0 (adds an optional outlier-stride filter and a head-to-head comparison with PIN2GPI). The previous
release, 1.1.0, is archived on Zenodo: [doi:10.5281/zenodo.24883892](https://doi.org/10.5281/zenodo.24883892). License: MIT. Python 3, depends on NumPy, pandas, Matplotlib (SciPy for the validation script).

## Repository layout

`src/gait_analysis.py` the software (one command-line program); `tests/` unit and end-to-end tests on synthetic
walks; `public_data/` conversion, validation, figure and comparison scripts for the public dataset, with our results;
`LICENSE.txt` MIT licence; `CITATION.cff` citation metadata.

## Install and test

```
pip install -r requirements.txt
python -m pytest -q tests            # or: python tests/test_gait_analysis.py   (12 tests)
```

## Use

```
python src/gait_analysis.py DATA_DIR --calib calibration.json -o OUT_DIR [--detector v2|v1] [--outlier-mad K] [--events-dir REF_DIR]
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
Optional (`--outlier-mad K`, off by default): strides outside median +/- K x 1.4826 x MAD of the recording are
also removed, for example turns or speed changes in corridor walks; `steps_features.csv` then has a
`stride_outlier` column and `participant_summary.csv` a `n_strides_outlier` count. On the public data below,
K = 3 removes 7.5 % of valid strides.

## Reproduce the validation on public data

Data: PhysioNet "Gait in Parkinson's Disease" 1.0.0, doi:10.13026/C24H3N, Open Data Commons Attribution
License 1.0 (not redistributed here; download it from PhysioNet).

```
aws s3 sync --no-sign-request s3://physionet-open/gaitpdb/1.0.0/ RAW --exclude "*" --include "*_01.txt" --include "*_10.txt" --include "demographics.txt"
python public_data/adapt_gaitpdb.py RAW CONV
python src/gait_analysis.py CONV --calib CONV/calibration_identity.json -o GAIT
python public_data/validate_gaitpdb.py RAW GAIT CONV/subjects.csv VAL
python public_data/make_figures.py RAW VAL CONV/subjects.csv FIGS
python public_data/outlier_sensitivity.py GAIT/steps_features.csv CONV/subjects.csv VAL   # optional sensitivity check
python public_data/compare_pin2gpi.py RAW GAIT CONV/subjects.csv P2G                       # optional head-to-head
```

About one minute after download. The results of our run are in `public_data/gaitpdb_validation/`
(192 recordings, 165 participants, 19,047 stance phases). The dataset has vertical force only, so shear
features are zero there, and its eight sensors per foot are reduced to the insole's five positions.

### Head-to-head with PIN2GPI

`public_data/pin2gpi_port.py` re-implements, in Python, the steps of PIN2GPI (Ghislieri et al. 2025,
J NeuroEng Rehabil 22:161, doi:10.1186/s12984-025-01683-z; MATLAB code at github.com/Biolab-PoliTO/PIN2GPI)
from its published description and code, for comparison only. No PIN2GPI code is copied (its repository has
no licence file). `compare_pin2gpi.py` runs both tools on the same recordings against the same reference;
results are in `public_data/pin2gpi_comparison/`. PIN2GPI marks events at the steepest loading and unloading,
a different definition from a force threshold, so part of its timing offset is by design.

## Cite

See `CITATION.cff`. Version 1.1.0 can be cited as: Ra J. smart-insole-gait-analysis: gait events and stride variability from in-shoe vertical force sensors, version 1.1.0. Zenodo; 2026. https://doi.org/10.5281/zenodo.24883892. A paper describing the software and its validation is in preparation.
