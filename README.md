# smart-insole-gait-analysis

A general tool for gait events, stride / stance / swing times, their variability (CV) and per-step load
features from in-shoe force signals. Written for a five-point instrumented insole (heel, lateral midfoot,
5th and 1st metatarsal heads, hallux); any in-shoe vertical-force recording can be used. Validated on two public
PhysioNet datasets: "Gait in Parkinson's Disease" (gaitpdb; 8 force sensors per foot, healthy adults and
Parkinson's disease) and "Gait in Neurodegenerative Disease" (gaitndd; one whole-foot force sensor per foot,
controls, Parkinson's, Huntington's and ALS, against the stride times published by the dataset's authors).
It is research software, not a clinical or diagnostic tool.

Unreleased (1.4.0.dev0): `--time-source counter` takes sample times from the insole firmware's sample counter
instead of the receive time, fills lost samples and reports them in `data_quality.csv`; the recording format is
written down in [docs/DATA_FORMAT.md](docs/DATA_FORMAT.md) with a reference reader `src/insole_format.py`. The
default is unchanged, so 1.3.0 results reproduce exactly (checked on the full gaitpdb run). New command `insole report`
and double-click starters: recordings in, one readable report out (below). A sensor that fails during a recording
(it then streams 0, 0, 0) now reads as no load; before, it read as minus its baseline, a large false force.

Version 1.3.0: detector v3 (local noise floor, follows slow baseline drift) is the default; a 95 % confidence
interval of stride CV and a quality flag per recording; a second validation dataset (gaitndd); `pip install`;
automatic tests on Windows, macOS and Linux; API reference in [docs/API.md](docs/API.md). Version 1.2.0 added an
optional outlier-stride filter and a head-to-head comparison with PIN2GPI. Release 1.1.0 is archived on Zenodo: [doi:10.5281/zenodo.24883892](https://doi.org/10.5281/zenodo.24883892). License: MIT. Python 3, depends on NumPy, pandas, Matplotlib (SciPy for the validation script).

## Quick start for insole recordings

No command line needed. Python 3.9 or newer must be installed ([python.org](https://www.python.org/downloads/);
on Windows tick "Add python.exe to PATH").

1. Download this repository (green **Code** button, *Download ZIP*) and unpack it.
2. Double-click `start_windows.bat` (Windows) or `start_mac_linux.command` (macOS, Linux). The first start installs
   NumPy, pandas and Matplotlib into the folder `.venv` and needs internet. With no recordings yet, it makes a report
   on a **synthetic** example.
3. Put the CSV files saved by the dashboard into the folder `recordings` and start it again, or drag files onto
   `start_windows.bat`. Add the bench analysis' `calibration.json` to the same folder to get newtons; without it
   the load is shown in mT and timing still works.

The report (`insole_report/report.html`, one file, works offline) says for each recording whether it is good, needs a
check, or should not be used, and why: lost samples, a sensor without signal, saturation, an old or missing
baseline, too few strides. Below that are cadence, stride, stance and swing times, stride variability, load per
sensor and plots. All tables are in `insole_report/data/`.

The same from a terminal after `pip install .`:

```
insole demo   my_folder                                   # synthetic example recordings
insole report my_folder --calib calibration.json --open
```

The insole hardware has not been validated yet, so treat its results as development data.

## Repository layout

`src/gait_analysis.py` the software (one command-line program); `src/insole_report.py` the `insole` command
(checks and report); `src/insole_format.py` the recording format reader; `tests/` unit and end-to-end tests on synthetic
walks; `public_data/` conversion, validation, figure and comparison scripts for the public datasets, with our results
(`public_data/first_version/` keeps version 1.0 for the comparison with it);
`docs/API.md` command-line options and functions; `LICENSE.txt` MIT licence; `CITATION.cff` citation metadata;
`pyproject.toml` package metadata; `.github/workflows/tests.yml` automatic tests.

## Install and test

```
pip install ".[test]"                # installs the gait-analysis command; or: pip install -r requirements.txt
python -m pytest -q tests            # 36 tests
```

## Use

```
gait-analysis DATA_DIR --calib calibration.json -o OUT_DIR [--detector v3|v2|v1] [--outlier-mad K] [--events-dir REF_DIR]
              [--time-source host|counter]
# without installing: python src/gait_analysis.py ...
```

`DATA_DIR` holds one CSV per recording, named `<participant>_<condition>.csv` (for example `P01_normal.csv`,
`P01_retest.csv`, `P01_stand.csv`). Each file has optional `#` comment lines, an optional
`# baseline_mT,<15 values>` line, then a header `t_ms,counter,S1_x_mT,S1_y_mT,S1_z_mT,...,S5_z_mT`
(full description: [docs/DATA_FORMAT.md](docs/DATA_FORMAT.md)). For recordings from the insole, use
`--time-source counter`: the counter is the sensor's own 100 Hz clock, while `t_ms` is when the laptop received
each Bluetooth packet and jitters by several ms.

`calibration.json` converts each sensor's field change to force:

```
{"normal": {"S1": {"a": 1.0, "b": 0.0}, ...},          # vertical force F = a|dB| + b|dB|^2
 "shear":  {"S1": {"K": [[1, 0], [0, 1]]}, ...}}        # shear (ml, ap) = dB_xy @ K
```

A sensor entry may instead carry the z-based keys that the bench analysis writes (`a_z`, `b_z`, `xy_per_z`).
Then vertical force uses only the z change, `F = a_z|dBz| + b_z|dBz|^2`, and `xy_per_z` (the x and y change per mT
of z that pure compression causes, measured on the bench) is removed before the shear matrix is applied:
`shear = (dB_xy - dBz * xy_per_z) @ K`. Files with only `a` and `b` behave as before. On synthetic data this stops
shear from leaking into vertical force and vertical load from reading as shear; the size of the real effect is
not known until the bench measures it.

For data that are already force in newtons, write the force as the z field and use an identity calibration
(as `public_data/adapt_gaitpdb.py` does).

Outputs in `OUT_DIR`: `steps_features.csv` (one row per stance phase), `participant_summary.csv` (means, stride /
stance / swing CV, valid and excluded stride counts, a 95 % confidence interval of stride CV and a quality flag), `samples_labelled/` (per-sample forces and gait phase),
`reliability.csv` (ICC(3,1) normal vs retest), `sync_stamps.csv`, `data_quality.csv` (time source, lost samples,
longest gap, steps dropped because they overlap a gap over 50 ms), `standing_sway.csv`, `event_validity.csv`
(when reference events are given) and figures.

Main rules: 30 ms moving average of the summed load; hysteresis thresholds set from the noise floor and the
load range (detector v3: local 5th / 95th percentiles over 10 s windows, so slow baseline drift is followed;
v2: the same over the whole recording; v1 = fixed 8 % / 4 % of the 95th percentile); contacts and gaps shorter than 80 ms removed;
stance 0.25-2.0 s; strides longer than min(2.5 s, 1.5 x median) excluded from means and CVs.
Optional (`--outlier-mad K`, off by default): strides outside median +/- K x 1.4826 x MAD of the recording are
also removed, for example turns or speed changes in corridor walks; `steps_features.csv` then has a
`stride_outlier` column and `participant_summary.csv` a `n_strides_outlier` count. On the public data below,
K = 3 removes 7.6 % of valid strides.
Uncertainty: `stride_cv_ci95_low` / `_high` is a moving-block bootstrap interval (blocks of 10 strides, 1000
resamples) of the stride CV; it covers sampling variation only, not differences between detection methods
(on gaitndd it contained the reference CV in 84 % of feet). `quality` is `low` when a recording has fewer than
30 valid strides or more than 20 % excluded.

## Reproduce the validation on public data

Data: PhysioNet "Gait in Parkinson's Disease" 1.0.0, doi:10.13026/C24H3N, Open Data Commons Attribution
License 1.0 (not redistributed here; download it from PhysioNet).

```
pip install ".[validation]"
aws s3 sync --no-sign-request s3://physionet-open/gaitpdb/1.0.0/ RAW --exclude "*" --include "*_01.txt" --include "*_10.txt" --include "demographics.txt"
python public_data/adapt_gaitpdb.py RAW CONV
gait-analysis CONV --calib CONV/calibration_identity.json -o GAIT
python public_data/validate_gaitpdb.py RAW GAIT CONV/subjects.csv VAL --old-gait public_data/first_version/gait_analysis_v1_0.py
python public_data/make_figures.py RAW VAL CONV/subjects.csv FIGS
python public_data/outlier_sensitivity.py GAIT/steps_features.csv CONV/subjects.csv VAL   # optional sensitivity check
python public_data/compare_pin2gpi.py RAW GAIT CONV/subjects.csv P2G                       # optional head-to-head
```

About two minutes after download. The results of our run are in `public_data/gaitpdb_validation/`
(192 recordings, 165 participants, 19,053 stance phases). The dataset has vertical force only, so shear
features are zero there, and its eight sensors per foot are reduced to the insole's five positions.

### Second dataset: Gait in Neurodegenerative Disease

PhysioNet "Gait in Neurodegenerative Disease" 1.0.0 (physionet.org/content/gaitndd/1.0.0/; not redistributed
here, see its page for the licence): 64 recordings of 5 min hallway walking, 300 Hz, one force-sensitive resistor under each foot.
The reference is the stride, swing and stance table (`.ts`) the dataset's authors computed with their own
software, so this tests agreement with an independent method, not with a force plate.

```
aws s3 sync --no-sign-request s3://physionet-open/gaitndd/1.0.0/ RAW_NDD
pip install ".[validation]"
python public_data/validate_gaitndd.py RAW_NDD NDD
```

Results of our run are in `public_data/gaitndd_validation/` (125 feet; three feet with more than 1 % invalid
samples are skipped). The reference table includes strides across turns, so the same stride limit is applied to
it (`REFTS`; `REFTS_raw` keeps every stride).

### Head-to-head with PIN2GPI

`public_data/pin2gpi_port.py` re-implements, in Python, the steps of PIN2GPI (Ghislieri et al. 2025,
J NeuroEng Rehabil 22:161, doi:10.1186/s12984-025-01683-z; MATLAB code at github.com/Biolab-PoliTO/PIN2GPI)
from its published description and code, for comparison only. No PIN2GPI code is copied (its repository has
no licence file). `compare_pin2gpi.py` runs both tools on the same recordings against the same reference;
results are in `public_data/pin2gpi_comparison/`. PIN2GPI marks events at the steepest loading and unloading,
a different definition from a force threshold, so part of its timing offset is by design.

## Cite

See `CITATION.cff`. Version 1.1.0 can be cited as: Ra J. smart-insole-gait-analysis: gait events and stride variability from in-shoe vertical force sensors, version 1.1.0. Zenodo; 2026. https://doi.org/10.5281/zenodo.24883892. A paper describing the software and its validation is in preparation.
