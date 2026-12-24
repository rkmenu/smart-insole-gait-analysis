# API reference (gait_analysis 1.3.0)

`src/gait_analysis.py` is one module. Use it from the command line (`gait-analysis` after `pip install .`, or
`python src/gait_analysis.py`) or import it in Python (`import gait_analysis as ga`). Times are in seconds,
forces in newtons, indices are sample indices into the time vector `t`.

## Command line

```
gait-analysis DATA_DIR --calib calibration.json [-o OUT_DIR] [--detector v3|v2|v1] [--outlier-mad K] [--time-source host|counter]
              [--events-dir REF_DIR]
```

| Option | Meaning |
|---|---|
| `--detector` | `v3` (default): noise-floor-aware hysteresis with a local floor and peak over 10 s windows. `v2`: the same with global thresholds (versions 1.1 and 1.2). `v1`: fixed 8 % / 4 % of the 95th percentile (version 1.0). |
| `--outlier-mad K` | Off by default. Also drop strides outside the recording's median ± K × 1.4826 × MAD (turns, speed changes). |
| `--time-source` | `host` (default, as in 1.3.0 and earlier): sample times from the receive time `t_ms`. `counter`: from the insole firmware's sample counter; lost samples are filled by linear interpolation, steps overlapping a gap over 50 ms are dropped, and `data_quality.csv` reports both. Recommended for insole recordings. |
| `--events-dir` | Folder of reference events `<participant>_<condition>_events.csv` (`event,time_s`, event HS or TO) for a timing check. |

Outputs are described in the README. `participant_summary.csv` has, per participant and condition, means,
coefficients of variation (CV), valid / excluded / outlier stride counts, a 95 % confidence interval of stride
CV (`stride_cv_ci95_low`, `stride_cv_ci95_high`) and a `quality` flag.

## `insole` command

| Command | Does |
|---|---|
| `insole report FILES_OR_FOLDERS [--calib F] [-o OUT] [--open]` | checks each recording, runs the gait analysis with `--time-source counter`, writes `OUT/report.html` and `OUT/data/`. Any file name works; `data/file_map.csv` shows which code a file received. Exit code 1 if no file is usable. |
| `insole demo [FOLDER]` | writes synthetic recordings, one with typical faults, and a synthetic calibration |
| `insole start [FILES_OR_FOLDERS]` | used by the double-click starters: `recordings/`, or the example if that is empty |

Limits behind "Check first" and "Do not use" (constants at the top of `src/insole_report.py`) were chosen as screening
aids: more than 1 % lost samples; a sensor without signal for more than 0.1 % (over 5 %: do not use); any saturated
sample; a 5th percentile of load above 30 % of the 95th; fewer than 30 valid strides or over 20 % excluded; fewer than
3 steps (do not use). They are not validated scores.

## Functions

| Function | Returns |
|---|---|
| `load_recording(path, time_source=None, fs=100, return_info=False)` | `t`, `dB [n, 5, 3]`: one viewer CSV, field change in mT with the baseline removed. `time_source="counter"` takes times from the sample counter and fills lost samples; `"host"` (default) uses `t_ms`. With `return_info=True` also a dict: `time_source`, `samples`, `lost`, `restarts`, `lost_fraction`, `max_gap_ms`, `filled`, `long_gap`, `sensor_off` |
| `drop_steps_in_long_gaps(steps, long_gap)` | steps whose stance or following swing overlaps a long counter gap removed, and how many |
| `insole_format.*` | reference reader for the data formats: `decode_packets`, `decode_baseline`, `parse_dline`, `unwrap_counter`, `counter_report`, `sample_times`, `read_recording`, `write_recording` (docs/DATA_FORMAT.md) |
| `to_forces(dB, calib)` | `Fn [n, 5]` vertical force, `Fs [n, 5, 2]` shear (x lateral +, y toward toes +). Uses `a_z`/`b_z`/`xy_per_z` when a sensor entry has them, else `a`/`b` on \|dB\| |
| `smooth(x, w)` | centred moving average over `w` samples |
| `detect_steps(t, total, fs, detector=None)` | `steps` = list of `(heel_strike_index, toe_off_index)`, `contact` boolean array. `total` is any load signal (sum of sensors, or one whole-foot sensor). Stances of 0.25–2.0 s are kept. |
| `find_sync_stamps(t, total, fs, window_s=15, n_stamps=3)` | `[start_times, end_times]` of the three-stamp sync pattern; empty lists when there is none |
| `stride_limit(raw_strides)` | upper limit for one recording: min(2.5 s, 1.5 × median stride) |
| `flag_stride_outliers(stride_s, k)` | boolean array, True = outlier (median ± k × 1.4826 × MAD); NaN strides are never flagged; `k=None` flags nothing |
| `apply_outlier_filter(feats, k)` | the step table with a `stride_outlier` column and outlier strides blanked |
| `step_features(t, Fn, Fs, steps, fs)` | step table: one row per stance phase with event times, stride, stance, swing, `stride_ok`, per-sensor and centre-of-pressure features |
| `cop(F)` | centre of pressure (x, y) in normalised insole coordinates |
| `phase_labels(Fn, contact, steps)` | per-sample label: swing, loading, midstance, pushoff |
| `cv_block_bootstrap_ci(x, n_boot=1000, block=10, seed=0)` | 95 % CI of the CV (%) of a stride series, moving-block bootstrap (keeps stride-to-stride correlation); NaN for fewer than 20 strides |
| `quality_flag(n_valid, n_excluded)` | `"low"` for fewer than 30 valid strides or more than 20 % excluded, else `"ok"` |
| `icc_3_1(x, y)` | ICC(3,1) for paired arrays |

## Example

```python
import numpy as np
import gait_analysis as ga

steps, contact = ga.detect_steps(t, F.sum(axis=1), fs)          # F: samples x sensors, t in s
hs = t[[h for h, _ in steps]]
stride = np.diff(hs)
stride[stride > ga.stride_limit(stride)] = np.nan                # pauses
stride[ga.flag_stride_outliers(stride, 3.0)] = np.nan            # turns (optional)
cv = 100 * np.nanstd(stride, ddof=1) / np.nanmean(stride)
low, high = ga.cv_block_bootstrap_ci(stride)
```

## What the confidence interval means

The interval reflects sampling variation of the strides in one recording. It does not include differences
between event detection methods: on PhysioNet gaitndd it contained the reference stride CV in 104 of 124 feet
(84 %), not 95 % (`public_data/gaitndd_validation/table_gaitndd_uncertainty.csv`).
