"""End-to-end tests of the `insole` command on synthetic recordings (src/insole_report.py)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
import gait_analysis as ga  # noqa: E402
import insole_format as fmt  # noqa: E402
import insole_report as ir  # noqa: E402


@pytest.fixture(scope="module")
def demo(tmp_path_factory):
    d = ir.write_demo(tmp_path_factory.mktemp("demo"))
    path, items = ir.build_report([d], d / "calibration_SYNTHETIC.json")
    return d, path, {i["label"]: i for i in items}


def texts(item):
    return " ".join(t for _, t in item["problems"])


def test_demo_report_values_and_verdicts(demo):
    d, path, it = demo
    assert it["P01_normal.csv"]["verdict"] == it["P01_fast.csv"]["verdict"] == it["P01_stand.csv"]["verdict"] == "good"
    assert it["P01_normal.csv"]["row"]["stride_s"] == pytest.approx(1.12, abs=0.02)     # true value of the demo
    assert it["P01_fast.csv"]["row"]["stride_s"] == pytest.approx(0.98, abs=0.02)
    assert it["P01_stand.csv"]["sway"]["heel_share_pct"] == pytest.approx(30, abs=2)
    html = path.read_text(encoding="utf-8")
    assert "Synthetic data" in html and html.count("data:image/png") == 7 and "http" not in html
    assert (path.parent / "data" / "steps_features.csv").exists()


def test_faulty_recording_is_flagged(demo):
    bad = demo[2]["P02_normal.csv"]
    assert bad["verdict"] == "bad"
    assert "S2 (lateral midfoot) dropped out for 1" in texts(bad) and "samples were lost" in texts(bad)


def test_failed_sensor_reads_as_no_load_not_minus_baseline(demo):
    f = demo[0] / "P02_normal.csv"
    raw = fmt.read_recording(f)["B"]
    _, dB, info = ga.load_recording(f, return_info=True)
    off = np.all(raw[:, 1] == 0, axis=1)
    assert off.sum() > 500 and np.all(dB[off, 1] == 0)
    assert info["sensor_off"][1] == pytest.approx(off.mean()) and info["sensor_off"][0] == 0


def test_any_file_name_cut_last_row_foreign_and_empty_files(demo, tmp_path):
    src = (demo[0] / "P01_normal.csv").read_text()
    (tmp_path / "insole_보행 1.csv").write_text(src[:-30], encoding="utf-8")          # last row cut by a crash
    (tmp_path / "P01_normal (1).csv").write_text(src)
    (tmp_path / "P02_normal.csv").write_text("\ufeff" + src, encoding="utf-8")        # saved again by Excel
    (tmp_path / "grades.csv").write_text("name,mark\na,1\n")
    (tmp_path / "empty.csv").write_text("")
    path, items = ir.build_report([tmp_path])
    it = {i["label"]: i for i in items}
    assert "1 broken row" in texts(it["insole_보행 1.csv"]) and it["insole_보행 1.csv"]["row"]["n_steps"] > 40
    assert it["P01_normal (1).csv"]["row"]["n_steps"] == it["P02_normal.csv"]["row"]["n_steps"] > 40
    assert "not an insole recording" in texts(it["grades.csv"]) and "no samples" in texts(it["empty.csv"])
    assert "No calibration given" in path.read_text(encoding="utf-8")
    m = pd.read_csv(path.parent / "data" / "file_map.csv")
    assert m.participant.dropna().is_unique and set(m.load_unit) == {"mT"}


def test_no_baseline_offset_and_only_bad_files(demo, tmp_path):
    lines = (demo[0] / "P01_normal.csv").read_text().splitlines()
    lines[1] = "# baseline_mT," + ",".join(["0.00"] * 15)
    (tmp_path / "P03_normal.csv").write_text("\n".join(lines) + "\n")
    _, items = ir.build_report([tmp_path])
    assert items[0]["verdict"] == "bad" and "baseline is zero" in texts(items[0])
    (tmp_path / "P03_normal.csv").write_text("nonsense")
    assert ir.main(["report", str(tmp_path)]) == 1                                    # still writes a report, exit code 1


def test_html_escapes_file_names(demo, tmp_path):
    out = ir.render([{"label": "<b>x</b>.csv", "problems": [], "row": None, "synthetic": False, "verdict": "good"}], "mT", None, [])
    assert "<b>x</b>" not in out


def test_start_uses_example_then_own_recordings_and_calibration(demo, tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    assert ir.main(["start", "--no-open"]) == 0
    assert (tmp_path / "example_SYNTHETIC" / "insole_report" / "report.html").exists()
    (tmp_path / "recordings" / "P01_normal.csv").write_text((demo[0] / "P01_normal.csv").read_text())
    (tmp_path / "calibration.json").write_text((demo[0] / "calibration_SYNTHETIC.json").read_text())
    capsys.readouterr()
    assert ir.main(["start", "--no-open"]) == 0
    assert "Calibration: calibration.json" in capsys.readouterr().out
    assert "Forces from calibration.json" in (tmp_path / "recordings" / "insole_report" / "report.html").read_text(encoding="utf-8")


def test_bad_calibration_file_stops_with_a_message(demo, tmp_path):
    (tmp_path / "c.json").write_text("{}")
    with pytest.raises(SystemExit, match="not a calibration file"):
        ir.build_report([demo[0]], tmp_path / "c.json")
