"""Reference reader for the Smart Insole v1 data formats (see DATA_FORMAT.md).

Pure Python + numpy. The same file is kept in the gait-analysis repository; if you change one copy,
change the other and bump FORMAT_VERSION.

    import insole_format as fmt
    vals, cnt = fmt.decode_packets(open("packets.bin", "rb").read())   # BLE DATA notifications
    rec = fmt.read_recording("walk01.csv")                             # viewer/dashboard CSV
    t = fmt.sample_times(rec["counter"])                               # seconds, from the counter
"""
from __future__ import annotations

import re
import struct
from pathlib import Path

import numpy as np

FORMAT_VERSION = "1.0"
N_SENSORS = 5
SENSORS = ("S1", "S2", "S3", "S4", "S5")      # heel, lateral midfoot, 5th MT head, 1st MT head, hallux
SAMPLE_HZ = 100
PACKET_LEN = 32
BASELINE_LEN = 30
LSB_MT = 0.01                                 # BLE int16 unit
COLUMNS = [f"{s}_{a}_mT" for s in SENSORS for a in "xyz"]
COUNTER_MOD = 65536
MAX_GAP = 1000                                # a counter jump this large or larger is treated as a restart


def decode_packets(buf: bytes):
    """Concatenated 32-byte DATA notifications -> (values [n, 15] in mT, counters [n] uint16)."""
    if len(buf) % PACKET_LEN:
        raise ValueError(f"{len(buf)} bytes is not a whole number of {PACKET_LEN}-byte packets")
    n = len(buf) // PACKET_LEN
    a = np.frombuffer(buf, dtype="<i2").reshape(n, 16)
    vals = a[:, :15].astype(float) * LSB_MT
    cnt = a[:, 15].astype(np.int64) % COUNTER_MOD
    return vals, cnt


def decode_baseline(buf: bytes):
    """30-byte BASELINE characteristic -> [15] in mT."""
    if len(buf) != BASELINE_LEN:
        raise ValueError(f"baseline must be {BASELINE_LEN} bytes, got {len(buf)}")
    return np.array(struct.unpack("<15h", buf), float) * LSB_MT


_DVAL = re.compile(r"-?\d+\.\d\d")
_DCNT = re.compile(r"\d{1,5}")


def parse_dline(line: str):
    """One USB serial line -> (counter, [15] mT, sat) or None for status ('#') and other lines.

    Strict on purpose: exactly 17 fields, or 18 with a final "SAT"; the counter is 0..65535 and every
    value has exactly two decimals, as the firmware prints them. A line cut short or two lines run
    together by a full USB buffer is therefore rejected instead of read as a wrong number.
    """
    line = line.strip()
    if not line.startswith("D,"):
        return None
    f = line.split(",")
    if len(f) == 18 and f[17] == "SAT":
        sat = True
    elif len(f) == 17:
        sat = False
    else:
        return None
    if not _DCNT.fullmatch(f[1]) or int(f[1]) >= COUNTER_MOD:
        return None
    if not all(_DVAL.fullmatch(v) for v in f[2:17]):
        return None
    return int(f[1]), [float(v) for v in f[2:17]], sat


def unwrap_counter(counter):
    """uint16 counter -> monotonic sample-slot index (int64), starting at 0.

    Steps of 1..MAX_GAP-1 (mod 65536) are lost slots. A step of 0 (duplicate) or >= MAX_GAP is
    treated as a restart of the firmware; the index then continues at +1 so time never runs backwards.
    """
    c = np.asarray(counter, dtype=np.int64)
    if c.size == 0:
        return c
    d = np.diff(c) % COUNTER_MOD
    d = np.where((d == 0) | (d >= MAX_GAP), 1, d)
    return np.concatenate([[0], np.cumsum(d)])


def counter_report(counter):
    """Summary of a counter column: samples, lost slots, restarts/duplicates."""
    c = np.asarray(counter, dtype=np.int64)
    if c.size < 2:
        return {"samples": int(c.size), "lost": 0, "restarts": 0, "lost_fraction": 0.0}
    d = np.diff(c) % COUNTER_MOD
    gaps = (d > 1) & (d < MAX_GAP)
    lost = int((d[gaps] - 1).sum())
    restarts = int(((d == 0) | (d >= MAX_GAP)).sum())
    return {"samples": int(c.size), "lost": lost, "restarts": restarts,
            "lost_fraction": lost / (c.size + lost)}


def sample_times(counter, fs: float = SAMPLE_HZ):
    """Sample times in seconds from the firmware's counter (the sensor clock), first sample = 0."""
    return unwrap_counter(counter) / float(fs)


def read_recording(path):
    """Read a viewer/dashboard CSV recording.

    Returns a dict: t_ms [n] (host receive time), counter [n] int or None, B [n, 5, 3] mT (raw),
    baseline [5, 3] mT or None, sat [n] bool or None, comments (list of '#' lines), sync_marks (list of t_ms).
    """
    lines = Path(path).read_text().splitlines()
    comments = [ln for ln in lines if ln.startswith("#")]
    rows = [ln for ln in lines if ln.strip() and not ln.startswith("#")]
    if not rows:
        raise ValueError(f"{path}: no header line")
    hdr = rows[0].split(",")
    missing = [c for c in ["t_ms"] + COLUMNS if c not in hdr]
    if missing:
        raise ValueError(f"{path}: not an insole recording, missing columns {missing[:3]}")
    ix = {c: i for i, c in enumerate(hdr)}
    data = [r.split(",") for r in rows[1:]]
    data = [r for r in data if len(r) >= len(hdr) - (1 if "sat" in ix else 0)]
    t_ms = np.array([float(r[ix["t_ms"]]) for r in data])
    B = np.array([[float(r[ix[c]]) for c in COLUMNS] for r in data]).reshape(-1, N_SENSORS, 3)
    counter = None
    if "counter" in ix and all(r[ix["counter"]].strip() for r in data):
        counter = np.array([int(float(r[ix["counter"]])) for r in data])
    sat = None
    if "sat" in ix:
        sat = np.array([len(r) > ix["sat"] and r[ix["sat"]].strip() in ("1", "SAT") for r in data])
    baseline = None
    for ln in comments:
        if ln.startswith("# baseline_mT,"):
            baseline = np.array([float(v) for v in ln.split(",")[1:16]]).reshape(N_SENSORS, 3)
    marks = []
    for ln in comments:
        if ln.startswith("# sync_mark") and "t_ms=" in ln:
            marks.append(float(ln.rsplit("t_ms=", 1)[1]))
    return {"t_ms": t_ms, "counter": counter, "B": B, "baseline": baseline, "sat": sat,
            "comments": comments, "sync_marks": marks}


def write_recording(path, t_ms, counter, values, baseline, title="Smart Insole v1 recording"):
    """Write the CSV the viewer and dashboard write (values [n, 15] mT, baseline [15] mT)."""
    out = [f"# {title}", "# baseline_mT," + ",".join(f"{v:.2f}" for v in np.ravel(baseline)),
           "t_ms,counter," + ",".join(COLUMNS)]
    for t, c, r in zip(t_ms, counter, values):
        out.append(f"{round(float(t))},{int(c)}," + ",".join(f"{v:.2f}" for v in r))
    Path(path).write_text("\n".join(out) + "\n")
