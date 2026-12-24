# Smart Insole v1 data formats (format version 1.0)

One page for everything that leaves the insole: the BLE packets, the USB serial lines, the CSV
recordings the viewer and dashboard save, and the baseline file in flash. Firmware 1.1.0 writes
format 1.0. `src/insole_format.py` is the reference reader (`tools/insole_format.py` in the firmware
repository, which is private; this page and that file are kept identical in both repositories). The
firmware's host test checks the firmware, the viewer and the dashboard against it.

For this analysis package, the parts that matter are the CSV recording and the counter. Since 1.4.0,
`gait-analysis --time-source counter` (or `load_recording(path, "counter")`) takes sample times from
the counter, fills lost samples and reports them in `data_quality.csv`. Use it for insole recordings.
The default stays `host` (the receive time `t_ms`) so that results published with 1.3.0 reproduce exactly.

## Sensors and units

| Index | Name | Site |
| --- | --- | --- |
| S1 | heel | calcaneus |
| S2 | lateral midfoot | |
| S3 | 5th MT head | |
| S4 | 1st MT head | |
| S5 | hallux | |

Each sensor gives X, Y, Z magnetic flux density in mT (TMAG5170A1, ±100 mT range).
Values are **raw**, not baseline-subtracted. Field change = value − baseline.
Axis directions on the foot are measured at bring-up (BRINGUP.md B6) and are not fixed by this format.

## Sample clock and the counter

- The firmware samples all 15 channels every 10 ms (100 Hz) on its own timer.
- `counter` is a uint16 that numbers **10 ms sample slots**, wrapping at 65536 (every 655.36 s).
  It is not a packet number: if the firmware's loop falls behind, the skipped slots are counted, so
  the counter jumps by the lost time (firmware 1.1.0 and later; 1.0 lost that time silently).
- A receiver that misses packets (BLE loss) sees the same kind of gap.
- So **time from the counter** (`slot / 100` s, after unwrapping) is the sensor's own clock.
  The host's receive time (`t_ms` in recordings) has BLE batching jitter of several ms and should
  only be used to line up with other equipment.
- Unwrapping: a step of 1..999 (mod 65536) is normal or a gap of step−1 lost samples. A step of 0
  or ≥ 1000 means the firmware restarted (or more than 10 s was lost); readers start a new segment
  and continue time at +1 slot. `insole_format.unwrap_counter` does this.

## BLE (GATT)

Service `6e400100-b5a3-f393-e0a9-e50e24dcca9e`

| Characteristic | UUID | Properties | Content |
| --- | --- | --- | --- |
| DATA | `6e400101-…` | notify | 32 bytes, one sample |
| BASELINE | `6e400102-…` | read, notify | 30 bytes |
| CONTROL | `6e400103-…` | write | 1 byte: `0x01` capture baseline, `0x02` print status on USB |
| Battery Service | `0x180F` | read, notify | level in % (every 30 s) |

DATA packet, little-endian:

| Bytes | Type | Content |
| --- | --- | --- |
| 0..29 | 15 × int16 | S1x S1y S1z S2x … S5z in units of 0.01 mT |
| 30..31 | uint16 | counter |

BASELINE: bytes 0..29 of the same layout. Notified after each accepted capture.

There is no saturation or sensor-status flag in the BLE packet (USB only, below). A sensor that
is missing or has failed streams 0, 0, 0.

## USB serial (115200 baud, sent only while a host has the port open)

- `D,<counter>,<15 values in mT with 2 decimals>[,SAT]` one line per sample.
  `SAT` is appended when any axis of any sensor is within 2 % of full scale.
  Readers accept a D-line only if it has exactly 17 fields (18 with a final `SAT`), the counter is
  0..65535 and every value matches `-?digits.dd`. Anything else (a line cut short or two lines run
  together) is dropped and counted, never read as a number. The firmware writes a line only when
  the USB buffer has room for all of it.
- Lines starting `#` are status and are ignored by readers.
- Commands, one character: `b` capture baseline, `s` status, `q` stop D-lines, `g` resume.

## Baseline capture (firmware 1.1.0)

- Averages the next 50 samples (0.5 s) while streaming continues; the counter does not pause.
- Rejected, and the old baseline kept, if any channel of a working sensor moves more than 0.50 mT
  peak-to-peak during the capture or any sensor saturates. USB then prints `# Baseline rejected …`.
- A sensor that is failed during the capture keeps its old baseline.

## CSV recording (viewer and dashboard "Record")

```
# Smart Insole v1 recording, 2026-12-13T10:00:00.000Z, device SmartInsole-R
# baseline_mT,0.40,-0.30,12.00, … 15 values
t_ms,counter,S1_x_mT,S1_y_mT,S1_z_mT, … ,S5_z_mT
0,1234,0.41,-0.30,12.02, …
# sync_mark 1 at t_ms=15320          (dashboard only, when Sync is pressed)
```

- `# baseline_mT`: the baseline the page was using when the recording stopped. Over Bluetooth this is
  the insole's BASELINE characteristic. Over USB the dashboard asks for the stored baseline with `s` when it
  connects and after each capture; until it arrives, or if none is stored, it uses the first sample after
  connecting (a provisional tare). The viewer always uses the first sample over USB, so connect it with the foot off.
- File name: `<participant>_<condition>.csv` (`P01_normal.csv`) when a participant number is set in the dashboard,
  else `insole_<date>_<time>.csv`.
- A recording saved after the page closed unexpectedly says `recovered after the page closed while recording` in the
  first line and may miss up to the last 2 s.
- `t_ms`: host receive time since recording start, integer ms.
- `counter`: from the packet or D-line (the dashboard's demo writes its own count).
- Values in mT with 2 decimals. Any line starting `#` is a comment; readers skip it.
- Demo recordings say `(invented demo data, not real)` in the first line.

## Baseline file in flash (`/baseline.bin`, firmware 1.1.0)

36 bytes: ASCII `BSL1` | 30 bytes baseline as in BASELINE | uint16 LE sum of those 30 bytes.
A file that is shorter, has another tag (including firmware 1.0's 30-byte file) or a wrong sum is
ignored: the baseline starts at zero and USB prints `# No valid stored baseline`.

## Changing the format

Any change to the BLE packet, D-line or CSV columns is a new format version: update this page, both
copies of `insole_format.py`, the viewer, the dashboard and the host test together.
