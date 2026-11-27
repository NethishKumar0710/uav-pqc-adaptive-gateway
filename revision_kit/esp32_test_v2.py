"""
On-board test + timing for the revised ESP32 model (reviewer comment 16, Table IX of the revised paper).

What it measures
  * that the ESP32 gives the same label as Python on every recorded window (test_rows_v2.csv)
  * inference time of one prediction on the ESP32 (reported by the sketch, microseconds)
  * round trip PC/Pi -> ESP32 -> PC/Pi for one window (serial write .. reply received, milliseconds)

Before running
  1. Arduino IDE: open uav_classifier_v2/uav_classifier_v2.ino, board "ESP32 Dev Module", Upload.
     COPY the two lines the IDE prints after compiling ("Sketch uses ... bytes (..%) of program storage space"
     and "Global variables use ... bytes (..%) of dynamic memory") - they go into Table IX.
  2. Close the Serial Monitor (it blocks the port).
  3. pip install pyserial pandas

Run (Windows):   py -3.13 esp32_test_v2.py --port COM5
Run (Raspberry Pi, for the real gateway round trip):   python3 esp32_test_v2.py --port /dev/ttyUSB0
Optional: --limit 500  to send only the first 500 rows.

Output: esp32_v2_results.csv and esp32_v2_summary.txt in this folder.
"""
import argparse, time, statistics as st
import pandas as pd
import serial

ap = argparse.ArgumentParser()
ap.add_argument("--port", required=True)
ap.add_argument("--limit", type=int, default=0)
ap.add_argument("--rows", default="test_rows_v2.csv")
a = ap.parse_args()

rows = pd.read_csv(a.rows)
if a.limit: rows = rows.head(a.limit)
feat_cols = [c for c in rows.columns if c not in ("label", "run_id", "python_prediction")]
assert len(feat_cols) == 28, f"expected 28 feature columns, got {len(feat_cols)}"

ser = serial.Serial(a.port, 115200, timeout=3)
time.sleep(3)                                   # the ESP32 reboots when the port opens
boot = ser.read_all().decode(errors="replace")
print(boot)

out = []
for i, r in rows.iterrows():
    line = ",".join(str(r[c]) for c in feat_cols) + "\n"
    ser.reset_input_buffer()
    t0 = time.perf_counter()
    ser.write(line.encode())
    reply = ser.readline().decode(errors="replace").strip()
    rtt_ms = (time.perf_counter() - t0) * 1000
    parts = reply.split(",")
    if len(parts) >= 3 and parts[0] == "PRED":
        lab, us = parts[1], int(parts[2])
    else:
        lab, us = "ERR:" + reply, None
    out.append({"row": i, "run_id": r.run_id, "true": r.label, "python": r.python_prediction,
                "esp32": lab, "match_python": lab == r.python_prediction, "infer_us": us, "rtt_ms": rtt_ms})
    if i % 200 == 0:
        print(f"{i}/{len(rows)}  last: {lab}  {us} us  {rtt_ms:.1f} ms")
ser.close()

d = pd.DataFrame(out); d.to_csv("esp32_v2_results.csv", index=False)
us = d.infer_us.dropna()
def q(s, p): return s.quantile(p)
summary = [
    f"rows sent                 : {len(d)}",
    f"ESP32 == Python           : {int(d.match_python.sum())}/{len(d)}",
    f"ESP32 == true label       : {int((d.esp32 == d.true).sum())}/{len(d)}",
    f"inference time (us)       : median {us.median():.0f}, p95 {q(us, .95):.0f}, max {us.max():.0f}",
    f"round trip (ms)           : median {d.rtt_ms.median():.2f}, p95 {q(d.rtt_ms, .95):.2f}, max {d.rtt_ms.max():.2f}",
    "Paste into Table IX: flash/RAM lines from the Arduino IDE, the two timing lines above, and the match count.",
]
open("esp32_v2_summary.txt", "w").write("\n".join(summary) + "\n")
print("\n".join(summary))
