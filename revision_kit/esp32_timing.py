"""
ESP32 inference time and gateway round trip (reviewer comment #16, Table XI, Sec. IV-C)
=======================================================================================
Sends every recorded window (results/esp32_export/test_rows.csv, 3,141 rows) to the ESP32 running
firmware/uav_classifier/uav_classifier.ino and records, for each row,
  * infer_us : time of uav_predict() measured ON the ESP32 with micros() (printed by the sketch)
  * rtt_ms   : Pi -> ESP32 -> Pi round trip, from writing the line to receiving the full reply
  * whether the ESP32 label equals the Python label (C-vs-Python parity on the board)

Before running
  1. Arduino IDE: open firmware/uav_classifier/uav_classifier.ino, board "ESP32 Dev Module", Upload.
  2. Close the Serial Monitor (it blocks the port). Plug the ESP32 into the Raspberry Pi.
  3. On the Pi:  pip install pyserial pandas --break-system-packages

Run on the Raspberry Pi (the real gateway), from the repository root or with --rows:
    python3 revision_kit/esp32_timing.py --port /dev/ttyUSB0
    (ls /dev/ttyUSB* /dev/ttyACM*  shows the port; on Windows use e.g. --port COM5)

Outputs (next to this script)
    esp32_timing_results.csv   one line per window
    esp32_timing_summary.json  median / p95 / p99 / max of both times, parity, host info
"""
import argparse, json, os, platform, statistics as st, time

import pandas as pd
import serial

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_ROWS = os.path.join(HERE, "..", "results", "esp32_export", "test_rows.csv")
FEATS = ["packet_rate_hz", "packet_size_bytes", "latency_ms", "packet_loss_pct", "vehicle_speed_mps",
         "altitude_m", "altitude_change_mps", "mode_switches_last_5s", "auth_failure_flag",
         "anomaly_score", "packet_type", "flight_mode", "gps_status"]


def stats(v):
    q = st.quantiles(v, n=100, method="inclusive")
    return {"n": len(v), "median": st.median(v), "p95": q[94], "p99": q[98],
            "mean": st.fmean(v), "min": min(v), "max": max(v)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", required=True, help="/dev/ttyUSB0 on the Pi, COM5 on Windows")
    ap.add_argument("--rows", default=DEFAULT_ROWS if os.path.exists(DEFAULT_ROWS) else "test_rows.csv")
    ap.add_argument("--baud", type=int, default=115200)
    ap.add_argument("--limit", type=int, default=0, help="send only the first N rows (quick check)")
    a = ap.parse_args()

    rows = pd.read_csv(a.rows)
    if a.limit:
        rows = rows.head(a.limit)
    print(f"{len(rows)} windows from {a.rows} -> {a.port} at {a.baud} baud")

    ser = serial.Serial(a.port, a.baud, timeout=3)
    time.sleep(3)                                   # opening the port reboots the ESP32; let the self-test finish
    boot = ser.read_all().decode(errors="replace")
    print(boot.strip())

    # 20 untimed warm-up predictions
    for _, r in rows.head(20).iterrows():
        ser.write((",".join(str(r[f]) for f in FEATS) + "\n").encode()); ser.readline()

    out = []
    for i, r in rows.iterrows():
        line = (",".join(str(r[f]) for f in FEATS) + "\n").encode()
        ser.reset_input_buffer()
        t0 = time.perf_counter()
        ser.write(line)
        reply = ser.readline().decode(errors="replace").strip()
        rtt = (time.perf_counter() - t0) * 1000
        p = reply.split(",")
        ok = len(p) >= 3 and p[0] == "PRED"
        out.append({"row": i, "run_id": r.run_id, "true": r.label, "python": r.python_prediction,
                    "esp32": p[1] if ok else "ERR:" + reply, "infer_us": int(p[2]) if ok else None,
                    "rtt_ms": round(rtt, 4), "line_bytes": len(line), "reply_bytes": len(reply) + 2})
        if (i + 1) % 500 == 0:
            print(f"  {i + 1}/{len(rows)}")
    ser.close()

    res = pd.DataFrame(out)
    res.to_csv(os.path.join(HERE, "esp32_timing_results.csv"), index=False)
    good = res.dropna(subset=["infer_us"])
    summary = {
        "host": {"machine": platform.machine(), "system": platform.platform(), "python": platform.python_version(),
                 "model": open("/proc/device-tree/model").read().strip("\x00") if os.path.exists("/proc/device-tree/model") else "n/a",
                 "port": a.port, "baud": a.baud, "date": time.strftime("%Y-%m-%d %H:%M:%S")},
        "rows_sent": len(res), "replies_ok": len(good),
        "parity_with_python": float((res.esp32 == res.python).mean()),
        "inference_us": stats(good.infer_us.astype(float).tolist()),
        "round_trip_ms": stats(good.rtt_ms.tolist()),
        "mean_line_bytes": float(res.line_bytes.mean()), "mean_reply_bytes": float(res.reply_bytes.mean()),
        "serial_transfer_ms_estimate": float((res.line_bytes.mean() + res.reply_bytes.mean()) * 10 / a.baud * 1000),
    }
    with open(os.path.join(HERE, "esp32_timing_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)

    i_, r_ = summary["inference_us"], summary["round_trip_ms"]
    print(f"\nReplies OK          : {len(good)}/{len(res)}")
    print(f"ESP32 = Python      : {summary['parity_with_python']:.4f} (should be 1.0000)")
    print(f"Inference (ESP32)   : median {i_['median']:.0f} us | p95 {i_['p95']:.0f} | p99 {i_['p99']:.0f} | max {i_['max']:.0f} us")
    print(f"Round trip (Pi)     : median {r_['median']:.2f} ms | p95 {r_['p95']:.2f} | p99 {r_['p99']:.2f} | max {r_['max']:.2f} ms")
    print(f"  of which serial transfer at {a.baud} baud ~ {summary['serial_transfer_ms_estimate']:.1f} ms")
    print("Wrote esp32_timing_results.csv and esp32_timing_summary.json in", HERE)


if __name__ == "__main__":
    main()
