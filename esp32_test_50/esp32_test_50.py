"""
Send the 50 test readings to the ESP32 and compare its labels with the expected ones.

Works with the label-only sketch (uav_classifier_label_only.ino), which replies with
just NORMAL / CONSTRAINED / SUSPICIOUS for each line it receives.

Put this file next to esp32_test_50.csv (e.g. in C:\\uav_eval_v2\\data\\esp32_test_50\\).
Close the Arduino Serial Monitor first, then run:

    py -3.13 -m pip install pyserial pandas
    py -3.13 esp32_test_50.py COM5

Saves esp32_test_50_results.csv next to this script.
"""
import os
import sys
import time

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
FEATURES = [
    "packet_rate_hz", "packet_size_bytes", "latency_ms", "packet_loss_pct",
    "vehicle_speed_mps", "altitude_m", "altitude_change_mps",
    "mode_switches_last_5s", "auth_failure_flag", "anomaly_score",
    "packet_type", "flight_mode", "gps_status",
]
LABELS = ("NORMAL", "CONSTRAINED", "SUSPICIOUS")


def main():
    if len(sys.argv) < 2:
        sys.exit("Usage: py -3.13 esp32_test_50.py COM5")
    port = sys.argv[1]
    try:
        import serial
    except ImportError:
        sys.exit("pyserial is missing:  py -3.13 -m pip install pyserial")

    tests = pd.read_csv(os.path.join(HERE, "esp32_test_50.csv"), dtype=str)

    ser = serial.Serial(port, 115200, timeout=3)
    time.sleep(3)                 # ESP32 restarts when the port opens; let it boot
    ser.reset_input_buffer()

    got = []
    print(f"{'No':>3}  {'Expected':<12} {'ESP32':<12} Result")
    print("-" * 40)
    for _, r in tests.iterrows():
        ser.write((",".join(r[f] for f in FEATURES) + "\n").encode())
        reply = "NO_REPLY"
        for _ in range(5):        # skip any stray blank lines
            line = ser.readline().decode(errors="ignore").strip()
            if line in LABELS or line.startswith("ERR"):
                reply = line
                break
        got.append(reply)
        ok = "PASS" if reply == r["expected_label"] else "FAIL"
        print(f"{r['test_no']:>3}  {r['expected_label']:<12} {reply:<12} {ok}")
    ser.close()

    tests["esp32_label"] = got
    tests["match"] = tests["esp32_label"] == tests["expected_label"]
    tests.to_csv(os.path.join(HERE, "esp32_test_50_results.csv"), index=False)

    n_ok = int(tests["match"].sum())
    print("-" * 40)
    print(f"Correct: {n_ok} / {len(tests)}  ({n_ok / len(tests) * 100:.1f} %)")
    print("\nConfusion (rows = expected, columns = ESP32):")
    print(pd.crosstab(tests["expected_label"], tests["esp32_label"]))
    print(f"\nSaved {os.path.join(HERE, 'esp32_test_50_results.csv')}")


if __name__ == "__main__":
    main()
