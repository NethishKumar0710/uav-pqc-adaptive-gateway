"""
Test the model running ON the ESP32
===================================
Sends recorded feature rows to the ESP32 over USB serial, reads back its
predictions, and checks them against the Python model and the true labels.

Needs:  py -3.13 -m pip install pyserial pandas
Usage (inside C:\\uav_eval_v2, ESP32 plugged in, sketch uploaded, Serial Monitor CLOSED):
    py -3.13 esp32_serial_test.py COM5              # all rows
    py -3.13 esp32_serial_test.py COM5 --limit 300  # quicker: 300 evenly spaced rows

Saves:
    results\\esp32_export\\esp32_test_results.csv   one line per row sent
    results\\esp32_export\\esp32_test_summary.txt   agreement, accuracy, timing

Important: these rows were also used to train the final model, so the label
accuracy here mainly proves the ESP32 reproduces the model. The honest estimate
for unseen data is the cross-validated accuracy in export_report.txt.
"""
import os
import sys
import json
import time
import argparse

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
EXPORT = os.path.join(HERE, "results", "esp32_export")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("port", help="ESP32 serial port, e.g. COM5")
    ap.add_argument("--limit", type=int, default=0, help="send only N evenly spaced rows")
    ap.add_argument("--baud", type=int, default=115200)
    args = ap.parse_args()

    try:
        import serial
    except ImportError:
        sys.exit("pyserial is missing:  py -3.13 -m pip install pyserial")

    info = json.load(open(os.path.join(EXPORT, "model_info.json")))
    feats, classes = info["feature_order"], info["classes"]
    rows = pd.read_csv(os.path.join(EXPORT, "test_rows.csv"))
    if args.limit and args.limit < len(rows):
        rows = rows.iloc[[round(i * (len(rows) - 1) / (args.limit - 1)) for i in range(args.limit)]]
    rows = rows.reset_index(drop=True)

    print(f"Model on ESP32 should be: {info['model']}, features '{info['feature_set']}'")
    print(f"Sending {len(rows)} rows to {args.port} ...")
    ser = serial.Serial(args.port, args.baud, timeout=3)
    time.sleep(3)                       # ESP32 restarts when the port opens; let it boot
    ser.reset_input_buffer()

    preds, times, probs = [], [], []
    for i, r in rows.iterrows():
        ser.write((",".join(str(r[f]) for f in feats) + "\n").encode())
        pred, us, p = "NO_REPLY", None, [None] * len(classes)
        for _ in range(5):
            line = ser.readline().decode(errors="ignore").strip()
            if line.startswith("PRED,"):
                parts = line.split(",")
                pred, us = parts[1], int(parts[2])
                p = [float(v) for v in parts[3:3 + len(classes)]]
                break
            if line.startswith("ERR"):
                pred = line
                break
        preds.append(pred)
        times.append(us)
        probs.append(p)
        if (i + 1) % 250 == 0:
            print(f"  {i + 1}/{len(rows)} sent")
    ser.close()

    rows["esp32_prediction"] = preds
    rows["esp32_time_us"] = times
    for k, c in enumerate(classes):
        rows[f"esp32_p_{c.lower()}"] = [pp[k] for pp in probs]
    rows.to_csv(os.path.join(EXPORT, "esp32_test_results.csv"), index=False)

    n = len(rows)
    agree = (rows.esp32_prediction == rows.python_prediction).mean()
    acc = (rows.esp32_prediction == rows.label).mean()
    t = rows.esp32_time_us.dropna()
    cm = pd.crosstab(rows.label, rows.esp32_prediction).reindex(index=classes, fill_value=0)
    lines = [
        "ESP32 on-device test",
        "====================",
        f"Port / rows sent      : {args.port} / {n}",
        f"ESP32 = Python model  : {agree:.4f}  (should be 1.0000)",
        f"Accuracy vs true label: {acc:.4f}  (training rows - see note in the script)",
        f"Inference time        : avg {t.mean():.0f} us, max {t.max():.0f} us" if len(t) else
        "Inference time        : no replies received",
        f"No reply / errors     : {(~rows.esp32_prediction.isin(classes)).sum()}",
        "",
        "Confusion (rows = true label, columns = ESP32 prediction):",
        cm.to_string(),
    ]
    with open(os.path.join(EXPORT, "esp32_test_summary.txt"), "w") as fh:
        fh.write("\n".join(lines) + "\n")
    print("\n" + "\n".join(lines))
    if agree < 1.0:
        print("\nNot 100% equal: check that the sketch was uploaded AFTER the last export.")


if __name__ == "__main__":
    main()
