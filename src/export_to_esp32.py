"""
Train the final UAV link-state model and convert it to C for the ESP32
======================================================================
Uses the same data (.\\data), trimming and model settings as eval_believable.py.
Trains ONE final model on all recorded runs and writes it as plain C code that
an ESP32 can run with no ML library.

Outputs
  esp32\\uav_classifier\\uav_model.h          the model in C (include it in the sketch)
  results\\esp32_export\\export_report.txt     what was exported + verification
  results\\esp32_export\\model_info.json       feature order, category codes, classes
  results\\esp32_export\\test_rows.csv         rows the PC test script sends to the ESP32

Run (Windows, inside C:\\uav_eval_v2):
    py -3.13 export_to_esp32.py                       # Random Forest, all features (default)
    py -3.13 export_to_esp32.py --model dt            # Decision Tree instead
    py -3.13 export_to_esp32.py --features no_latency_no_mode
After re-exporting, re-upload the sketch to the ESP32.

How the C code works: every tree becomes nested if/else on x[0..n-1]; each leaf
adds the tree's class probabilities to a score array; the class with the highest
total score wins. This is exactly how scikit-learn's Random Forest predicts
(soft voting), so the ESP32 gives the same answer as Python.
"""
import os
import glob
import json
import shutil
import argparse
import subprocess
from datetime import datetime

import numpy as np
import pandas as pd
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import accuracy_score, f1_score

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")
OUT = os.path.join(HERE, "results", "esp32_export")
SKETCH_DIR = os.path.join(HERE, "esp32", "uav_classifier")
HEADER = os.path.join(SKETCH_DIR, "uav_model.h")

SEED = 42
CLASSES = ["NORMAL", "CONSTRAINED", "SUSPICIOUS"]           # same order as eval_believable.py
TRIM_START, TRIM_END = 4, 2
NUMERIC = ["packet_rate_hz", "packet_size_bytes", "latency_ms", "packet_loss_pct",
           "vehicle_speed_mps", "altitude_m", "altitude_change_mps",
           "mode_switches_last_5s", "auth_failure_flag", "anomaly_score"]
CATEGORICAL = ["packet_type", "flight_mode", "gps_status"]
ALL = NUMERIC + CATEGORICAL
FEATURE_SETS = {
    "all": ALL,
    "no_latency": [f for f in ALL if f != "latency_ms"],
    "no_mode": [f for f in ALL if f not in ("flight_mode", "mode_switches_last_5s")],
    "no_latency_no_mode": [f for f in ALL if f not in
                           ("latency_ms", "flight_mode", "mode_switches_last_5s")],
}
# category lists always contain these, so the ESP32 knows every PX4 mode/fix it may see
KNOWN_CATEGORIES = {
    "packet_type": ["ATTITUDE", "GLOBAL_POSITION_INT", "HIGHRES_IMU", "NONE"],
    "flight_mode": ["ALTCTL", "LAND", "LOITER", "MANUAL", "MISSION", "OFFBOARD",
                    "POSCTL", "RTL", "TAKEOFF", "UNKNOWN"],
    "gps_status": ["2D_FIX", "3D_FIX", "NO_FIX", "NO_GPS", "UNKNOWN"],
}


def make_model(kind):
    if kind == "dt":
        return DecisionTreeClassifier(max_depth=6, min_samples_leaf=5, random_state=SEED)
    return RandomForestClassifier(n_estimators=15, max_depth=6, min_samples_leaf=5,
                                  random_state=SEED)


def load_data(verbose=False):
    """Load ONLY the PX4 SITL recordings in .\\data (files named <label>_auto_<session>.csv,
    written by the logger). Anything else (e.g. a synthetic CSV) is refused, so no
    synthetic data can end up in training."""
    frames = []
    for f in sorted(glob.glob(os.path.join(DATA, "*_auto_*.csv"))):
        d = pd.read_csv(f)
        missing = {"timestamp", "run_id", "label"} - set(d.columns)
        if missing:
            raise SystemExit(f"{os.path.basename(f)} is not a simulator recording "
                             f"(missing columns {sorted(missing)}) - refusing to train on it")
        d["source_file"] = os.path.basename(f)
        frames.append(d)
    if not frames:
        raise SystemExit(f"No *_auto_*.csv files found in {DATA}")
    others = [os.path.basename(f) for f in glob.glob(os.path.join(DATA, "*.csv"))
              if "_auto_" not in os.path.basename(f)]
    if others and verbose:
        print(f"Ignoring non-recording CSVs in data\\: {', '.join(others)}")
    df = pd.concat(frames, ignore_index=True)
    df["label"] = df["label"].astype(str).str.strip().str.upper()
    df = df[df["label"].isin(CLASSES)]
    # fillna first: on newer pandas astype(str) keeps NaN as NaN, which would skip
    # the UNKNOWN fallback; an empty text cell becomes UNKNOWN instead
    for c in CATEGORICAL:
        empty = "NONE" if c == "packet_type" else "UNKNOWN"   # NONE = no packets that second
        df[c] = df[c].fillna(empty).astype(str).str.strip().str.upper()
        df.loc[df[c].isin(["", "NAN"]), c] = empty
        if c != "packet_type":
            df.loc[df[c] == "NONE", c] = "UNKNOWN"
    # the ESP32 C code cannot handle NaN, so a row with a missing number is dropped
    num = [n for n in NUMERIC if n in df.columns]
    df[num] = df[num].apply(pd.to_numeric, errors="coerce")
    bad = df[num].isna().any(axis=1)
    if bad.any():
        print(f"Dropped {int(bad.sum())} rows with missing/non-numeric values")
        df = df[~bad]
    df = df.sort_values(["run_id", "timestamp"]).reset_index(drop=True)
    pos = df.groupby("run_id").cumcount()
    size = df.groupby("run_id")["run_id"].transform("size")
    return df[(pos >= TRIM_START) & (pos < size - TRIM_END)].reset_index(drop=True)


def build_categories(df):
    """Fixed, alphabetical code list per categorical feature (data values + known PX4 values)."""
    cats = {}
    for c in CATEGORICAL:
        cats[c] = sorted(set(df[c].unique()) | set(KNOWN_CATEGORIES[c]))
    return cats


def encode(df, feats, cats):
    X = df[feats].copy()
    for c in CATEGORICAL:
        if c in feats:
            lookup = {v: i for i, v in enumerate(cats[c])}
            fallback = lookup.get("UNKNOWN", len(cats[c]) - 1)
            X[c] = X[c].map(lambda v: lookup.get(v, fallback))
    return X.astype(np.float32)


# ------------------------------------------------------------------ C generation
def c_num(v):
    """A C double literal that always has a decimal point (1 -> 1.0)."""
    t = f"{v:.17g}"
    return t if any(ch in t for ch in ".e") else t + ".0"


def tree_to_c(tree, fn_name, n_classes):
    t = tree.tree_
    lines = [f"static void {fn_name}(const float *x, double *score) {{"]

    def leaf_probs(node):
        v = t.value[node][0].astype(float)
        s = v.sum()
        return v / s if s > 0 else v

    def walk(node, depth):
        pad = "    " * depth
        if t.children_left[node] == -1:            # leaf
            p = leaf_probs(node)
            adds = " ".join(f"score[{k}] += {c_num(p[k])};" for k in range(n_classes) if p[k] > 0)
            lines.append(f"{pad}{adds}")
            return
        f, thr = t.feature[node], t.threshold[node]
        # compare in double, exactly like scikit-learn (float32 input vs float64 threshold)
        lines.append(f"{pad}if ((double)x[{f}] <= {c_num(thr)}) {{")
        walk(t.children_left[node], depth + 1)
        lines.append(f"{pad}}} else {{")
        walk(t.children_right[node], depth + 1)
        lines.append(f"{pad}}}")

    walk(0, 1)
    lines.append("}")
    return "\n".join(lines)


def write_header(model, kind, feats, cats, path, info, demo_rows):
    trees = model.estimators_ if kind == "rf" else [model]
    n_classes = len(CLASSES)
    parts = [
        "// ======================================================================",
        "// UAV link-state classifier - generated by export_to_esp32.py",
        f"// Generated: {info['generated']}",
        f"// Model: {info['model']}  |  features: {info['feature_set']} ({len(feats)})",
        f"// Trained on {info['train_rows']} rows from {info['train_runs']} runs",
        "// DO NOT EDIT BY HAND - re-run export_to_esp32.py instead.",
        "// ======================================================================",
        "#pragma once",
        "#include <stdint.h>",
        "#include <string.h>",
        "",
        f"#define UAV_N_FEATURES {len(feats)}",
        f"#define UAV_N_CLASSES {n_classes}",
        "",
        "// Input order: x[i] must hold this feature",
        "static const char *UAV_FEATURE_NAMES[UAV_N_FEATURES] = {",
        "    " + ", ".join(f'"{f}"' for f in feats),
        "};",
        "",
        "static const char *UAV_CLASS_NAMES[UAV_N_CLASSES] = {",
        "    " + ", ".join(f'"{c}"' for c in CLASSES),
        "};",
        "",
        "// Text categories -> numbers (index in these lists)",
    ]
    for c in CATEGORICAL:
        lst = cats[c]
        parts += [f"#define UAV_N_{c.upper()} {len(lst)}",
                  f"static const char *UAV_{c.upper()}[UAV_N_{c.upper()}] = {{",
                  "    " + ", ".join(f'"{v}"' for v in lst), "};"]
    parts += [
        "",
        "// Returns the code of `text` in `table`, or `fallback` if not found.",
        "static float uav_encode(const char *text, const char **table, int n, int fallback) {",
        "    for (int i = 0; i < n; i++) if (strcmp(text, table[i]) == 0) return (float)i;",
        "    return (float)fallback;",
        "}",
        "",
    ]
    for i, tr in enumerate(trees):
        parts.append(tree_to_c(tr, f"uav_tree_{i}", n_classes))
        parts.append("")
    parts += [
        "// Predict the class index (0 = NORMAL, 1 = CONSTRAINED, 2 = SUSPICIOUS).",
        "// If `scores_out` is not NULL it receives the averaged class probabilities.",
        "static int uav_predict(const float *x, float *scores_out) {",
        "    double score[UAV_N_CLASSES] = {0};",
    ]
    parts += [f"    uav_tree_{i}(x, score);" for i in range(len(trees))]
    parts += [
        "    int best = 0;",
        "    for (int k = 1; k < UAV_N_CLASSES; k++) if (score[k] > score[best]) best = k;",
        "    if (scores_out) {",
        f"        for (int k = 0; k < UAV_N_CLASSES; k++) scores_out[k] = (float)(score[k] / {len(trees)}.0);",
        "    }",
        "    return best;",
        "}",
        "",
        "// Example rows (real recorded seconds, one per class) for the sketch's start-up self-test",
        f"#define UAV_N_DEMO {len(demo_rows)}",
        "static const char *UAV_DEMO_EXPECTED[UAV_N_DEMO] = {",
        "    " + ", ".join(f'"{lab}"' for lab, _ in demo_rows),
        "};",
        "static const char *UAV_DEMO_ROWS[UAV_N_DEMO] = {",
    ] + [f'    "{line}",' for _, line in demo_rows] + [
        "};",
        "",
        "static const char *uav_label(int idx) {",
        "    return (idx >= 0 && idx < UAV_N_CLASSES) ? UAV_CLASS_NAMES[idx] : \"?\";",
        "}",
        "",
    ]
    with open(path, "w", newline="\n") as fh:
        fh.write("\n".join(parts))


def try_compile_check(header, X, expected, tmpdir):
    """If a C++ compiler (g++) is installed, compile the header and compare with Python."""
    gpp = shutil.which("g++")
    if not gpp:
        return None, "skipped (no g++ found on this PC - the check was already run when the code was written)"
    os.makedirs(tmpdir, exist_ok=True)
    vec = os.path.join(tmpdir, "vectors.txt")
    np.savetxt(vec, np.column_stack([X.values, expected]), fmt="%.9g")
    src = os.path.join(tmpdir, "check.cpp")
    n = X.shape[1]
    with open(src, "w") as fh:
        fh.write(f'#include <cstdio>\n#include "{os.path.abspath(header).replace(os.sep, "/")}"\n'
                 "int main(int c, char**v){FILE*f=fopen(v[1],\"r\");float x[%d];float e;int n=0,ok=0;\n"
                 % n +
                 "while(1){for(int i=0;i<%d;i++) if(fscanf(f,\"%%f\",&x[i])!=1) goto done;\n" % n +
                 "fscanf(f,\"%f\",&e); ok += (uav_predict(x,0)==(int)e); n++;}\n"
                 "done: printf(\"%d %d\\n\",ok,n); return 0;}\n")
    exe = os.path.join(tmpdir, "check.exe" if os.name == "nt" else "check")
    try:
        subprocess.run([gpp, "-O1", "-o", exe, src], check=True, capture_output=True)
        out = subprocess.run([exe, vec], check=True, capture_output=True, text=True).stdout.split()
        ok, n = int(out[0]), int(out[1])
        return ok / n, f"C code agrees with Python on {ok}/{n} rows"
    except Exception as e:  # compiler present but failed
        return None, f"compile check failed: {e}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["rf", "dt"], default="rf")
    ap.add_argument("--features", choices=list(FEATURE_SETS), default="all")
    args = ap.parse_args()

    os.makedirs(OUT, exist_ok=True)
    os.makedirs(SKETCH_DIR, exist_ok=True)

    df = load_data(verbose=True)
    feats = FEATURE_SETS[args.features]
    cats = build_categories(df)
    X = encode(df, feats, cats)
    y = df["label"].map({c: i for i, c in enumerate(CLASSES)}).values
    model_name = "Random Forest (15 trees, depth 6)" if args.model == "rf" else "Decision Tree (depth 6)"

    # 1) honest accuracy estimate for THIS configuration: 5-fold, grouped by run
    cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    accs, f1s = [], []
    for tr, te in cv.split(X, y, df["run_id"]):
        m = make_model(args.model).fit(X.iloc[tr], y[tr])
        p = m.predict(X.iloc[te])
        accs.append(accuracy_score(y[te], p))
        f1s.append(f1_score(y[te], p, average="macro"))

    # 2) final model on ALL runs -> this is what goes on the ESP32
    model = make_model(args.model).fit(X, y)
    py_pred = model.predict(X)

    info = {
        "generated": datetime.now().strftime("%Y-%m-%d %H:%M"),
        "model": model_name,
        "feature_set": args.features,
        "feature_order": feats,
        "classes": CLASSES,
        "categories": cats,
        "train_rows": int(len(df)),
        "train_runs": int(df["run_id"].nunique()),
        "cv_accuracy_mean": float(np.mean(accs)), "cv_accuracy_std": float(np.std(accs)),
        "cv_macro_f1_mean": float(np.mean(f1s)), "cv_macro_f1_std": float(np.std(f1s)),
    }
    demo_rows = []
    for k, c in enumerate(CLASSES):
        idx = np.where((y == k) & (py_pred == k))[0]
        row = df.iloc[idx[len(idx) // 2]]
        demo_rows.append((c, ",".join(str(row[f]) for f in feats)))
    write_header(model, args.model, feats, cats, HEADER, info, demo_rows)

    # 3) rows for the on-device test (one row per second of every run, raw text values)
    test_rows = df[feats + ["label", "run_id"]].copy()
    test_rows["python_prediction"] = [CLASSES[i] for i in py_pred]
    test_rows.to_csv(os.path.join(OUT, "test_rows.csv"), index=False)

    # 4) verify the C code (only if g++ exists on this PC)
    build_dir = os.path.join(OUT, "_build")
    agree, msg = try_compile_check(HEADER, X, py_pred, build_dir)
    shutil.rmtree(build_dir, ignore_errors=True)
    info["c_vs_python_check"] = msg
    with open(os.path.join(OUT, "model_info.json"), "w") as fh:
        json.dump(info, fh, indent=2)

    hdr_kb = os.path.getsize(HEADER) / 1024
    leaves = sum(e.get_n_leaves() for e in (model.estimators_ if args.model == "rf" else [model]))
    report = [
        "ESP32 export report",
        "===================",
        f"Generated        : {info['generated']}",
        f"Model            : {model_name}",
        f"Feature set      : {args.features} ({len(feats)} features)",
        f"Feature order    : {', '.join(feats)}",
        f"Trained on       : {info['train_rows']} rows, {info['train_runs']} runs (all recorded data)",
        f"Expected accuracy: {np.mean(accs):.3f} +- {np.std(accs):.3f}  (5-fold, grouped by run)",
        f"Expected macro F1: {np.mean(f1s):.3f} +- {np.std(f1s):.3f}",
        f"Total leaves     : {leaves}",
        f"Header file      : {os.path.relpath(HEADER, HERE)} ({hdr_kb:.0f} KB of source)",
        f"C vs Python      : {msg}",
        "",
        "Category codes sent to the ESP32 as text (the sketch converts them):",
    ] + [f"  {c}: {', '.join(f'{i}={v}' for i, v in enumerate(cats[c]))}" for c in CATEGORICAL]
    with open(os.path.join(OUT, "export_report.txt"), "w") as fh:
        fh.write("\n".join(report) + "\n")
    print("\n".join(report))
    print(f"\nNext: open {os.path.relpath(SKETCH_DIR, HERE)}\\uav_classifier.ino in Arduino IDE and upload.")


if __name__ == "__main__":
    main()
