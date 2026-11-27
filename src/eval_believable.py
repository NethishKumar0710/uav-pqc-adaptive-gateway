"""
Believable evaluation of the UAV link classifier (separate from C:\\uav_data).
------------------------------------------------------------------------------
Uses the same recorded CSVs (copied to .\\data) and the same model settings as
train_collected.py, but tests the model much harder:

  1. Run-grouped 5-fold cross-validation   (mean +- std, not one lucky split)
  2. Cross-session test                     (train on one recording session, test on the other)
  3. Feature ablations                      (remove the "giveaway" features)
  4. Hard subsets of the real data          (mild CONSTRAINED rows, stealthy SUSPICIOUS rows)

No outlier capping is done (trees don't need it), so no statistics from the
test rows leak into training.

Run:  py -3.13 eval_believable.py
"""
import os
import glob
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")
OUT = os.path.join(HERE, "results")
os.makedirs(OUT, exist_ok=True)

SEED = 42
CLASSES = ["NORMAL", "CONSTRAINED", "SUSPICIOUS"]
TRIM_START, TRIM_END = 4, 2                     # same trimming as build_dataset.py
NUMERIC = ["packet_rate_hz", "packet_size_bytes", "latency_ms", "packet_loss_pct",
           "vehicle_speed_mps", "altitude_m", "altitude_change_mps",
           "mode_switches_last_5s", "auth_failure_flag", "anomaly_score"]
CATEGORICAL = ["packet_type", "flight_mode", "gps_status"]
ALL_FEATURES = NUMERIC + CATEGORICAL            # cpu/ram left out, as in the main run
NORMAL_MODES = {"LOITER", "TAKEOFF", "LAND", "RTL"}   # modes seen in real NORMAL flights

FEATURE_SETS = {
    "All features (as before)": ALL_FEATURES,
    "No latency_ms": [f for f in ALL_FEATURES if f != "latency_ms"],
    "No mode features": [f for f in ALL_FEATURES
                         if f not in ("flight_mode", "mode_switches_last_5s")],
    "No latency + no mode": [f for f in ALL_FEATURES
                             if f not in ("latency_ms", "flight_mode", "mode_switches_last_5s")],
}


def models():
    return {
        "Decision Tree": DecisionTreeClassifier(max_depth=6, min_samples_leaf=5,
                                                random_state=SEED),
        "Random Forest": RandomForestClassifier(n_estimators=15, max_depth=6,
                                                min_samples_leaf=5, random_state=SEED),
    }


# ---------------------------------------------------------------- load
# Same loader + category codes as export_to_esp32.py, so the model tested here is
# encoded exactly like the one that runs on the ESP32 (only real PX4 SITL recordings).
from export_to_esp32 import load_data, build_categories, encode

df = load_data(verbose=True)

# session A / B: NORMAL+CONSTRAINED come from two sessions; SUSPICIOUS from one,
# so its 20 segments are split in time: segments 1-10 -> A, 11-20 -> B
def session_of(row):
    parts = row.run_id.split("_")
    if row.label == "SUSPICIOUS":
        return "A" if int(parts[3]) <= 10 else "B"
    return "A" if parts[2] == "135638" else "B"

df["session"] = df.apply(session_of, axis=1)

X_all = encode(df, ALL_FEATURES, build_categories(df))
y = df["label"].map({c: i for i, c in enumerate(CLASSES)}).values
groups = df["run_id"].values

# hard subsets of REAL rows
mild_constrained = (df.label == "CONSTRAINED") & (df.latency_ms < 100)
stealthy_suspicious = ((df.label == "SUSPICIOUS") & (df.mode_switches_last_5s == 0)
                       & df.flight_mode.isin(NORMAL_MODES))

lines = []
def say(s=""):
    print(s)
    lines.append(s)

say(f"Rows after trimming: {len(df)}  |  runs: {df.run_id.nunique()}")
say(df.groupby(["label", "session"]).run_id.nunique().unstack().to_string())
say(f"Hard subsets: mild CONSTRAINED (latency < 100 ms) = {mild_constrained.sum()} rows, "
    f"stealthy SUSPICIOUS (no mode switch, normal mode) = {stealthy_suspicious.sum()} rows")
say()

# ---------------------------------------------------------------- 1+3+4: grouped CV
cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
folds = list(cv.split(X_all, y, groups))
rows = []
for fs_name, feats in FEATURE_SETS.items():
    for m_name in models():
        accs, f1s = [], []
        oof = np.full(len(y), -1)
        for tr, te in folds:
            m = models()[m_name].fit(X_all.iloc[tr][feats], y[tr])
            p = m.predict(X_all.iloc[te][feats])
            oof[te] = p
            accs.append(accuracy_score(y[te], p))
            f1s.append(f1_score(y[te], p, average="macro"))
        susp = y == CLASSES.index("SUSPICIOUS")
        rows.append({
            "test": "5-fold by run", "features": fs_name, "model": m_name,
            "accuracy": np.mean(accs), "acc_std": np.std(accs),
            "macro_f1": np.mean(f1s), "f1_std": np.std(f1s),
            "attack_recall": (oof[susp] == y[susp]).mean(),
            "mild_constrained_recall": (oof[mild_constrained] == y[mild_constrained]).mean(),
            "stealthy_attack_recall": (oof[stealthy_suspicious] == y[stealthy_suspicious]).mean(),
        })
        if fs_name == "All features (as before)" and m_name == "Random Forest":
            cm_cv = confusion_matrix(y, oof, labels=range(3))
        if fs_name == "No latency + no mode" and m_name == "Random Forest":
            cm_hard = confusion_matrix(y, oof, labels=range(3))

# ---------------------------------------------------------------- 2: cross-session
for fs_name in ["All features (as before)", "No latency + no mode"]:
    feats = FEATURE_SETS[fs_name]
    for m_name in models():
        accs, f1s = [], []
        for train_s, test_s in [("A", "B"), ("B", "A")]:
            tr = (df.session == train_s).values
            te = (df.session == test_s).values
            m = models()[m_name].fit(X_all[tr][feats], y[tr])
            p = m.predict(X_all[te][feats])
            accs.append(accuracy_score(y[te], p))
            f1s.append(f1_score(y[te], p, average="macro"))
        rows.append({"test": "cross-session", "features": fs_name, "model": m_name,
                     "accuracy": np.mean(accs), "acc_std": np.std(accs),
                     "macro_f1": np.mean(f1s), "f1_std": np.std(f1s)})

res = pd.DataFrame(rows)
res.to_csv(os.path.join(OUT, "believable_results.csv"), index=False)

pd.set_option("display.width", 200)
fmt = res.copy()
for c in ["accuracy", "macro_f1", "attack_recall", "mild_constrained_recall",
          "stealthy_attack_recall"]:
    fmt[c] = fmt[c].map(lambda v: "" if pd.isna(v) else f"{v:.3f}")
fmt["accuracy"] = fmt["accuracy"] + " +- " + res["acc_std"].map(lambda v: f"{v:.3f}")
fmt["macro_f1"] = fmt["macro_f1"] + " +- " + res["f1_std"].map(lambda v: f"{v:.3f}")
say(fmt.drop(columns=["acc_std", "f1_std"]).to_string(index=False))
say()
say("Random Forest, all features, 5-fold out-of-fold confusion matrix:")
say(pd.DataFrame(cm_cv, index=CLASSES, columns=CLASSES).to_string())
say()
say("Random Forest, no latency + no mode, 5-fold out-of-fold confusion matrix:")
say(pd.DataFrame(cm_hard, index=CLASSES, columns=CLASSES).to_string())

with open(os.path.join(OUT, "believable_summary.txt"), "w") as fh:
    fh.write("\n".join(lines) + "\n")

# ---------------------------------------------------------------- chart
cv_rf = res[(res.test == "5-fold by run") & (res.model == "Random Forest")]
fig, ax = plt.subplots(figsize=(9, 4.5))
x = np.arange(len(cv_rf))
ax.bar(x - 0.2, cv_rf.macro_f1, 0.4, yerr=cv_rf.f1_std, label="Macro F1 (all rows)", capsize=3)
ax.bar(x + 0.2, cv_rf.stealthy_attack_recall, 0.4, label="Recall on stealthy attacks")
ax.set_xticks(x)
ax.set_xticklabels(cv_rf.features, rotation=12)
ax.set_ylim(0, 1.05)
ax.set_title("Random Forest, 5-fold grouped by run")
ax.legend(loc="lower left")
fig.tight_layout()
fig.savefig(os.path.join(OUT, "believable_scores.png"), dpi=150)
print(f"\nSaved results to {OUT}")
