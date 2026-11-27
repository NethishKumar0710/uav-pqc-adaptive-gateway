"""Revision analyses for the classifier (reviewer comments 9, 10, 11, 19, 20).
Same data, trimming, folds and held-out split as the paper (eval_believable.py / train_uav_classifier.py)."""
import json, warnings
import numpy as np, pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix
from lightgbm import LGBMClassifier
from xgboost import XGBClassifier
from common import *
from train_uav_classifier import heldout_split
warnings.filterwarnings("ignore")

df = load_data()
y = df.label.map({c: i for i, c in enumerate(CLASSES)}).values
FOLDS = folds(df, y)
tr_h, te_h = heldout_split(df)
S = 2  # SUSPICIOUS index
ALL = FEATURE_SETS["all"]
CONST = ["auth_failure_flag", "anomaly_score", "packet_type"]   # never/hardly change
NUM_KEEP = [f for f in NUMERIC if f not in CONST]

# ---------------------------------------------------------------- temporal (causal) features
LAGF = ["packet_rate_hz", "packet_size_bytes", "latency_ms", "packet_loss_pct",
        "vehicle_speed_mps", "altitude_change_mps"]
def add_temporal(d):
    d = d.copy()
    g = d.groupby("run_id")
    for f in LAGF:
        d[f + "_mean3"] = g[f].transform(lambda s: s.rolling(3, min_periods=1).mean())
        d[f + "_std3"] = g[f].transform(lambda s: s.rolling(3, min_periods=1).std()).fillna(0)
        d[f + "_d1"] = g[f].diff().fillna(0)
    return d
# temporal features are computed on the UNTRIMMED stream (so trimmed rows still feed the window),
# then the same trimming is applied, keeping row order identical to df.
U = add_temporal(load_untrimmed())
U = U[~U.trimmed_out].reset_index(drop=True)
assert (U.run_id.values == df.run_id.values).all() and (U.timestamp.values == df.timestamp.values).all()
TEMP = [c for c in U.columns if c.endswith(("_mean3", "_std3", "_d1"))]

cats = build_categories(df)
def X_ordinal(feats, d=df):
    return encode(d, [f for f in feats if f in NUMERIC + CATEGORICAL], cats).reset_index(drop=True)
def X_onehot(feats, d=df):
    num = [f for f in feats if f in NUMERIC]
    X = d[num].astype(np.float32).reset_index(drop=True)
    for c in [f for f in feats if f in CATEGORICAL]:
        X = pd.concat([X, pd.get_dummies(pd.Categorical(d[c], categories=cats[c]), prefix=c).astype(np.float32)
                      .reset_index(drop=True)], axis=1)
    return X

# ---------------------------------------------------------------- threshold-rule baseline
class ThresholdRules:
    """Three hand-style rules with thresholds tuned on the training fold:
       SUSPICIOUS if mode_switches_last_5s >= m  or  packet_rate_hz >= r
       else CONSTRAINED if latency_ms >= a  or  packet_loss_pct >= b
       else NORMAL."""
    def fit(self, X, y):
        best = (-1, None)
        q = lambda s, qs: np.unique(np.quantile(s, qs))
        for m in [1, 2, 3, 5]:
            for r in q(X.packet_rate_hz, np.linspace(.5, .99, 12)):
                for a in q(X.latency_ms, np.linspace(.3, .9, 10)):
                    for b in q(X.packet_loss_pct, np.linspace(.5, .95, 8)):
                        p = self._pred(X, m, r, a, b)
                        acc = (p == y).mean()
                        if acc > best[0]:
                            best = (acc, (m, r, a, b))
        self.t = best[1]
        return self
    @staticmethod
    def _pred(X, m, r, a, b):
        p = np.zeros(len(X), int)
        p[(X.latency_ms.values >= a) | (X.packet_loss_pct.values >= b)] = 1
        p[(X.mode_switches_last_5s.values >= m) | (X.packet_rate_hz.values >= r)] = 2
        return p
    def predict(self, X):
        return self._pred(X, *self.t)

def rf():  return make_model("rf")
def dt():  return make_model("dt")
def lgb(): return LGBMClassifier(n_estimators=100, max_depth=4, num_leaves=15, learning_rate=0.1,
                                 min_child_samples=5, random_state=SEED, verbose=-1)
def xgb(): return XGBClassifier(n_estimators=100, max_depth=4, learning_rate=0.1, random_state=SEED,
                                tree_method="hist", eval_metric="mlogloss")

CANDIDATES = {
    # name: (model factory, X)
    "Threshold rules (3 rules)":           (ThresholdRules, X_ordinal(["packet_rate_hz", "latency_ms", "packet_loss_pct", "mode_switches_last_5s"])),
    "Decision Tree, 13 features":          (dt,  X_ordinal(ALL)),
    "RF, 13 features (deployed)":          (rf,  X_ordinal(ALL)),
    "RF, 10 features (constants removed)": (rf,  X_ordinal([f for f in ALL if f not in CONST])),
    "RF, 10 features, one-hot":            (rf,  X_onehot([f for f in ALL if f not in CONST])),
    "RF, no mode features":                (rf,  X_ordinal(FEATURE_SETS["no_mode"])),
    "RF, no latency":                      (rf,  X_ordinal(FEATURE_SETS["no_latency"])),
    "RF, no latency, no mode":             (rf,  X_ordinal(FEATURE_SETS["no_latency_no_mode"])),
    "RF + last-3-s features":              (rf,  pd.concat([X_ordinal([f for f in ALL if f not in CONST]),
                                                            U[TEMP].astype(np.float32)], axis=1)),
    "LightGBM, 13 features":               (lgb, X_ordinal(ALL)),
    "XGBoost, 13 features":                (xgb, X_ordinal(ALL)),
}

atk = df.run_id.map(attack_type).values
def metrics(yt, p, idx=None):
    a = atk if idx is None else atk[idx]
    nonS = yt != S
    out = {"accuracy": accuracy_score(yt, p), "macro_f1": f1_score(yt, p, average="macro"),
           "susp_recall": (p[yt == S] == S).mean(),
           "false_alarm": (p[nonS] == S).mean(),          # non-attack seconds flagged SUSPICIOUS
           "constrained_recall": (p[yt == 1] == 1).mean()}
    for t in ("spoof", "mode", "flood", "mixed"):
        out["recall_" + t] = (p[a == t] == S).mean()
    return out

rows, oofs = [], {}
for name, (fac, X) in CANDIDATES.items():
    oof = np.full(len(y), -1); accs = []; f1s = []
    for tr, te in FOLDS:
        m = fac().fit(X.iloc[tr], y[tr]); p = np.asarray(m.predict(X.iloc[te])).astype(int).ravel()
        oof[te] = p; accs.append(accuracy_score(y[te], p)); f1s.append(f1_score(y[te], p, average="macro"))
    oofs[name] = oof
    r = {"model": name, "cv_acc_mean": np.mean(accs), "cv_acc_std": np.std(accs),
         "cv_f1_mean": np.mean(f1s), "cv_f1_std": np.std(f1s)}
    r.update({"oof_" + k: v for k, v in metrics(y, oof).items()})
    m = fac().fit(X.iloc[tr_h], y[tr_h]); ph = np.asarray(m.predict(X.iloc[te_h])).astype(int).ravel()
    r.update({"heldout_" + k: v for k, v in metrics(y[te_h], ph, te_h).items()})
    rows.append(r)
    print(f"{name:38s} CV {r['cv_acc_mean']:.3f}±{r['cv_acc_std']:.3f}  heldout {r['heldout_accuracy']:.3f}  "
          f"susp-rec {r['oof_susp_recall']:.3f}  FA {r['oof_false_alarm']:.4f}  spoof(ho) {r['heldout_recall_spoof']:.2f}")
res = pd.DataFrame(rows)
res.to_csv("results_rev/ml_candidates.csv", index=False)

# ---------------------------------------------------------------- selection rule (comment 10)
# fixed in advance: highest out-of-fold SUSPICIOUS recall with false-alarm rate <= 1 %;
# ties (within 0.5 pt) broken by the smaller model (ESP32 memory).
ok = res[res.oof_false_alarm <= 0.01].sort_values("oof_susp_recall", ascending=False)
print("\nSelection rule: max OOF suspicious recall s.t. OOF false alarms <= 1%")
print(ok[["model", "oof_susp_recall", "oof_false_alarm", "cv_acc_mean", "heldout_accuracy"]].to_string(index=False))
print("Excluded (false alarms > 1%):")
print(res[res.oof_false_alarm > 0.01][["model", "oof_susp_recall", "oof_false_alarm"]].to_string(index=False))

# ---------------------------------------------------------------- detection delay (comment 9)
Uall = load_untrimmed()
_, pred_u = oof_predict(df, "all", "rf", untrimmed=Uall)
Uall["pred"] = pred_u
att = Uall[Uall.label == "SUSPICIOUS"].copy()
d_rows = []
for rid, g in att.groupby("run_id"):
    g = g.sort_values("pos")
    hit = g[g.pred == S]
    d_rows.append({"run_id": rid, "type": attack_type(rid),
                   "first_flag_s": int(hit.pos.iloc[0]) if len(hit) else np.nan,
                   "first_flag_after_trim_s": int(hit[hit.pos >= TRIM_START].pos.iloc[0]) if (hit.pos >= TRIM_START).any() else np.nan,
                   "flagged_share_untrimmed": (g.pred == S).mean()})
dd = pd.DataFrame(d_rows)
dd.to_csv("results_rev/detection_delay.csv", index=False)
print("\nDetection delay (seconds from the first logged second of the attack run; untrimmed; OOF RF):")
print(dd.groupby("type").first_flag_s.agg(["count", "median", "max"]).to_string())
print("all runs: median", dd.first_flag_s.median(), "max", dd.first_flag_s.max(), " never:", dd.first_flag_s.isna().sum())
# false alarms in the untrimmed non-attack seconds
na = Uall[Uall.label != "SUSPICIOUS"]
print("False alarms on untrimmed non-attack seconds:", int((na.pred == S).sum()), "of", len(na))

json.dump({"detection": dd.to_dict(orient="records")}, open("results_rev/detection.json", "w"), indent=1)
