"""Revised deployed model: RF (15 trees, depth 6) on 10 per-second features + 18 causal last-3-s features.
Produces OOF labels (trimmed + untrimmed seconds), held-out metrics, confusion matrices, importances,
detection delay. Everything uses the paper's folds (seed 42) and held-out split."""
import json, numpy as np, pandas as pd, warnings
warnings.filterwarnings("ignore")
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix
from common import *
from train_uav_classifier import heldout_split

LAGF = ["packet_rate_hz", "packet_size_bytes", "latency_ms", "packet_loss_pct",
        "vehicle_speed_mps", "altitude_change_mps"]
CONST = ["auth_failure_flag", "anomaly_score", "packet_type"]
BASE = [f for f in FEATURE_SETS["all"] if f not in CONST]

def add_temporal(d):
    d = d.copy(); g = d.groupby("run_id")
    for f in LAGF:
        d[f + "_mean3"] = g[f].transform(lambda s: s.rolling(3, min_periods=1).mean())
        d[f + "_std3"] = g[f].transform(lambda s: s.rolling(3, min_periods=1).std()).fillna(0)
        d[f + "_d1"] = g[f].diff().fillna(0)
    return d
TEMP = [f + s for f in LAGF for s in ("_mean3", "_std3", "_d1")]
FEATS = BASE + TEMP

df = load_data()
U = add_temporal(load_untrimmed())              # every logged second, temporal features causal
T = U[~U.trimmed_out].reset_index(drop=True)    # identical rows/order to df
assert (T.run_id.values == df.run_id.values).all()
cats = build_categories(df)
def X(d): return encode(d, FEATS, cats) if False else _enc(d)
def _enc(d):
    Xb = encode(d, BASE, cats).reset_index(drop=True)
    return pd.concat([Xb, d[TEMP].astype(np.float32).reset_index(drop=True)], axis=1)
XT, XU = _enc(T), _enc(U)
y = df.label.map({c: i for i, c in enumerate(CLASSES)}).values
yU = U.label.map({c: i for i, c in enumerate(CLASSES)}).values

oof = np.full(len(y), -1); oofU = np.full(len(U), -1); PU = np.zeros((len(U), 3))
accs, f1s = [], []
for tr, te in folds(df, y):
    m = make_model("rf").fit(XT.iloc[tr], y[tr])
    oof[te] = m.predict(XT.iloc[te]); accs.append(accuracy_score(y[te], oof[te])); f1s.append(f1_score(y[te], oof[te], average="macro"))
    mask = U.run_id.isin(set(df.iloc[te].run_id)).values
    oofU[mask] = m.predict(XU[mask]); PU[mask] = m.predict_proba(XU[mask])
cm = confusion_matrix(y, oof, labels=range(3))
atk = df.run_id.map(attack_type).values

tr_h, te_h = heldout_split(df)
mh = make_model("rf").fit(XT.iloc[tr_h], y[tr_h]); ph = mh.predict(XT.iloc[te_h])
cmh = confusion_matrix(y[te_h], ph, labels=range(3))
ah = atk[te_h]
final = make_model("rf").fit(XT, y)
imp = pd.Series(final.feature_importances_, index=FEATS).sort_values(ascending=False)

S = 2
summary = {
    "features": FEATS, "n_features": len(FEATS),
    "cv_acc": [float(np.mean(accs)), float(np.std(accs))], "cv_f1": [float(np.mean(f1s)), float(np.std(f1s))],
    "oof_cm": cm.tolist(),
    "oof_false_alarm": float((oof[y != S] == S).mean()), "oof_susp_recall": float((oof[y == S] == S).mean()),
    "oof_attack_recall": {t: float((oof[atk == t] == S).mean()) for t in ("spoof", "mode", "flood", "mixed")},
    "heldout_acc": float(accuracy_score(y[te_h], ph)), "heldout_f1": float(f1_score(y[te_h], ph, average="macro")),
    "heldout_cm": cmh.tolist(),
    "heldout_attack_recall": {t: float((ph[ah == t] == S).mean()) for t in ("spoof", "mode", "flood", "mixed")},
    "heldout_recall_prec": {c: [float((ph[y[te_h] == i] == i).mean()), float((y[te_h][ph == i] == i).mean())] for i, c in enumerate(CLASSES)},
    "importances_top": imp.head(10).round(3).to_dict(),
    "n_leaves": int(sum(e.get_n_leaves() for e in final.estimators_)),
}
# detection delay on untrimmed attack runs
U["pred"] = oofU
dd = []
for rid, g in U[U.label == "SUSPICIOUS"].groupby("run_id"):
    g = g.sort_values("pos"); hit = g[g.pred == S]
    dd.append({"run_id": rid, "type": attack_type(rid), "delay_s": int(hit.pos.iloc[0]) if len(hit) else None})
dd = pd.DataFrame(dd)
summary["delay"] = {t: [int(g.delay_s.count()), float(g.delay_s.median()), int(g.delay_s.max())] for t, g in dd.groupby("type")}
summary["delay_all"] = [float(dd.delay_s.median()), int(dd.delay_s.max())]
na = U[U.label != "SUSPICIOUS"]
summary["untrimmed_false_alarms"] = [int((na.pred == S).sum()), int(len(na))]
json.dump(summary, open("results_rev/final_model.json", "w"), indent=1)
U[["timestamp", "run_id", "label", "pos", "n", "trimmed_out", "packet_loss_pct", "latency_ms", "pred"]].to_csv(
    "results_rev/untrimmed_oof_labels.csv", index=False)
pd.DataFrame({"run_id": df.run_id, "label": df.label, "pred": oof}).to_csv("results_rev/trimmed_oof_labels.csv", index=False)
print(json.dumps({k: v for k, v in summary.items() if k != "features"}, indent=1))
