

import os
import argparse

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import (accuracy_score, f1_score, classification_report,
                             confusion_matrix)

from export_to_esp32 import (load_data, build_categories, encode, make_model,
                             CLASSES, FEATURE_SETS, SEED)

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "results")
MODEL_NAMES = {"dt": "Decision Tree", "rf": "Random Forest"}


def attack_type(run_id):
    """SUSPICIOUS run ids end in the attack type (spoof/mode/flood/mixed)."""
    last = run_id.split("_")[-1]
    return last if last in ("spoof", "mode", "flood", "mixed") else ""


def heldout_split(df):
    """One run-grouped 80/20 split (first fold of 5-fold), stratified by class AND
    attack type, so the unseen runs include every attack type, not only one."""
    strata = df["label"] + "_" + df["run_id"].map(attack_type)
    cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    for tr, te in cv.split(df, strata, df["run_id"]):
        test_types = set(df.iloc[te].run_id.map(attack_type)) - {""}
        if test_types == {"spoof", "mode", "flood", "mixed"}:
            return tr, te
    return next(cv.split(df, strata, df["run_id"]))   # fallback: first fold


def run(features="all", verbose=True):
    df = load_data(verbose=verbose)
    feats = FEATURE_SETS[features]
    cats = build_categories(df)
    X = encode(df, feats, cats)
    y = df["label"].map({c: i for i, c in enumerate(CLASSES)}).values
    tr, te = heldout_split(df)

    results = {}
    for kind, name in MODEL_NAMES.items():
        m = make_model(kind).fit(X.iloc[tr], y[tr])
        p = m.predict(X.iloc[te])
        results[kind] = {
            "name": name, "model": m, "pred": p,
            "accuracy": accuracy_score(y[te], p),
            "macro_f1": f1_score(y[te], p, average="macro"),
            "confusion": confusion_matrix(y[te], p, labels=range(len(CLASSES))),
            "importances": pd.Series(m.feature_importances_, index=feats),
        }
    return df, X, y, tr, te, feats, cats, results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", choices=list(FEATURE_SETS), default="all")
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)

    df, X, y, tr, te, feats, cats, results = run(args.features)
    lines = []

    def say(s=""):
        print(s)
        lines.append(s)

    say("UAV link-state classifier - training on recorded PX4 SITL data")
    say("=" * 62)
    say(f"Data files      : {', '.join(sorted(df.source_file.unique()))}")
    say(f"Rows / runs     : {len(df)} rows, {df.run_id.nunique()} runs (after trimming)")
    say("Rows per class  : " + ", ".join(f"{c} {int((df.label == c).sum())}" for c in CLASSES))
    say(f"Feature set     : {args.features} ({len(feats)}): {', '.join(feats)}")
    say("Not used        : cpu_load_pct, ram_usage_pct (in the VM they measure the simulator)")
    say(f"Train / test    : {df.iloc[tr].run_id.nunique()} runs ({len(tr)} rows) / "
        f"{df.iloc[te].run_id.nunique()} unseen runs ({len(te)} rows)")
    say("Test runs       : " + ", ".join(sorted(df.iloc[te].run_id.unique())))
    say()

    test = df.iloc[te].copy()
    test["true"] = test["label"]
    attacks = test.run_id.map(attack_type)
    for kind, r in results.items():
        say(f"=== {r['name']} (held-out runs) ===")
        say(f"Accuracy {r['accuracy']:.3f}   Macro F1 {r['macro_f1']:.3f}")
        say(classification_report(y[te], r["pred"], labels=range(len(CLASSES)),
                                  target_names=CLASSES, digits=3, zero_division=0))
        say("Confusion matrix (rows = true, columns = predicted):")
        say(pd.DataFrame(r["confusion"], index=CLASSES, columns=CLASSES).to_string())
        pred_lbl = np.array(CLASSES)[r["pred"]]
        rec = [f"{a} {np.mean(pred_lbl[attacks.values == a] == 'SUSPICIOUS'):.3f}"
               f" ({int((attacks == a).sum())} rows)"
               for a in ("spoof", "mode", "flood", "mixed") if (attacks == a).any()]
        if rec:
            say("Attack recall by type: " + ", ".join(rec))
        say("Top feature importances:")
        say(r["importances"].sort_values(ascending=False).head(6).round(3).to_string())
        say()
        test[f"pred_{kind}"] = pred_lbl

    f1 = {k: round(r["macro_f1"], 3) for k, r in results.items()}
    if f1["dt"] == f1["rf"]:
        best = "rf"
        say(f">>> Tie on these unseen runs (macro F1 {f1['rf']:.3f}); Random Forest is kept "
            "as the default because it is steadier across folds (see eval_believable.py).")
    else:
        best = max(f1, key=f1.get)
        say(f">>> Better on unseen runs: {results[best]['name']} (macro F1 {f1[best]:.3f})")
    say(f"Note: one split of {df.run_id.nunique()} runs is noisy "
        f"({df.iloc[te].run_id.nunique()} test runs). For the "
        "mean +- std over 5 folds see eval_believable.py.")
    say(f"Deploy it: py -3.13 export_to_esp32.py --model {best} --features {args.features}")

    with open(os.path.join(OUT, "train_report.txt"), "w") as fh:
        fh.write("\n".join(lines) + "\n")
    cols = ["timestamp", "run_id", "source_file"] + feats + ["true", "pred_dt", "pred_rf"]
    test[cols].to_csv(os.path.join(OUT, "train_heldout_predictions.csv"), index=False)
    print(f"\nSaved results\\train_report.txt and results\\train_heldout_predictions.csv")


if __name__ == "__main__":
    main()
