"""
Charts for the report - REAL simulation data only
=================================================
Draws PNG charts from the PX4 SITL recordings in .\\data, using the same loader,
category codes and run-grouped held-out split as train_uav_classifier.py, so
every chart matches the numbers in results\\train_report.txt.

  A) The data   01 class balance + attack types, 02 key features by class,
                03 feature correlation
  B) The models 04 Decision Tree vs Random Forest (held-out runs, and 5-fold if
                eval_believable.py has been run), 05 confusion matrices,
                06 feature importance, 07 attack recall by attack type

For the report only - nothing here goes to the ESP32 (that is export_to_esp32.py).

Run (Windows, inside C:\\uav_eval_v2):
    py -3.13 visualize_uav_project.py
Saves PNGs to results\\figures\\
"""
import os
import argparse

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from export_to_esp32 import CLASSES, NUMERIC, FEATURE_SETS
from train_uav_classifier import run, attack_type, MODEL_NAMES

HERE = os.path.dirname(os.path.abspath(__file__))
FIG = os.path.join(HERE, "results", "figures")

# fixed colors: one per class, one per model (validated colorblind-safe trio)
CLASS_COLOR = {"NORMAL": "#2a78d6", "CONSTRAINED": "#eb6834", "SUSPICIOUS": "#1baf7a"}
MODEL_COLOR = {"dt": "#2a78d6", "rf": "#eb6834"}
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
ATTACKS = ["spoof", "mode", "flood", "mixed"]

plt.rcParams.update({
    "figure.facecolor": "white", "axes.facecolor": "white", "savefig.dpi": 150,
    "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2,
    "ytick.color": INK2, "axes.titlecolor": INK, "axes.titlesize": 11,
    "axes.titleweight": "bold", "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.6, "axes.axisbelow": True, "font.size": 9.5,
    "axes.spines.top": False, "axes.spines.right": False,
})


def save(fig, name):
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, name))
    plt.close(fig)
    print("  saved", name)


def bar_labels(ax, bars, fmt="{:.0f}", inside=False):
    for b in bars:
        v = b.get_height()
        ax.annotate(fmt.format(v), (b.get_x() + b.get_width() / 2, v),
                    xytext=(0, 3), textcoords="offset points", ha="center",
                    va="bottom", color=INK, fontsize=9)


# ---------------------------------------------------------------- A) data
def plot_classes(df):
    runs = df.drop_duplicates("run_id")
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 4), gridspec_kw={"width_ratios": [3, 4]})
    counts = df.label.value_counts().reindex(CLASSES)
    nruns = runs.label.value_counts().reindex(CLASSES)
    bars = a1.bar(CLASSES, counts.values, width=0.55, color=[CLASS_COLOR[c] for c in CLASSES])
    bar_labels(a1, bars)
    a1.set_xticks(range(3), [f"{c}\n{nruns[c]} runs" for c in CLASSES])
    a1.set_ylabel("rows (1 row = 1 second)")
    a1.set_title(f"Recorded data: {len(df)} rows, {df.run_id.nunique()} runs")
    a1.grid(axis="x", visible=False)

    sus = df[df.label == "SUSPICIOUS"]
    at = sus.run_id.map(attack_type).value_counts().reindex(ATTACKS).fillna(0)
    at_runs = runs[runs.label == "SUSPICIOUS"].run_id.map(attack_type).value_counts().reindex(ATTACKS).fillna(0)
    bars = a2.bar(ATTACKS, at.values, width=0.55, color=CLASS_COLOR["SUSPICIOUS"])
    bar_labels(a2, bars)
    a2.set_xticks(range(4), [f"{a}\n{int(at_runs[a])} runs" for a in ATTACKS])
    a2.set_ylabel("rows")
    a2.set_title("SUSPICIOUS rows by attack type")
    a2.grid(axis="x", visible=False)
    save(fig, "01_class_distribution.png")


def plot_features(df):
    feats = [("latency_ms", "latency (ms, log scale)", True),
             ("packet_loss_pct", "packet loss (%)", False),
             ("packet_rate_hz", "packet rate (Hz)", False),
             ("mode_switches_last_5s", "mode switches in last 5 s", False),
             ("vehicle_speed_mps", "speed (m/s)", False),
             ("packet_size_bytes", "packet size (bytes)", False)]
    fig, axes = plt.subplots(2, 3, figsize=(12, 6.5))
    for ax, (f, title, log) in zip(axes.flat, feats):
        data = [df.loc[df.label == c, f].clip(lower=0.1 if log else None).values for c in CLASSES]
        bp = ax.boxplot(data, widths=0.5, patch_artist=True, showfliers=True,
                        flierprops={"markersize": 2, "alpha": 0.3, "markeredgecolor": INK2},
                        medianprops={"color": INK, "linewidth": 1.5})
        for patch, c in zip(bp["boxes"], CLASSES):
            patch.set_facecolor(CLASS_COLOR[c]); patch.set_alpha(0.75); patch.set_edgecolor("white")
        ax.set_xticks([1, 2, 3], CLASSES, fontsize=8.5)
        if log:
            ax.set_yscale("log")
        ax.set_title(title)
        ax.grid(axis="x", visible=False)
    fig.suptitle("How the three link states differ (recorded PX4 SITL data)",
                 fontweight="bold", color=INK)
    save(fig, "02_feature_distributions.png")


def plot_correlation(df):
    cols = [c for c in NUMERIC if df[c].std() > 0]          # drop always-0 placeholders
    corr = df[cols].corr()
    fig, ax = plt.subplots(figsize=(7.5, 6.2))
    im = ax.imshow(corr, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(cols)), cols, rotation=40, ha="right")
    ax.set_yticks(range(len(cols)), cols)
    ax.grid(False)
    for i in range(len(cols)):
        for j in range(len(cols)):
            v = corr.iloc[i, j]
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=7.5,
                    color="white" if abs(v) > 0.6 else INK)
    fig.colorbar(im, ax=ax, fraction=0.046, label="correlation")
    ax.set_title("Correlation between numeric features\n"
                 "(auth_failure_flag and anomaly_score left out: always 0)")
    save(fig, "03_correlation_heatmap.png")


# ---------------------------------------------------------------- B) models
def plot_model_comparison(results):
    cv_path = os.path.join(HERE, "results", "believable_results.csv")
    cv = None
    if os.path.exists(cv_path):
        r = pd.read_csv(cv_path)
        cv = r[(r.test == "5-fold by run") & (r.features.str.startswith("All features"))]
    groups = ["Held-out runs\naccuracy", "Held-out runs\nmacro F1"]
    if cv is not None and len(cv):
        groups += ["5-fold mean\naccuracy", "5-fold mean\nmacro F1"]
    x = np.arange(len(groups))
    w = 0.34
    fig, ax = plt.subplots(figsize=(8.5, 4.5))
    for i, kind in enumerate(["dt", "rf"]):
        name = MODEL_NAMES[kind]
        vals = [results[kind]["accuracy"], results[kind]["macro_f1"]]
        errs = [0, 0]
        if len(groups) == 4:
            row = cv[cv.model == name].iloc[0]
            vals += [row.accuracy, row.macro_f1]
            errs += [row.acc_std, row.f1_std]
        xs = x + (i - 0.5) * w
        ax.bar(xs, vals, w * 0.92, color=MODEL_COLOR[kind], label=name)
        for xi, v, e in zip(xs, vals, errs):
            if e:                                   # 5-fold spread (std), none for one split
                ax.errorbar(xi, v, yerr=e, color=INK2, capsize=3, elinewidth=1)
            ax.annotate(f"{v:.3f}", (xi, v + e), xytext=(0, 3), textcoords="offset points",
                        ha="center", va="bottom", fontsize=8.5, color=INK)
    ax.set_xticks(x, groups)
    ax.set_ylim(0, 1.1)
    ax.set_ylabel("score")
    ax.set_title("Decision Tree vs Random Forest on unseen flights", pad=26)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, frameon=False)
    ax.grid(axis="x", visible=False)
    save(fig, "04_model_comparison.png")


def plot_confusions(results):
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.3))
    for ax, kind in zip(axes, ["dt", "rf"]):
        r = results[kind]
        cm = r["confusion"]
        pct = cm / cm.sum(axis=1, keepdims=True)
        ax.imshow(pct, cmap="Blues", vmin=0, vmax=1)
        ax.grid(False)
        for i in range(3):
            for j in range(3):
                ax.text(j, i, f"{cm[i, j]}\n{pct[i, j]:.0%}", ha="center", va="center",
                        fontsize=9, color="white" if pct[i, j] > 0.55 else INK)
        ax.set_xticks(range(3), CLASSES)
        ax.set_yticks(range(3), CLASSES)
        ax.set_xlabel("predicted")
        ax.set_ylabel("true")
        ax.set_title(f"{r['name']}  (acc {r['accuracy']:.3f}, F1 {r['macro_f1']:.3f})")
    fig.suptitle("Confusion matrices on held-out runs", fontweight="bold", color=INK)
    save(fig, "05_confusion_matrices.png")


def plot_importance(results):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), sharex=True)
    for ax, kind in zip(axes, ["dt", "rf"]):
        imp = results[kind]["importances"].sort_values()
        ax.barh(imp.index, imp.values, height=0.6, color=MODEL_COLOR[kind])
        for y, v in enumerate(imp.values):
            if v >= 0.01:
                ax.text(v + 0.005, y, f"{v:.2f}", va="center", fontsize=8, color=INK)
        ax.set_title(results[kind]["name"])
        ax.set_xlabel("importance")
        ax.grid(axis="y", visible=False)
    fig.suptitle("Which features the models rely on", fontweight="bold", color=INK)
    save(fig, "06_feature_importance.png")


def plot_attack_recall(df, te, results):
    test = df.iloc[te]
    types = test.run_id.map(attack_type).values
    present = [a for a in ATTACKS if (types == a).any()]
    x = np.arange(len(present))
    w = 0.34
    fig, ax = plt.subplots(figsize=(8, 4.2))
    for i, kind in enumerate(["dt", "rf"]):
        pred = np.array(CLASSES)[results[kind]["pred"]]
        vals = [np.mean(pred[types == a] == "SUSPICIOUS") for a in present]
        bars = ax.bar(x + (i - 0.5) * w, vals, w * 0.92, color=MODEL_COLOR[kind],
                      label=results[kind]["name"])
        bar_labels(ax, bars, "{:.2f}")
    ax.set_xticks(x, [f"{a}\n{int((types == a).sum())} rows" for a in present])
    ax.set_ylim(0, 1.15)
    ax.set_ylabel("share of attack seconds flagged SUSPICIOUS")
    ax.set_title("Attack detection by attack type (held-out runs)")
    ax.legend(loc="upper left", frameon=False, ncol=2)
    ax.grid(axis="x", visible=False)
    save(fig, "07_attack_recall_by_type.png")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", choices=list(FEATURE_SETS), default="all")
    args = ap.parse_args()
    os.makedirs(FIG, exist_ok=True)

    df, X, y, tr, te, feats, cats, results = run(args.features, verbose=False)
    print(f"Real data: {len(df)} rows, {df.run_id.nunique()} runs -> {FIG}")
    plot_classes(df)
    plot_features(df)
    plot_correlation(df)
    plot_model_comparison(results)
    plot_confusions(results)
    plot_importance(results)
    plot_attack_recall(df, te, results)
    print("Done.")


if __name__ == "__main__":
    main()
