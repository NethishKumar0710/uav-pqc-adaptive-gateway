"""Figures for the revised manuscript."""
import json, subprocess, textwrap
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
plt.rcParams.update({"font.family": "serif", "font.serif": ["Liberation Serif", "Times New Roman", "DejaVu Serif"],
                     "font.size": 9, "axes.spines.top": False, "mathtext.fontset": "stix", "axes.spines.right": False})
OUT = "figs_rev/"
import os; os.makedirs(OUT, exist_ok=True)
BLUE, ORANGE, GREEN, GREY, RED = "#2f6db5", "#e0683a", "#2a9d6f", "#8a8a8a", "#c0392b"

def dot(name, src):
    open(f"/tmp/{name}.dot", "w").write(src)
    subprocess.run(["dot", "-Tpng", "-Gdpi=300", f"/tmp/{name}.dot", "-o", OUT + name + ".png"], check=True)

# ---------------------------------------------------------------- Fig. 1 architecture (both directions)
dot("fig_architecture_v2", r'''
digraph G { rankdir=LR; splines=spline; nodesep=0.35; ranksep=0.45;
 node [shape=box, style="rounded,filled", fillcolor="#f4f6f9", color="#555555", fontname="Liberation Serif", fontsize=11];
 edge [fontname="Liberation Serif", fontsize=9, color="#444444"];
 subgraph cluster_v { label="Vehicle side"; fontname="Liberation Serif"; fontsize=12; style="rounded,dashed"; color="#888888";
   px4 [label="PX4 autopilot\n(MAVLink)"];
   subgraph cluster_gw { label="Vehicle gateway (Raspberry Pi 4)"; style="rounded,filled"; fillcolor="#e8eef7"; color="#2f6db5"; fontsize=11;
     fx [label="Feature extractor\n(plaintext MAVLink, both directions\n+ verification counters)"];
     pol [label="Policy engine\n(P1 / P2 / P3, Alg. 1)"];
     pq [label="PQ engine\nML-KEM-768 (ephemeral)\nML-DSA-65, HKDF"];
     rec [label="Record layer\nAES-256-GCM, replay window,\nfragmentation"];
   }
   esp [label="ESP32\nRF classifier", fillcolor="#fdeee6", color="#e0683a"];
 }
 subgraph cluster_g { label="Ground side"; fontname="Liberation Serif"; fontsize=12; style="rounded,dashed"; color="#888888";
   ggw [label="Ground gateway\nAES-256-GCM, replay window,\nML-KEM / ML-DSA,\nverification counters", fillcolor="#e8eef7", color="#2f6db5"];
   qgc [label="QGroundControl\n(GCS)"];
 }
 av [label="Attacker A_veh\n(vehicle-side injection)", shape=octagon, fillcolor="#fbe3e1", color="#c0392b", fontsize=9];
 al [label="Attacker A_link\n(radio: eavesdrop, inject,\nreplay, flood, degrade)", shape=octagon, fillcolor="#fbe3e1", color="#c0392b", fontsize=9];
 px4 -> fx [label="telemetry", dir=both, arrowtail=normal, taillabel=" commands", labelfontsize=8];
 fx -> esp [label="28 features / s"]; esp -> pol [label="label"]; fx -> pol [style=invis];
 pol -> pq [label="re-key / sign"]; pq -> rec [label="session keys"];
 rec -> ggw [label="encrypted MAVLink + PQ messages\n(downlink telemetry, uplink commands)", dir=both, penwidth=1.6, color="#2f6db5"];
 ggw -> qgc [dir=both, label="plaintext MAVLink"];
 av -> px4 [style=dashed, color="#c0392b"]; al -> rec [style=dashed, color="#c0392b", constraint=false];
}''')

# ---------------------------------------------------------------- Fig. 2 policy state diagram
dot("fig_policies_v2", r'''
digraph P { rankdir=TB; nodesep=0.35; ranksep=0.7;
 node [shape=box, style="rounded,filled", fontname="Liberation Serif", fontsize=17, color="#555555"];
 edge [fontname="Liberation Serif", fontsize=14];
 P1 [label="P1  (NORMAL)\nre-key 30 s, sign 10 s", fillcolor="#e6f2ea"];
 P2 [label="P2  (CONSTRAINED)\nre-key 60 s (= max key age), sign 30 s\nafter 120 s in P2: P1 schedule", fillcolor="#fff4dc"];
 P3 [label="P3  (SUSPICIOUS)\nre-key on entry (max 1 per 30 s),\nthen every 10 s, sign 5 s\nstay >= 15 s; leave when 2 of last 3 not suspicious", fillcolor="#fbe3e1"];
 P1 -> P2 [label="CONSTRAINED\n(gradual)"]; P2 -> P1 [label="NORMAL"];
 P1 -> P3 [label="SUSPICIOUS, verification failure,\nsudden drop, classifier silent > 3 s"];
 P2 -> P3 [label="SUSPICIOUS overrides CONSTRAINED"];
 P3 -> P1 [label="clear (2 of 3), dwell met", style=dashed]; P3 -> P2 [label="clear, CONSTRAINED", style=dashed];
 {rank=same; P1; P2; note}
 note [shape=note, fillcolor="#f4f6f9", label="AES-256-GCM on every packet in every state", fontsize=14];
}''')

# ---------------------------------------------------------------- re-key message sequence
fig, ax = plt.subplots(figsize=(7.0, 3.5)); ax.axis("off")
xV, xG = 0.12, 0.88
for x, t in [(xV, "Vehicle gateway"), (xG, "Ground gateway")]:
    ax.add_patch(FancyBboxPatch((x - 0.11, 0.92), 0.22, 0.07, boxstyle="round,pad=0.01", fc="#e8eef7", ec=BLUE))
    ax.text(x, 0.955, t, ha="center", va="center", fontsize=9.5, weight="bold")
    ax.plot([x, x], [0.05, 0.92], color=GREY, lw=1, ls="--")
def act(x, y, s, ha):
    ax.text(x + (0.015 if ha == "left" else -0.015), y, s, ha=ha, va="center", fontsize=8,
            bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#bbbbbb"))
def msg(y, x0, x1, s):
    ax.annotate("", xy=(x1, y), xytext=(x0, y), arrowprops=dict(arrowstyle="-|>", color=BLUE, lw=1.4))
    ax.text((x0 + x1) / 2, y + 0.03, s, ha="center", va="bottom", fontsize=8.2)
act(xV, 0.84, r"$(ek, dk) \leftarrow$ ML-KEM.KeyGen()   (fresh for every re-key)", "left")
msg(0.72, xV, xG, r"M1 = $e{+}1,\ ek,\ \sigma_V = \mathrm{Sign}_{sk_V}(e{+}1\,\|\,ek\,\|\,h_e)$    (4,501 B, 19 frames)")
act(xG, 0.62, r"Verify $\sigma_V$; $(ss, ct) \leftarrow$ ML-KEM.Encaps$(ek)$", "right")
msg(0.50, xG, xV, r"M2 = $e{+}1,\ ct,\ \sigma_G = \mathrm{Sign}_{sk_G}(e{+}1\,\|\,ct\,\|\,H(M1))$    (4,405 B, 18 frames)")
act(xV, 0.40, r"Verify $\sigma_G$; $ss \leftarrow$ ML-KEM.Decaps$(dk, ct)$; erase $dk$", "left")
act(xV, 0.27, r"$K_{V\to G}, K_{G\to V}, IV_{V\to G}, IV_{G\to V} \leftarrow$ HKDF$(ss,\ H(M1\|M2),$ labels$)$", "left")
act(xG, 0.16, "switch to epoch e+1; erase epoch-e keys after 1 s", "right")
act(xV, 0.08, "switch to epoch e+1; erase epoch-e keys after 1 s", "left")
fig.savefig(OUT + "fig_rekey.png", dpi=300, bbox_inches="tight"); plt.close(fig)

# ---------------------------------------------------------------- held-out confusion matrices (submitted vs revised RF)
from common import *
from train_uav_classifier import heldout_split
import final_model as FM
df = FM.df; y = FM.y; tr, te = heldout_split(df)
X13 = encode(df, FEATURE_SETS["all"], build_categories(df))
p13 = make_model("rf").fit(X13.iloc[tr], y[tr]).predict(X13.iloc[te])
pdt = make_model("dt").fit(X13.iloc[tr], y[tr]).predict(X13.iloc[te])
prt = make_model("rf").fit(FM.XT.iloc[tr], y[tr]).predict(FM.XT.iloc[te])
from sklearn.metrics import confusion_matrix
fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.8))
for ax, p, t in [(axs[0], p13, "Submitted RF, 13 features"), (axs[1], prt, "Revised RF, 28 features")]:
    cm = confusion_matrix(y[te], p, labels=[0, 1, 2]); pr = cm / cm.sum(1, keepdims=True)
    ax.imshow(pr, cmap="Blues", vmin=0, vmax=1)
    for i in range(3):
        for j in range(3):
            ax.text(j, i, f"{cm[i, j]}\n{pr[i, j]:.0%}", ha="center", va="center", fontsize=8.5,
                    color="white" if pr[i, j] > 0.55 else "black")
    acc = (p == y[te]).mean()
    ax.set_title(f"{t} (acc. {acc:.3f})", fontsize=9.5)
    ax.set_xticks(range(3)); ax.set_yticks(range(3))
    ax.set_xticklabels(["NORMAL", "CONSTR.", "SUSP."]); ax.set_yticklabels(["NORMAL", "CONSTR.", "SUSP."])
    ax.set_xlabel("Predicted"); ax.set_ylabel("True")
    for s in ax.spines.values(): s.set_visible(False)
fig.tight_layout(); fig.savefig(OUT + "fig_confusion_v2.png", dpi=300); plt.close(fig)

# ---------------------------------------------------------------- attack recall by type (held-out)
atk = df.run_id.map(attack_type).values[te]
types = ["spoof", "mode", "flood", "mixed"]
fig, ax = plt.subplots(figsize=(3.5, 2.6))
w = 0.26
for k, (p, lab, c) in enumerate([(pdt, "Decision Tree", GREY), (p13, "Submitted RF", BLUE), (prt, "Revised RF", ORANGE)]):
    v = [(p[atk == t] == 2).mean() for t in types]
    b = ax.bar(np.arange(4) + (k - 1) * w, v, w, color=c, label=lab)
    for xi, vi in zip(np.arange(4) + (k - 1) * w, v):
        ax.text(xi, vi + 0.02, f"{vi:.2f}", ha="center", fontsize=6.5)
ax.set_xticks(range(4)); ax.set_xticklabels([f"{t.capitalize()}\n({(atk == t).sum()})" for t in types])
ax.set_ylim(0, 1.18); ax.set_ylabel("Attack seconds flagged SUSPICIOUS")
ax.legend(fontsize=7, ncol=3, loc="upper center", frameon=False, bbox_to_anchor=(0.5, 1.13))
fig.tight_layout(); fig.savefig(OUT + "fig_attack_types_v2.png", dpi=300); plt.close(fig)

# ---------------------------------------------------------------- workload per class of second (timeline)
import importlib.util
spec = importlib.util.spec_from_file_location("pol", "policy_revision.py")
src = open("policy_revision.py").read().split("out = {}")[0]
ns = {}; exec(src, ns)
U = ns["U"]; sess = list(U.groupby("session"))
cfgs = [("Static P3", lambda l, lo: ns["run_static"]("P3")(l, lo), RED),
        ("Static P1", lambda l, lo: ns["run_static"]("P1")(l, lo), GREY),
        ("Adaptive, submitted", lambda l, lo: ns["run_v1"](l, lo), BLUE),
        ("Adaptive, revised", lambda l, lo: ns["run_v2"](l, lo), ORANGE)]
vals = {}
for name, fn, c in cfgs:
    bs = []; ys = []
    for _, g in sess:
        lab = g.pred.values.astype(int); lo = (g.packet_loss_pct / 100).values
        a = ns["account"](fn(lab, lo), lab, lo, g.y.values); bs.append(a["bsec"]); ys.append(g.y.values)
    b = np.concatenate(bs); yy = np.concatenate(ys)
    vals[name] = [b[yy == k].mean() for k in range(3)]
fig, ax = plt.subplots(figsize=(7.0, 2.6))
w = 0.2
for k, (name, _, c) in enumerate(cfgs):
    v = vals[name]; xs = np.arange(3) + (k - 1.5) * w
    ax.bar(xs, v, w, color=c, label=name)
    for xi, vi in zip(xs, v): ax.text(xi, vi + 40, f"{vi:,.0f}", ha="center", fontsize=7)
ax.axhline(8000 * 0.25, color="#555555", ls=":", lw=1)
ax.text(-0.45, 8000 * 0.25 + 60, "25% of a 64 kbit/s link", ha="left", fontsize=7.5, color="#555555")
ax.set_xticks(range(3)); ax.set_xticklabels(["NORMAL seconds", "CONSTRAINED seconds", "SUSPICIOUS seconds"])
ax.set_ylabel("PQ bytes on the link per second"); ax.legend(fontsize=7.5, ncol=4, frameon=False, loc="upper left")
ax.set_ylim(0, 4600)
fig.tight_layout(); fig.savefig(OUT + "fig_workload_v2.png", dpi=300); plt.close(fig)
json.dump(vals, open("results_rev/workload_by_class.json", "w"), indent=1)
print("figures done", vals)
