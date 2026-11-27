"""Revised policy engine + MAVLink-aware bandwidth model (reviewer comments 2, 3, 4, 5, 6, 7, 8, 12).

Message model (revised protocol, Sec. IV-D):
  re-key   = vehicle -> ground : fresh ML-KEM-768 public key (1184 B) + ML-DSA-65 signature (3309 B) + 8 B epoch/counter
             ground  -> vehicle: ML-KEM-768 ciphertext (1088 B)   + ML-DSA-65 signature (3309 B) + 8 B epoch/counter
  transcript signature (each interval, each direction): ML-DSA-65 signature (3309 B) + 8 B epoch/counter
             over SHA-256 of every packet that endpoint sent since its previous signature.
Fragmentation: MAVLink 2 ENCAPSULATED_DATA frames, 253 B data field, 4 B fragment header inside it
  -> 249 B of PQ data per frame; per-frame overhead h = 10 B MAVLink 2 header + 2 B CRC + 2 B seq + 4 B frag header = 18 B.
  After each message the receiver returns one ACK frame (bitmap of missing fragments, 24 B on the wire).
Loss: selective repeat; with per-second packet loss p (logged), expected transmissions per frame = 1/(1-p).
  B_msg = (S + ceil(S/249)*18 + 24) / (1 - p)
"""
import json, math
import numpy as np, pandas as pd

D, H, ACK = 249, 18, 34
PK, CT, SIG, CTX = 1184, 1088, 3309, 0
REKEY_MSGS = [PK + SIG + CTX, CT + SIG + CTX]       # two messages per re-key
SIG_MSGS = [SIG + CTX, SIG + CTX]                    # one transcript signature per direction
def wire(S, p):
    p = min(max(p, 0.0), 0.95)
    return (S + math.ceil(S / D) * H + ACK) / (1 - p)
def frames(S): return math.ceil(S / D)

# ------------------------------------------------------------------ policies
POL = {"P1": (30, 10), "P2": (60, 30), "P3": (10, 5)}   # (re-key interval, signature interval) [s]
OLD = {"P1": (30, 10), "P2": (120, 30), "P3": (10, 5)}  # schedule in the submitted manuscript
K_MAX = 60        # maximum key age in every policy (P2 re-key interval capped at K_MAX)
P2_MAX = 120      # longest continuous stay in P2; afterwards the P1 schedule is used
P3_MIN = 15       # minimum dwell time in P3
ENTRY_GAP = 30    # at most one entry re-key per 30 s
L2P = {0: "P1", 1: "P2", 2: "P3"}

def run_v1(labels, loss, t0_handshake=True):
    """Algorithm 1 as submitted (entry re-key, no hysteresis, P2 120 s)."""
    p = None; tk = td = -1e9; ev = []
    for t, l in enumerate(labels):
        pn = L2P[l]
        if pn == "P3" and p != "P3": ev.append((t, "K")); tk = t
        p = pn; K, Dd = OLD[p]
        if t - tk >= K: ev.append((t, "K")); tk = t
        if t - td >= Dd: ev.append((t, "S")); td = t
        yield p, ev; ev = []

import os
MODE=os.environ.get('SD','prev1')
def SUDDEN(hist):
    if not hist: return False
    return hist[-1]==0 if MODE=='prev1' else (len(hist)>=2 and sum(h==0 for h in hist[-3:])>=2)
def run_v2(labels, loss, vfail=None):
    """Revised Algorithm 1: suspicious overrides; sudden drop -> P3; P3 hysteresis (min dwell, 2-of-3 exit);
    entry re-key rate limit; max key age in all policies; bounded stay in P2."""
    p = None; tk = td = -1e9; t_entry_rk = -1e9; t_p3 = -1e9; p2_since = None
    hist = []
    for t, l in enumerate(labels):
        ev = []
        v = 0 if vfail is None else vfail[t]
        sudden = (l == 1 and SUDDEN(hist))   # NORMAL -> CONSTRAINED step
        susp = (l == 2) or v > 0 or sudden
        hist.append(l)
        if susp:
            want = "P3"
        elif p == "P3" and (t - t_p3 < P3_MIN or sum(h == 2 for h in hist[-3:]) >= 2):
            want = "P3"                                               # stay: min dwell / not yet 2-of-3 clear
        else:
            want = "P2" if l == 1 else "P1"
        if want == "P3" and p != "P3":
            t_p3 = t
            if t - t_entry_rk >= ENTRY_GAP:
                ev.append("K"); tk = t; t_entry_rk = t
        if want == "P2":
            p2_since = t if p != "P2" else p2_since
            sched = POL["P1"] if t - p2_since >= P2_MAX else POL["P2"]
        else:
            p2_since = None; sched = POL[want]
        p = want
        K, Dd = sched; K = min(K, K_MAX)
        if t - tk >= K: ev.append("K"); tk = t
        if t - td >= Dd: ev.append("S"); td = t
        yield p, ev

def run_static(pol):
    def f(labels, loss, **kw):
        tk = td = -1e9
        for t, _ in enumerate(labels):
            ev = []
            K, Dd = POL[pol]
            if t - tk >= K: ev.append("K"); tk = t
            if t - td >= Dd: ev.append("S"); td = t
            yield pol, ev
    return f

def account(gen, labels, loss, truth):
    nk = ns = 0; byts = 0.0; frames_n = 0; pol = []; bsec = np.zeros(len(labels))
    for t, (p, ev) in enumerate(gen):
        evs = [e[1] if isinstance(e, tuple) else e for e in ev]
        for e in evs:
            msgs = REKEY_MSGS if e == "K" else SIG_MSGS
            b = sum(wire(S, loss[t]) for S in msgs)
            byts += b; bsec[t] += b; frames_n += sum(frames(S) for S in msgs)
            nk += e == "K"; ns += 2 * (e == "S")
        pol.append(p)
    pol = np.array(pol)
    return {"rekeys": nk, "signatures": ns, "pq_kib": byts / 1024, "frames": frames_n,
            "attack_s_under_P3": float((pol[truth == 2] == "P3").mean()) if (truth == 2).any() else np.nan,
            "constrained_Bps": float(bsec[truth == 1].mean()) if (truth == 1).any() else np.nan,
            "normal_Bps": float(bsec[truth == 0].mean()) if (truth == 0).any() else np.nan,
            "p3_share_nonattack": float((pol[truth != 2] == "P3").mean()), "bsec": bsec, "pol": pol}

U = pd.read_csv("results_rev/untrimmed_oof_labels_regen.csv")
U["session"] = U.run_id.str.split("_").str[2]
U = U.sort_values(["timestamp"]).reset_index(drop=True)
CI = {"NORMAL": 0, "CONSTRAINED": 1, "SUSPICIOUS": 2}
U["y"] = U.label.map(CI)
loss_all = (U.packet_loss_pct / 100).values

CONFIGS = {
    "Static, always P3": lambda l, lo: run_static("P3")(l, lo),
    "Adaptive, submitted policy (ESP32 labels)": lambda l, lo: run_v1(l, lo),
    "Adaptive, revised policy (ESP32 labels)": lambda l, lo: run_v2(l, lo),
    "Adaptive, revised policy (ideal labels)": None,      # handled below
    "Static, always P1": lambda l, lo: run_static("P1")(l, lo),
}

def evaluate(groups, label_col):
    """Run every configuration on each group (a session timeline or a single run); timers reset per group."""
    res = {}
    for name, fn in CONFIGS.items():
        tot = None; per = []
        for _, g in groups:
            lab = (g.y if "ideal" in name else g.pred).values.astype(int)
            lo = (g.packet_loss_pct / 100).values
            gen = run_v2(lab, lo) if "ideal" in name else fn(lab, lo)
            a = account(gen, lab, lo, g.y.values)
            per.append(a)
        tr = np.concatenate([g.y.values for _, g in groups])
        pol = np.concatenate([a["pol"] for a in per]); bsec = np.concatenate([a["bsec"] for a in per])
        res[name] = {"rekeys": sum(a["rekeys"] for a in per), "signatures": sum(a["signatures"] for a in per),
                     "pq_kib": sum(a["pq_kib"] for a in per),
                     "attack_s_under_P3": float((pol[tr == 2] == "P3").mean()),
                     "constrained_Bps": float(bsec[tr == 1].mean()), "normal_Bps": float(bsec[tr == 0].mean()),
                     "p3_share_nonattack": float((pol[tr != 2] == "P3").mean()),
                     "per_group_kib": [a["pq_kib"] for a in per]}
    return res

out = {}
# (A) chronological session timelines: runs joined in the order they were recorded (timestamp), timers continue
sess = [("all", U)]
out["timeline"] = evaluate(sess, "pred")
# (B) every run on its own, timers reset at the start of each run (initial handshake counted per run)
runs = list(U.groupby("run_id"))
out["per_run"] = evaluate(runs, "pred")

# per-run savings of the revised adaptive policy vs static P3, by class
base = out["per_run"]["Static, always P3"]["per_group_kib"]
adap = out["per_run"]["Adaptive, revised policy (ESP32 labels)"]["per_group_kib"]
lab = [g.label.iloc[0] for _, g in runs]
sv = pd.DataFrame({"label": lab, "saving": 1 - np.array(adap) / np.array(base)})
out["per_run_saving_by_class"] = sv.groupby("label").saving.describe()[["count", "50%", "min", "max"]].round(3).to_dict(orient="index")

# (C) steady-state PQ load per policy at the median loss of each class (no timing artefacts)
med = U[~U.trimmed_out].groupby("label").packet_loss_pct.median() / 100
ss = {}
for cls, p in med.items():
    ss[cls] = {}
    for pol, (K, Dd) in POL.items():
        K = min(K, K_MAX)
        ss[cls][pol] = (sum(wire(S, p) for S in REKEY_MSGS) / K + sum(wire(S, p) for S in SIG_MSGS) / Dd)
out["steady_state_Bps"] = ss
out["message_bytes"] = {"rekey_payload": sum(REKEY_MSGS), "rekey_frames": sum(frames(S) for S in REKEY_MSGS),
                        "rekey_wire_noloss": sum(wire(S, 0) for S in REKEY_MSGS),
                        "sig_payload_each": SIG_MSGS[0], "sig_frames_each": frames(SIG_MSGS[0]),
                        "sig_wire_noloss_each": wire(SIG_MSGS[0], 0)}
out["median_loss"] = med.to_dict()
out["seconds"] = {"total": int(len(U)), "by_label": U.label.value_counts().to_dict()}

def clean(o):
    if isinstance(o, dict): return {k: clean(v) for k, v in o.items() if k not in ("bsec", "pol", "per_group_kib")}
    if isinstance(o, (np.floating, np.integer)): return o.item()
    return o
json.dump(clean(out), open("results_rev/policy_docx.json", "w"), indent=1)

for mode in ("timeline", "per_run"):
    print(f"\n=== {mode} ({len(U)} logged seconds) ===")
    t = pd.DataFrame(clean(out[mode])).T
    print(t[["rekeys", "signatures", "pq_kib", "attack_s_under_P3", "constrained_Bps", "normal_Bps", "p3_share_nonattack"]].round(3).to_string())
print("\nper-run saving vs static P3:", json.dumps(out["per_run_saving_by_class"], indent=0))
print("steady state B/s:", json.dumps({k: {p: round(v) for p, v in d.items()} for k, d in ss.items()}))
print("messages:", out["message_bytes"], "median loss:", out["median_loss"])

# diagnostics for baseline
g=U; lab=g.pred.values.astype(int)
pols=[p for p,ev in run_v1(lab,None)]
ent=sum(1 for i in range(1,len(pols)) if pols[i]=="P3" and pols[i-1]!="P3")+(pols[0]=="P3")
print("baseline P3 entries:",ent)
def run_v1b(labels, loss):
    p=None; tk=td=-1e9
    for t,l in enumerate(labels):
        ev=[]; pn=L2P[l]
        if pn=="P3" and p!="P3": ev.append("K"); tk=t; ev.append("S"); td=t
        p=pn; K,Dd=OLD[p]
        if t-tk>=K: ev.append("K"); tk=t
        if t-td>=Dd: ev.append("S"); td=t
        yield p,ev
for nm,f in [("v1 sign-on-entry",run_v1b)]:
    a=account(f(lab,None),lab,(g.packet_loss_pct/100).values,g.y.values)
    print(nm,a["rekeys"],a["signatures"],round(a["pq_kib"]),round(a["constrained_Bps"]),round(a["attack_s_under_P3"],3))
    for _,gg in []: pass
per=[account(run_v1b(gg.pred.values.astype(int),None),gg.pred.values,(gg.packet_loss_pct/100).values,gg.y.values) for _,gg in U.groupby("run_id")]
b=np.concatenate([a["bsec"] for a in per]); tr=np.concatenate([gg.y.values for _,gg in U.groupby("run_id")])
print("per-run degraded",round(b[tr==1].mean()))
a=account(run_v2(U.pred.values.astype(int),None),U.pred.values,(U.packet_loss_pct/100).values,U.y.values)
print("share of CONSTRAINED seconds in P3 (revised, chrono): %.3f"%(a["pol"][U.y.values==1]=="P3").mean())
