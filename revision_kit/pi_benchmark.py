"""
Repeated post-quantum benchmark on the Raspberry Pi 4 (reviewer comment 15, Table X of the revised paper).

Times every operation N times (default 1,000) after a warm-up, and reports median, 95th and 99th percentile,
mean and max, plus the liboqs version, Python version, CPU model, governor and clock.
Also times the full revised re-key (fresh ML-KEM-768 key pair + 2 ML-DSA-65 signatures + 2 verifications
+ encapsulation + decapsulation + HKDF) and AES-256-GCM on a 64-byte MAVLink-sized packet.

Setup (on the Pi):
    pip install liboqs-python cryptography numpy
    # for stable numbers, fix the clock while measuring (restore 'ondemand' afterwards):
    echo performance | sudo tee /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor
Run:
    python3 pi_benchmark.py            # 1,000 repetitions
    python3 pi_benchmark.py --n 5000
Output: pi_benchmark_results.csv and pi_benchmark_summary.txt
"""
import argparse, os, platform, time, json
import numpy as np
import oqs
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from cryptography.hazmat.primitives.kdf.hkdf import HKDF
from cryptography.hazmat.primitives import hashes

ap = argparse.ArgumentParser(); ap.add_argument("--n", type=int, default=1000); ap.add_argument("--warmup", type=int, default=50)
a = ap.parse_args()

def read(p):
    try: return open(p).read().strip()
    except Exception: return "n/a"

info = {
    "liboqs_version": oqs.oqs_version() if hasattr(oqs, "oqs_version") else "n/a",
    "liboqs_python_version": oqs.oqs_python_version() if hasattr(oqs, "oqs_python_version") else "n/a",
    "python": platform.python_version(), "machine": platform.machine(), "kernel": platform.release(),
    "cpu_model": next((l.split(":")[1].strip() for l in read("/proc/cpuinfo").splitlines() if l.startswith("Model")), "n/a"),
    "governor": read("/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor"),
    "cur_freq_khz": read("/sys/devices/system/cpu/cpu0/cpufreq/scaling_cur_freq"),
    "repetitions": a.n, "warmup": a.warmup,
}

KEM, SIG = "ML-KEM-768", "ML-DSA-65"
def timeit(fn):
    for _ in range(a.warmup): fn()
    t = np.empty(a.n)
    for i in range(a.n):
        t0 = time.perf_counter_ns(); fn(); t[i] = (time.perf_counter_ns() - t0) / 1e6
    return t

res = {}
kem = oqs.KeyEncapsulation(KEM); ek = kem.generate_keypair()
res["ML-KEM-768 keygen"] = timeit(lambda: oqs.KeyEncapsulation(KEM).generate_keypair())
res["ML-KEM-768 encaps"] = timeit(lambda: oqs.KeyEncapsulation(KEM).encap_secret(ek))
ct, ss = oqs.KeyEncapsulation(KEM).encap_secret(ek)
res["ML-KEM-768 decaps"] = timeit(lambda: kem.decap_secret(ct))

sig = oqs.Signature(SIG); pk = sig.generate_keypair(); msg = os.urandom(64)
res["ML-DSA-65 keygen"] = timeit(lambda: oqs.Signature(SIG).generate_keypair())
res["ML-DSA-65 sign"] = timeit(lambda: sig.sign(msg))
s = sig.sign(msg); ver = oqs.Signature(SIG)
res["ML-DSA-65 verify"] = timeit(lambda: ver.verify(msg, s, pk))

key = AESGCM.generate_key(256); g = AESGCM(key); pkt = os.urandom(64); nonce = os.urandom(12)
res["AES-256-GCM encrypt 64 B"] = timeit(lambda: g.encrypt(nonce, pkt, b"hdr"))
c = g.encrypt(nonce, pkt, b"hdr")
res["AES-256-GCM decrypt 64 B"] = timeit(lambda: g.decrypt(nonce, c, b"hdr"))
res["HKDF-SHA256 (4 x 32 B)"] = timeit(lambda: HKDF(hashes.SHA256(), 128, b"salt", b"uav-epoch").derive(ss))

# full revised re-key, both gateways on this Pi (vehicle: keygen, sign, verify, decaps; ground: verify, encaps, sign)
skV = oqs.Signature(SIG); pkV = skV.generate_keypair()
skG = oqs.Signature(SIG); pkG = skG.generate_keypair()
vV, vG = oqs.Signature(SIG), oqs.Signature(SIG)
def rekey():
    k = oqs.KeyEncapsulation(KEM); e = k.generate_keypair()
    m1 = b"e1" + e; s1 = skV.sign(m1)
    assert vG.verify(m1, s1, pkV)
    c_, ss_ = oqs.KeyEncapsulation(KEM).encap_secret(e)
    m2 = b"e1" + c_; s2 = skG.sign(m2)
    assert vV.verify(m2, s2, pkG)
    ss2 = k.decap_secret(c_); assert ss2 == ss_
    HKDF(hashes.SHA256(), 128, b"h(m1|m2)", b"uav-epoch").derive(ss2)
res["Full re-key (fresh, mutually signed)"] = timeit(rekey)

rows = []
for k, t in res.items():
    rows.append({"operation": k, "median_ms": np.median(t), "p95_ms": np.percentile(t, 95), "p99_ms": np.percentile(t, 99),
                 "mean_ms": t.mean(), "max_ms": t.max(), "n": len(t)})
import csv
with open("pi_benchmark_results.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
lines = [json.dumps(info, indent=1), "", f"{'operation':40s} {'median':>8s} {'p95':>8s} {'p99':>8s} {'max':>8s}  (ms)"]
lines += [f"{r['operation']:40s} {r['median_ms']:8.3f} {r['p95_ms']:8.3f} {r['p99_ms']:8.3f} {r['max_ms']:8.3f}" for r in rows]
open("pi_benchmark_summary.txt", "w").write("\n".join(lines) + "\n"); print("\n".join(lines))
