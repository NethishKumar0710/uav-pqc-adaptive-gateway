#!/usr/bin/env python3
"""
Repeated PQC benchmark for Table XII (reviewer comment #15).
---------------------------------------------------------------
Run on the Raspberry Pi 4 (the gateway), from the folder where you want the results:

    sudo sh -c 'echo performance > /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor'   # optional, recommended
    python3 pqc_benchmark_pi.py            # 1,000 repetitions (default)
    python3 pqc_benchmark_pi.py -n 2000    # more repetitions if you like

What it does
  * one warm-up call of every operation (not timed), then N timed repetitions
  * times ML-KEM-768 keygen / encaps / decaps, ML-DSA-65 keygen / sign / verify,
    AES-256-GCM encrypt / decrypt of a 64-byte packet, HKDF-SHA256,
    and the complete mutually signed re-key of Sec. IV-D (c_KEM)
  * records liboqs version, CPU governor, CPU frequency, throttling state, kernel, Python
Outputs (in the current folder)
  pqc_bench_raw.csv       every single timing (ms)
  pqc_bench_summary.json  median, p95, p99, mean, min, max per operation + system info
  pqc_bench_table.tex     ready-to-paste LaTeX rows for Table XII
Needs: pip install liboqs-python cryptography
"""
import argparse, csv, json, os, platform, statistics, subprocess, time
import oqs
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from cryptography.hazmat.primitives.kdf.hkdf import HKDF
from cryptography.hazmat.primitives import hashes

ns = time.perf_counter_ns


def pick(names, available):
    for n in names:
        if n in available:
            return n
    raise SystemExit(f"None of {names} is enabled in this liboqs build")


KEM = pick(["ML-KEM-768", "Kyber768"], oqs.get_enabled_kem_mechanisms())
SIG = pick(["ML-DSA-65", "Dilithium3"], oqs.get_enabled_sig_mechanisms())


def read(path):
    try:
        with open(path) as f:
            return f.read().strip()
    except OSError:
        return "n/a"


def sysinfo():
    cpu = "/sys/devices/system/cpu/cpu0/cpufreq/"
    try:
        thr = subprocess.run(["vcgencmd", "get_throttled"], capture_output=True, text=True).stdout.strip()
    except OSError:
        thr = "n/a"
    try:
        tmp = subprocess.run(["vcgencmd", "measure_temp"], capture_output=True, text=True).stdout.strip()
    except OSError:
        tmp = "n/a"
    return {
        "model": read("/proc/device-tree/model").rstrip("\x00"),
        "kernel": platform.release(), "machine": platform.machine(),
        "python": platform.python_version(),
        "liboqs": oqs.oqs_version(), "liboqs_python": getattr(oqs, "oqs_python_version", lambda: "n/a")(),
        "kem": KEM, "sig": SIG,
        "governor": read(cpu + "scaling_governor"),
        "cur_freq_khz": read(cpu + "scaling_cur_freq"),
        "max_freq_khz": read(cpu + "scaling_max_freq"),
        "throttled": thr, "temp": tmp,
        "date": time.strftime("%Y-%m-%d %H:%M:%S"),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-n", type=int, default=1000, help="timed repetitions per operation (default 1000)")
    n = ap.parse_args().n
    info_before = sysinfo()
    print(f"{info_before['model']} | liboqs {info_before['liboqs']} | governor {info_before['governor']} "
          f"| {KEM} + {SIG} | n = {n}")

    # long-term ML-DSA identity keys of the two gateways (provisioned before the mission)
    veh, gnd = oqs.Signature(SIG), oqs.Signature(SIG)
    veh_pk, gnd_pk = veh.generate_keypair(), gnd.generate_keypair()
    verifier = oqs.Signature(SIG)
    packet = os.urandom(64)
    aes = AESGCM(os.urandom(32))
    nonce = os.urandom(12)
    ad = os.urandom(16)
    ct_pkt = aes.encrypt(nonce, packet, ad)
    h_prev = os.urandom(32)

    def kem_keygen():
        k = oqs.KeyEncapsulation(KEM); k.generate_keypair(); return k

    # fixed inputs for the single-primitive timings
    k0 = oqs.KeyEncapsulation(KEM); ek0 = k0.generate_keypair()
    enc = oqs.KeyEncapsulation(KEM)
    ct0, _ = enc.encap_secret(ek0)
    m1 = (1).to_bytes(8, "big") + ek0 + h_prev            # epoch | ek | h_e  (what sigma_V covers)
    sig0 = veh.sign(m1)
    s0 = oqs.Signature(SIG)

    def rekey():
        """Complete mutually signed re-key e -> e+1 (Sec. IV-D), both gateways, one process."""
        kv = oqs.KeyEncapsulation(KEM); ek = kv.generate_keypair()              # vehicle: fresh pair
        M1 = (2).to_bytes(8, "big") + ek
        sV = veh.sign(M1 + h_prev)                                               # vehicle signs
        assert verifier.verify(M1 + h_prev, sV, veh_pk)                          # ground verifies
        ct, ss_g = oqs.KeyEncapsulation(KEM).encap_secret(ek)                    # ground encapsulates
        M2 = (2).to_bytes(8, "big") + ct
        sG = gnd.sign(M2 + M1)                                                   # ground signs
        assert verifier.verify(M2 + M1, sG, gnd_pk)                              # vehicle verifies
        ss_v = kv.decap_secret(ct)                                               # vehicle decapsulates
        kv.free()                                                                # erase dk
        okm = HKDF(hashes.SHA256(), 88, M1 + M2, b"uav-gw").derive(ss_v)         # 2 keys + 2 nonce prefixes
        assert ss_v == ss_g
        return okm

    ops = {
        "ML-KEM-768 keygen":  lambda: oqs.KeyEncapsulation(KEM).generate_keypair(),
        "ML-KEM-768 encaps":  lambda: enc.encap_secret(ek0),
        "ML-KEM-768 decaps":  lambda: k0.decap_secret(ct0),
        "ML-DSA-65 keygen":   lambda: s0.generate_keypair(),
        "ML-DSA-65 sign":     lambda: veh.sign(m1),
        "ML-DSA-65 verify":   lambda: verifier.verify(m1, sig0, veh_pk),
        "AES-256-GCM encrypt (64 B)": lambda: aes.encrypt(nonce, packet, ad),
        "AES-256-GCM decrypt (64 B)": lambda: aes.decrypt(nonce, ct_pkt, ad),
        "HKDF-SHA256 (88 B out)":     lambda: HKDF(hashes.SHA256(), 88, h_prev, b"uav-gw").derive(h_prev),
        "Signed re-key (c_KEM)":      rekey,
    }

    raw, summary = {}, {}
    for name, fn in ops.items():
        fn()                                            # warm-up, not timed
        t = []
        for _ in range(n):
            a = ns(); fn(); t.append((ns() - a) / 1e6)
        raw[name] = t
        q = statistics.quantiles(t, n=100, method="inclusive")
        summary[name] = {"n": n, "median": statistics.median(t), "p95": q[94], "p99": q[98],
                         "mean": statistics.fmean(t), "std": statistics.pstdev(t),
                         "min": min(t), "max": max(t)}
        s = summary[name]
        print(f"{name:28s} median {s['median']:.4f} ms  p95 {s['p95']:.4f}  p99 {s['p99']:.4f}  max {s['max']:.4f}")

    sig_verify = summary["ML-DSA-65 sign"]["median"] + summary["ML-DSA-65 verify"]["median"]
    info_after = sysinfo()
    out = {"system_before": info_before, "system_after": info_after,
           "c_DSA_median_ms (sign+verify)": sig_verify, "operations": summary}
    with open("pqc_bench_summary.json", "w") as f:
        json.dump(out, f, indent=2)
    with open("pqc_bench_raw.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["operation", "rep", "ms"])
        for name, t in raw.items():
            w.writerows((name, i, f"{v:.6f}") for i, v in enumerate(t))

    sizes = {"ML-KEM-768 keygen": "pk 1,184~B", "ML-KEM-768 encaps": "ct 1,088~B",
             "ML-KEM-768 decaps": "ss 32~B", "ML-DSA-65 keygen": "pk 1,952~B",
             "ML-DSA-65 sign": "sig 3,309~B", "AES-256-GCM encrypt (64 B)": "tag 16~B"}
    with open("pqc_bench_table.tex", "w") as f:
        f.write(f"% {n} repetitions after one warm-up; liboqs {info_before['liboqs']}; "
                f"governor {info_before['governor']}, {int(info_before['cur_freq_khz'])//1000 if info_before['cur_freq_khz'].isdigit() else '?'} MHz; "
                f"throttled {info_after['throttled']}\n")
        f.write("% Operation & median (ms) & p95 / p99 (ms) & size\n")
        fmt = lambda v: f"{v:.4f}" if v < 0.1 else f"{v:.3f}"
        for name, s in summary.items():
            f.write(f"{name} & {fmt(s['median'])} & {fmt(s['p95'])} / {fmt(s['p99'])} & {sizes.get(name, '--')} \\\\\n")
    print(f"\nc_KEM (complete signed re-key) median {summary['Signed re-key (c_KEM)']['median']:.3f} ms, "
          f"c_DSA (sign+verify) median {sig_verify:.3f} ms")
    print("Throttled after run:", info_after["throttled"], "| temp", info_after["temp"])
    print("Wrote pqc_bench_summary.json, pqc_bench_raw.csv, pqc_bench_table.tex")


if __name__ == "__main__":
    main()
