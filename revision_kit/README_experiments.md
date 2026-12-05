# Experiments for the revision

**Status (5 Dec 2026)**
- Detection delay (comment N1): done. `analysis/detection_delay_check.py` reproduces the out-of-fold labels of the deployed
  model (same confusion matrix as the paper) and measures the delay from the first second with visible injected traffic.
  Result: median 0 s, max 2 s; per-run table in `results/revision/detection_delay_table.csv`.
- Raspberry Pi crypto benchmark (comment 15): done with `pqc_benchmark_pi.py` (1,000 runs after warm-up, liboqs 0.16.0,
  governor performance, 1.8 GHz, no throttling). Results in `results/revision/pqc_bench_summary.json`; these are the
  values in Table XII. (`pi_benchmark.py` is an earlier draft and was not used.)
- ESP32 inference time and round trip (comment 16): run `esp32_timing.py` on the Pi with the deployed sketch
  `firmware/uav_classifier/uav_classifier.ino` (it already times `uav_predict()` with `micros()`).
  Not yet run (no ESP32 available). Meanwhile `model_bench_pi.c` times the same plain-C model (`uav_model.h`)
  on the Raspberry Pi gateway over all 3,141 windows and checks C = Python on every window; these are Pi timings,
  not ESP32 timings.

---


Everything in the revised manuscript that is marked **[TO FILL: ...]** comes from the steps below.
The analysis code that produced all other numbers is in `analysis/`: copy those `.py` files into `C:\uav_eval_v2` (they import your `export_to_esp32.py` and read `data\`) and run e.g. `py -3.13 final_model.py`. They also need `pip install lightgbm xgboost`.

## A. ESP32: footprint, on-board test and timing (comment 16) — ~30 min, needed for Table IX

1. Arduino IDE → open `uav_classifier_v2/uav_classifier_v2.ino` → board **ESP32 Dev Module** → **Upload**.
2. Copy the two compile lines ("Sketch uses … bytes (…%)", "Global variables use … bytes (…%)").
3. Close the Serial Monitor, then on the PC: `py -3.13 esp32_test_v2.py --port COM5`
   (on the Raspberry Pi, for the real gateway round trip: `python3 esp32_test_v2.py --port /dev/ttyUSB0`).
4. Send me `esp32_v2_summary.txt` plus the two compile lines.

The sketch now expects **28 values per line**: the 10 per-second features, then for packet rate, packet size,
latency, loss, speed and climb rate the mean, standard deviation and change over the last 3 s.
The Pi must compute these from the last three windows (see `analysis/final_model.py`, `add_temporal`).

## B. Raspberry Pi: repeated crypto benchmark (comment 15) — ~10 min, needed for Table X

```
pip install liboqs-python cryptography numpy
echo performance | sudo tee /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor
python3 pi_benchmark.py            # 1,000 repetitions of every operation + full revised re-key
echo ondemand | sudo tee /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor
```
Send me `pi_benchmark_summary.txt`.

Also needed from the Pi (comment 13): the log of the secure-gateway demonstration (163 packets),
to confirm the counts now written as **6 re-keys and 12 signatures including the initial handshake**.

## C. New simulator recordings (comments 1, 5, 7, 9) — needed to remove the main limitations

Keep everything else exactly as in the submitted dataset (same logger, ports, flight script, trimming).

| Set | What | Runs | Length | Purpose |
|---|---|---|---|---|
| C1 | **Attack start log**: in the attack script, write a UTC timestamp line `ATTACK_START <run_id> <time>` the moment the first fake packet is sent | all new attack runs | – | exact detection delay (comment 9) |
| C2 | **Impairment + attack at the same time**: start `netem_ramp.sh … abrupt 120`, then start one attack 30 s later | 10 (mix of types, incl. ≥3 spoof) | 120 s | attack on a degraded link (comment 5) |
| C3 | **Long constrained, gradual**: `netem_ramp.sh <iface> 14540 ramp 300` | 5 | 300 s | gradual degradation, P2 timers (comments 2, 7) |
| C4 | **Long constrained, abrupt**: `netem_ramp.sh <iface> 14540 abrupt 300` | 5 | 300 s | sudden-drop rule cost (comment 2) |
| C5 | **More spoofing and mild impairment**: spoof attacks; netem delay 40–80 ms | 6 + 4 | 60 s | the two weakest classes |
| C6 | **Attacks on the encrypted link** (needs Abhipriya's gateway with AES-GCM on the link): inject random frames, replay captured frames, flip bits in captured frames, flood | 8 | 60 s | link attacker A_link (comment 1) |

Label C2 runs `SUSPICIOUS` and give them run ids ending in the attack type plus `_impaired`.
For C6, log the gateway's counters each second as extra columns:
`gcm_fail`, `replay_reject`, `bad_fragment`, `sig_fail` (these replace the removed constant features).

Put the new CSVs in `C:\uav_eval_v2\data` with the same naming pattern and tell me — I will rerun
`analysis/ml_revision.py`, `final_model.py` and `policy_revision.py`, and update the tables and text.
