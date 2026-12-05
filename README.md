# Quantum-Secure Adaptive UAV Communication Gateway — dataset and code

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24592110.svg)](https://doi.org/10.5281/zenodo.24592110)

Dataset, classifier code, ESP32 firmware and analysis scripts for the paper
**"Quantum-Secure Adaptive UAV Communication Gateway Using ML and Post-Quantum Cryptography for Resource-Constrained UAVs"**
(A. Srivastava, N. K. C D, S. R — School of Electronics Engineering (SENSE), Vellore Institute of Technology).

## Dataset (`data/`)
MAVLink link-state data recorded in PX4 software-in-the-loop with Gazebo (X500 quadcopter, Ubuntu 22.04 VM),
one feature row per second, 60 recording runs (20 per class), 3,501 logged seconds
(3,141 after removing the first 4 s and last 2 s of each run).

| File | Content |
|---|---|
| `normal_auto_20261027_135638.csv`, `normal_auto_20261027_142026.csv` | NORMAL segments, sessions A and B (clean link) |
| `constrained_auto_20261027_135638.csv`, `constrained_auto_20261027_142026.csv` | CONSTRAINED segments, sessions A and B (Linux `tc netem` delay 40–500 ms, loss 2–30 %, optional rate limit) |
| `suspicious_auto_20261027_152330.csv` | SUSPICIOUS runs: injected vehicle-side MAVLink attacks (spoof, mode, flood, mixed; 2–40 fake packets/s) |
| `uav_telemetry_combined_data.csv` | All five files combined (3,501 rows), with a `source_file` column |

Columns: `timestamp, run_id, packet_rate_hz, packet_size_bytes, latency_ms` (MAVLink TIMESYNC round trip),
`packet_loss_pct` (sequence-number gaps), `vehicle_speed_mps, altitude_m, altitude_change_mps, cpu_load_pct, ram_usage_pct`
(logged but not used: they measure the simulator VM), `mode_switches_last_5s, auth_failure_flag, anomaly_score`
(placeholders, always 0), `packet_type, flight_mode, gps_status, label`.
The attack type is the last part of each SUSPICIOUS `run_id`. Attack start times were not logged.

## Code
- `src/` — data loading, training and evaluation (`export_to_esp32.py`: loader, encoding, model, C export;
  `train_uav_classifier.py`: held-out split, Decision Tree vs Random Forest; `eval_believable.py`: run-grouped CV,
  cross-session test, ablations; `visualize_uav_project.py`: figures; `esp32_serial_test.py`: board test).
- `firmware/` — ESP32 sketches with the deployed Random Forest (`uav_model.h`, 15 trees, depth 6, 13 inputs, plain C).
- `esp32_test_50/` — 50-reading on-board test and results.
- `analysis/` — revision analyses: comparison models, 10 repeated splits, bootstrap intervals, detection delay,
  leave-one-attack-type-out test, C-vs-Python check, post-quantum workload model. See `analysis/README_verification.txt`.
- `results/` — reports and figures produced by the scripts.
- `revision_kit/` — Raspberry Pi crypto benchmark (`pqc_benchmark_pi.py`), ESP32 timing and round-trip test
  (`esp32_timing.py`) and netem scripts; see `revision_kit/README_experiments.md`.
- `results/revision/` — Raspberry Pi benchmark results (`pqc_bench_summary.json`) and per-run detection delay
  (`detection_delay_table.csv`, from `analysis/detection_delay_check.py`).

Put the `src/` and `analysis/` scripts next to the `data/` folder and run them with Python 3.11+
(`pip install numpy pandas scikit-learn matplotlib lightgbm xgboost`).

## Licence
Code: MIT (see `LICENSE`). Dataset (`data/`): Creative Commons Attribution 4.0 International (CC BY 4.0).

## Citation
See `CITATION.cff`. Please cite the archived release, doi: [10.5281/zenodo.24592110](https://doi.org/10.5281/zenodo.24592110), and the paper.
