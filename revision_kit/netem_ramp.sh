#!/usr/bin/env bash
# Gradual (and optionally abrupt) link degradation on the logger's MAVLink port, for long CONSTRAINED runs.
# Reviewer comments 2 and 7: constrained segments of >= 300 s, and gradual degradation (distance-like)
# in addition to the abrupt netem switch used so far.
#
# Usage (inside the Ubuntu VM, as root):
#   sudo ./netem_ramp.sh <iface> <port> <mode> [duration_s]
#     mode = ramp    : delay 40 -> 500 ms and loss 2 -> 30 % in 30 equal steps over the first 120 s, then hold
#            abrupt  : full impairment at once (as in the submitted dataset), then hold
#   example: sudo ./netem_ramp.sh lo 14540 ramp 300
# The script prints one line per change with a UTC timestamp; save it next to the logger CSV
#   sudo ./netem_ramp.sh lo 14540 ramp 300 | tee netem_ramp_$(date +%Y%m%d_%H%M%S).log
set -euo pipefail
IF=${1:?iface}; PORT=${2:?port}; MODE=${3:?ramp|abrupt}; DUR=${4:-300}
DMIN=40; DMAX=500; LMIN=2; LMAX=30; STEPS=30; RAMP=120

cleanup() { tc qdisc del dev "$IF" root 2>/dev/null || true; echo "$(date -u +%FT%T.%3NZ) netem removed"; }
trap cleanup EXIT

tc qdisc del dev "$IF" root 2>/dev/null || true
tc qdisc add dev "$IF" root handle 1: prio
tc filter add dev "$IF" protocol ip parent 1:0 prio 1 u32 match ip dport "$PORT" 0xffff flowid 1:3
tc filter add dev "$IF" protocol ip parent 1:0 prio 1 u32 match ip sport "$PORT" 0xffff flowid 1:3

apply() {  # delay_ms loss_pct
  local d=$1 l=$2 j=$(( $1 / 4 ))
  if tc qdisc show dev "$IF" | grep -q "parent 1:3"; then
    tc qdisc change dev "$IF" parent 1:3 handle 30: netem delay "${d}ms" "${j}ms" loss "${l}%"
  else
    tc qdisc add dev "$IF" parent 1:3 handle 30: netem delay "${d}ms" "${j}ms" loss "${l}%"
  fi
  echo "$(date -u +%FT%T.%3NZ) delay_ms=$d jitter_ms=$j loss_pct=$l"
}

START=$(date +%s)
if [ "$MODE" = "ramp" ]; then
  for i in $(seq 0 $STEPS); do
    d=$(( DMIN + (DMAX - DMIN) * i / STEPS )); l=$(( LMIN + (LMAX - LMIN) * i / STEPS ))
    apply "$d" "$l"; sleep $(( RAMP / STEPS ))
  done
else
  apply "$DMAX" "$LMAX"
fi
while [ $(( $(date +%s) - START )) -lt "$DUR" ]; do sleep 1; done
