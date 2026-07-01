#!/usr/bin/env bash
# ============================================================================
# WAN-shaped run for k=1 on Gowalla and SYN, all 6 scales.
#
# Network model: tc netem on loopback, delay 49ms (one-way), rate 2500mbit.
# 5 runs per (dataset, scale) combo. scmpgroupsize 12.
# Output: results/wan_2p5gbps_lat49/k1/<dataset>/
# ============================================================================
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
ROOT="$(pwd)"
DATA="$ROOT/NN/data"
BIN="$ROOT/build/test_rect_knn_e2e_network"

DELAY_MS=49
RATE=2500mbit
K=1
GSIZE=12
RUNS=5
RUN_TIMEOUT=900

GOWALLA=(gowalla_1k_rects gowalla_4k_rects gowalla_16k_rects gowalla_64k_rects gowalla_256k_rects gowalla_1m_rects)
SYN=(syn_1024_rects syn_4096_rects syn_16384_rects syn_65536_rects syn_262144_rects syn_1048576_rects)
ALL_DS=("${GOWALLA[@]}" "${SYN[@]}")

BASE="results/wan_2p5gbps_lat49"
LOG="$ROOT/$BASE/run_k1.log"
mkdir -p "$ROOT/$BASE"
exec > >(tee -a "$LOG") 2>&1

ts() { date '+%F %T'; }
say() { echo "[$(ts)] $*"; }
has_breakdown() { [ -f "$1" ] && grep -q '===BREAKDOWN===' "$1"; }
valid_runs() {
  local d="$1" c=0 i
  for i in $(seq 0 $((RUNS-1))); do
    has_breakdown "$d/run_${i}_p0.txt" && has_breakdown "$d/run_${i}_p2.txt" && c=$((c+1))
  done
  echo $c
}

shape_on() {
  sudo tc qdisc del dev lo root 2>/dev/null
  sudo tc qdisc add dev lo root netem delay ${DELAY_MS}ms rate ${RATE}
  say "shaping ON: $(tc qdisc show dev lo)"
}
shape_off() { sudo tc qdisc del dev lo root 2>/dev/null; say "shaping OFF"; }
cleanup() { pkill -9 -f test_rect_knn_e2e_network 2>/dev/null; shape_off; }
trap cleanup EXIT INT TERM

TOTAL=$(( ${#ALL_DS[@]} ))
say "==================== WAN k=1 START ($TOTAL datasets x $RUNS runs) ===================="
shape_on

PORT_CTR=$(( RANDOM % 3000 ))
run_done=0; run_skip=0; run_fail=0
for ds in "${ALL_DS[@]}"; do
  out_dir="$BASE/k${K}/${ds}"
  mkdir -p "$out_dir"
  have=$(valid_runs "$out_dir")
  if [ "$have" -ge "$RUNS" ]; then
    run_skip=$((run_skip+have))
    say "skip k=$K $ds (have $have>=$RUNS valid)"
    continue
  fi
  say "run  k=$K $ds (have $have, need $RUNS)"
  for run_id in $(seq 0 $((RUNS-1))); do
    o0="$out_dir/run_${run_id}_p0.txt"; o1="$out_dir/run_${run_id}_p1.txt"; o2="$out_dir/run_${run_id}_p2.txt"
    if has_breakdown "$o0" && has_breakdown "$o2"; then run_skip=$((run_skip+1)); continue; fi
    ok=0
    for attempt in 1 2 3; do
      pkill -9 -f test_rect_knn_e2e_network 2>/dev/null; sleep 1
      PORT_CTR=$(( (PORT_CTR+1) % 6000 )); base=$(( 45000 + PORT_CTR*4 ))
      p0p1=$base; p0p2=$((base+1)); p1p2=$((base+2))
      args="--data_dir $DATA --dataset $ds --vn_dir $DATA --k $K --scmpgroupsize $GSIZE"
      timeout $RUN_TIMEOUT "$BIN" --party 0 --p0_port_p1 $p0p1 --p0_port_p2 $p0p2 $args >"$o0" 2>&1 &
      pid0=$!; sleep 1
      timeout $RUN_TIMEOUT "$BIN" --party 1 --p0_ip 127.0.0.1 --p0_port_p1 $p0p1 --p1_port_p2 $p1p2 $args >"$o1" 2>&1 &
      pid1=$!; sleep 3
      timeout $RUN_TIMEOUT "$BIN" --party 2 --p0_ip 127.0.0.1 --p0_port_p2 $p0p2 --p1_ip 127.0.0.1 --p1_port_p2 $p1p2 $args >"$o2" 2>&1 &
      pid2=$!
      wait $pid0 $pid1 $pid2 2>/dev/null
      kill -9 $pid0 $pid1 $pid2 2>/dev/null
      if has_breakdown "$o0" && has_breakdown "$o2"; then ok=1; break; fi
      say "    retry k=$K $ds run=$run_id attempt=$attempt failed"
      sleep 2
    done
    if [ $ok -eq 1 ]; then run_done=$((run_done+1));
    else run_fail=$((run_fail+1)); say "    FAIL k=$K $ds run=$run_id"; fi
  done
  say "done k=$K $ds (cum done=$run_done skip=$run_skip fail=$run_fail)"
done
say "ALL DONE: done=$run_done skip=$run_skip fail=$run_fail"
say "==================== WAN k=1 END ===================="
