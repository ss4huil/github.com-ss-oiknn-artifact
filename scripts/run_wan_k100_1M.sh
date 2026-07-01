#!/usr/bin/env bash
# ============================================================================
# WAN-shaped re-run of the three 1M datasets at k=100.
#
# Network model: tc netem on loopback with
#     delay 49ms   (one-way link latency = 49ms  ->  RTT ~= 98ms)
#     rate 2500mbit (2.5 Gbps bandwidth cap)
# Faithfully reproduces a 49ms one-way WAN link between the 3 parties.
#
# Datasets : gowalla_1m_rects, osmny_1m_t600_rects, syn_1048576_rects
# k=100, N=2^20, 10 runs each, scmpgroupsize 12 (matches the LAN baseline).
#
# Runs sequentially (datasets/runs never overlap) so the shared shaped
# loopback is never contended. Idempotent / resumable / retrying.
# tc qdisc is always removed on exit (trap), even on Ctrl-C / failure.
# ============================================================================
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
ROOT="$(pwd)"
DATA="$ROOT/NN/data"
BIN="$ROOT/build/test_rect_knn_e2e_network"

DELAY_MS=49
RATE=2500mbit
K=100
GSIZE=12
RUNS=10
RUN_TIMEOUT=900
OUT_ROOT="results/wan_2p5gbps_lat49/k${K}"
LOG="$ROOT/results/wan_2p5gbps_lat49/run.log"
DATASETS=(gowalla_1m_rects osmny_1m_t600_rects syn_1048576_rects)

mkdir -p "$ROOT/$OUT_ROOT"
exec > >(tee -a "$LOG") 2>&1

ts() { date '+%F %T'; }
say() { echo "[$(ts)] $*"; }
has_breakdown() { [ -f "$1" ] && grep -q '===BREAKDOWN===' "$1"; }

shape_on() {
    sudo tc qdisc del dev lo root 2>/dev/null
    sudo tc qdisc add dev lo root netem delay ${DELAY_MS}ms rate ${RATE}
    say "shaping ON: $(tc qdisc show dev lo)"
}
shape_off() {
    sudo tc qdisc del dev lo root 2>/dev/null
    say "shaping OFF: $(tc qdisc show dev lo)"
}
cleanup() {
    pkill -9 -f test_rect_knn_e2e_network 2>/dev/null
    shape_off
}
trap cleanup EXIT INT TERM

say "==================== WAN k=100 1M START ===================="
shape_on
# sanity: confirm RTT
say "RTT check: $(ping -c 2 -i 0.3 127.0.0.1 | awk -F'/' '/rtt/{print $5\" ms avg\"}')"

PORT_CTR=$(( RANDOM % 3000 ))
done_cnt=0; skip_cnt=0; fail_cnt=0
for ds in "${DATASETS[@]}"; do
  out_dir="$OUT_ROOT/${ds}"
  mkdir -p "$out_dir"
  for run_id in $(seq 0 $((RUNS-1))); do
    o0="$out_dir/run_${run_id}_p0.txt"; o1="$out_dir/run_${run_id}_p1.txt"; o2="$out_dir/run_${run_id}_p2.txt"
    if has_breakdown "$o0" && has_breakdown "$o2"; then
      skip_cnt=$((skip_cnt+1)); continue
    fi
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
      say "  retry ds=$ds run=$run_id attempt=$attempt failed"
      sleep 2
    done
    if [ $ok -eq 1 ]; then done_cnt=$((done_cnt+1));
      say "  ok ds=$ds run=$run_id (done=$done_cnt skip=$skip_cnt fail=$fail_cnt)"
    else fail_cnt=$((fail_cnt+1)); say "  FAIL ds=$ds run=$run_id"; fi
  done
  say "finished dataset $ds (done=$done_cnt skip=$skip_cnt fail=$fail_cnt)"
done
say "ALL DONE: done=$done_cnt skip=$skip_cnt fail=$fail_cnt"
say "==================== WAN k=100 1M END ===================="
