#!/usr/bin/env bash
# ============================================================================
# Full WAN matrix re-run: 3 dataset families x 6 scales x k in {20..100}.
#
# Network model: tc netem on loopback,  delay 49ms (one-way, RTT~98ms)
#                                        rate 2500mbit (2.5 Gbps).
# 5 runs per (dataset, k) combo (results are stable). scmpgroupsize 12.
# Mirrors the LAN matrix layout:  results/wan_2p5gbps_lat49/k<K>/<dataset>/
#
# Already-present combos with >=RUNS valid breakdowns are skipped (the
# 1M/k=100 combos done earlier at 10 runs are reused as-is).
# Sequential (no overlap) so the shared shaped loopback is never contended.
# Idempotent / resumable / retrying. tc qdisc always removed on exit.
# ============================================================================
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
ROOT="$(pwd)"
DATA="$ROOT/NN/data"
BIN="$ROOT/build/test_rect_knn_e2e_network"

DELAY_MS=49
RATE=2500mbit
GSIZE=12
RUNS=5
RUN_TIMEOUT=900
KS=(20 30 40 50 60 70 80 90 100)
# scale-ordered dataset names per family (ascending N: 1k 4k 16k 64k 256k 1M)
GOWALLA=(gowalla_1k_rects gowalla_4k_rects gowalla_16k_rects gowalla_64k_rects gowalla_256k_rects gowalla_1m_rects)
OSMNY=(osmny_1024_t100_rects osmny_4096_t100_rects osmny_16384_t100_rects osmny_65536_t200_rects osmny_262144_t300_rects osmny_1m_t600_rects)
SYN=(syn_1024_rects syn_4096_rects syn_16384_rects syn_65536_rects syn_262144_rects syn_1048576_rects)
ALL_DS=("${GOWALLA[@]}" "${OSMNY[@]}" "${SYN[@]}")

BASE="results/wan_2p5gbps_lat49"
LOG="$ROOT/$BASE/matrix.log"
mkdir -p "$ROOT/$BASE"
exec > >(tee -a "$LOG") 2>&1

ts() { date '+%F %T'; }
say() { echo "[$(ts)] $*"; }
has_breakdown() { [ -f "$1" ] && grep -q '===BREAKDOWN===' "$1"; }
valid_runs() {  # count runs in a dir that have p0 AND p2 breakdowns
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

# total combos for progress
TOTAL=$(( ${#KS[@]} * ${#ALL_DS[@]} ))
say "==================== FULL WAN MATRIX START ($TOTAL combos x up to $RUNS runs) ===================="
shape_on

PORT_CTR=$(( RANDOM % 3000 ))
combo=0; run_done=0; run_skip=0; run_fail=0
for k in "${KS[@]}"; do
  for ds in "${ALL_DS[@]}"; do
    combo=$((combo+1))
    out_dir="$BASE/k${k}/${ds}"
    mkdir -p "$out_dir"
    have=$(valid_runs "$out_dir")
    if [ "$have" -ge "$RUNS" ]; then
      run_skip=$((run_skip+have))
      say "[$combo/$TOTAL] skip k=$k $ds (have $have>=$RUNS valid)"
      continue
    fi
    say "[$combo/$TOTAL] run  k=$k $ds (have $have, need $RUNS)"
    for run_id in $(seq 0 $((RUNS-1))); do
      o0="$out_dir/run_${run_id}_p0.txt"; o1="$out_dir/run_${run_id}_p1.txt"; o2="$out_dir/run_${run_id}_p2.txt"
      if has_breakdown "$o0" && has_breakdown "$o2"; then run_skip=$((run_skip+1)); continue; fi
      ok=0
      for attempt in 1 2 3; do
        pkill -9 -f test_rect_knn_e2e_network 2>/dev/null; sleep 1
        PORT_CTR=$(( (PORT_CTR+1) % 6000 )); base=$(( 45000 + PORT_CTR*4 ))
        p0p1=$base; p0p2=$((base+1)); p1p2=$((base+2))
        args="--data_dir $DATA --dataset $ds --vn_dir $DATA --k $k --scmpgroupsize $GSIZE"
        timeout $RUN_TIMEOUT "$BIN" --party 0 --p0_port_p1 $p0p1 --p0_port_p2 $p0p2 $args >"$o0" 2>&1 &
        pid0=$!; sleep 1
        timeout $RUN_TIMEOUT "$BIN" --party 1 --p0_ip 127.0.0.1 --p0_port_p1 $p0p1 --p1_port_p2 $p1p2 $args >"$o1" 2>&1 &
        pid1=$!; sleep 3
        timeout $RUN_TIMEOUT "$BIN" --party 2 --p0_ip 127.0.0.1 --p0_port_p2 $p0p2 --p1_ip 127.0.0.1 --p1_port_p2 $p1p2 $args >"$o2" 2>&1 &
        pid2=$!
        wait $pid0 $pid1 $pid2 2>/dev/null
        kill -9 $pid0 $pid1 $pid2 2>/dev/null
        if has_breakdown "$o0" && has_breakdown "$o2"; then ok=1; break; fi
        say "    retry k=$k $ds run=$run_id attempt=$attempt failed"
        sleep 2
      done
      if [ $ok -eq 1 ]; then run_done=$((run_done+1));
      else run_fail=$((run_fail+1)); say "    FAIL k=$k $ds run=$run_id"; fi
    done
    say "[$combo/$TOTAL] done k=$k $ds (cum done=$run_done skip=$run_skip fail=$run_fail)"
  done
  say "==== finished k=$k (cum done=$run_done skip=$run_skip fail=$run_fail) ===="
done
say "ALL DONE: done=$run_done skip=$run_skip fail=$run_fail"
say "==================== FULL WAN MATRIX END ===================="
