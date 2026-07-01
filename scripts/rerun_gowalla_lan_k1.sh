#!/usr/bin/env bash
# ============================================================================
# Re-run Gowalla LAN k=1 experiments (all 6 scales) with 10 runs.
# No network shaping. Outputs overwrite results/scaling_k1/.
# ============================================================================
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
ROOT="$(pwd)"
DATA="$ROOT/NN/data"
BIN="$ROOT/build/test_rect_knn_e2e_network"

K=1
GSIZE=12
RUNS=10
RUN_TIMEOUT=300
BASE="results/scaling_k1"
LOG="$ROOT/$BASE/rerun_k1.log"
mkdir -p "$ROOT/$BASE"
exec > >(tee -a "$LOG") 2>&1

ts() { date '+%F %T'; }
say() { echo "[$(ts)] $*"; }
has_breakdown() { [ -f "$1" ] && grep -q '===BREAKDOWN===' "$1"; }

cleanup() { pkill -9 -f test_rect_knn_e2e_network 2>/dev/null; }
trap cleanup EXIT INT TERM

GOWALLA=(gowalla_1k_rects gowalla_4k_rects gowalla_16k_rects gowalla_64k_rects gowalla_256k_rects gowalla_1m_rects)

say "==================== Gowalla LAN k=1 re-run ($RUNS runs x ${#GOWALLA[@]} datasets) ===================="

PORT_CTR=$(( RANDOM % 3000 ))
run_done=0; run_fail=0
for ds in "${GOWALLA[@]}"; do
  out_dir="$BASE/${ds}"
  mkdir -p "$out_dir"
  say "run  k=$K $ds (need $RUNS)"
  for run_id in $(seq 0 $((RUNS-1))); do
    o0="$out_dir/run_${run_id}_p0.txt"; o1="$out_dir/run_${run_id}_p1.txt"; o2="$out_dir/run_${run_id}_p2.txt"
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
  say "done k=$K $ds (cum done=$run_done fail=$run_fail)"
done
say "ALL DONE: done=$run_done fail=$run_fail"
say "==================== Gowalla LAN k=1 re-run END ===================="
