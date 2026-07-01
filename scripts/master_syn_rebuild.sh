#!/usr/bin/env bash
# ============================================================================
# Master driver: rebuild SYN AG tables (min-total-time max_group_size per scale)
# and re-run the SYN MPC experiment matrix. Fully unattended.
#
# Phases:
#   B  measure candidate max_group_size per scale -> pick min total e2e
#   C  rebuild production syn_<n>_rects AG + RSS shares with chosen M
#   C2 update SYN_VNMAX in prepare_all_datasets.sh (backup first)
#   D  re-run SYN MPC matrix (scales x k x 10 runs) with robust timeout/resume
#   E  aggregate + regenerate 3-dataset 1M comparison
#
# Logs to results/master_syn_rebuild.log . Idempotent / resumable.
# ============================================================================
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
ROOT="$(pwd)"
PY=python3
DATA="$ROOT/NN/data"
BIN="$ROOT/build/test_rect_knn_e2e_network"
LOG="$ROOT/results/master_syn_rebuild.log"
mkdir -p "$ROOT/results"
exec > >(tee -a "$LOG") 2>&1

SCALES=(1024 4096 16384 65536 262144 1048576)
KS=(20 30 40 50 60 70 80 90 100)
RUNS=10
RUN_TIMEOUT=600
REBUILT_ROOT="results/scaling_syn_rebuilt"

ts() { date '+%F %T'; }
say() { echo "[$(ts)] $*"; }

has_breakdown() { [ -f "$1" ] && grep -q '===BREAKDOWN===' "$1"; }

say "==================== MASTER SYN REBUILD START ===================="

# ---------------------------------------------------------------- Phase B
say "Phase B: measuring candidate max_group_size per scale (k=50)"
if [ ! -f /tmp/syn_sweep/chosen.json ]; then
    $PY scripts/measure_syn_groupsize.py
else
    say "Phase B already complete (chosen.json exists) — skipping"
fi
if [ ! -f /tmp/syn_sweep/chosen.json ]; then
    say "FATAL: Phase B produced no chosen.json"; exit 1
fi
say "Chosen max_group_size: $(cat /tmp/syn_sweep/chosen.json | tr -d '\n ')"

# ---------------------------------------------------------------- Phase C
say "Phase C: rebuilding production AG tables + shares with chosen M"
for n in "${SCALES[@]}"; do
    M=$($PY -c "import json;print(json.load(open('/tmp/syn_sweep/chosen.json'))['$n'])")
    prefix="$DATA/syn_${n}_rects"
    say "  scale=$n chosen M=$M -> rebuilding AG table"
    $PY scripts/sweep_syn_groupsize.py \
        --input "$DATA/syn_${n}_31bit.npy" \
        --cache /tmp/syn_sweep/nbr_${n}.npz \
        --build "$M" --output-prefix "$prefix"
    say "  scale=$n: AG shares"
    $PY scripts/prepare_ag_shares.py --input "${prefix}_ag.txt" --output-dir "$DATA"
    say "  scale=$n: rect shares (new point_to_group)"
    $PY scripts/prepare_rect_shares.py --input "${prefix}.txt" \
        --point-to-group "${prefix}_point_to_group.json" --output-dir "$DATA"
done

# ---------------------------------------------------------------- Phase C2
say "Phase C2: updating SYN_VNMAX in prepare_all_datasets.sh"
cp -p scripts/prepare_all_datasets.sh scripts/prepare_all_datasets.sh.bak_synrebuild
$PY - <<'PY'
import json, re
chosen = json.load(open('/tmp/syn_sweep/chosen.json'))
p = 'scripts/prepare_all_datasets.sh'
s = open(p).read()
for n, M in chosen.items():
    s = re.sub(rf'(SYN_VNMAX\[{n}\]=)\d+', rf'\g<1>{M}', s)
open(p, 'w').write(s)
print("updated SYN_VNMAX:", chosen)
PY

# ---------------------------------------------------------------- Phase D
say "Phase D: re-running SYN MPC matrix -> $REBUILT_ROOT"
PORT_CTR=$(( RANDOM % 3000 ))
done_cnt=0; skip_cnt=0; fail_cnt=0
for k in "${KS[@]}"; do
  for n in "${SCALES[@]}"; do
    dataset="syn_${n}_rects"
    out_dir="$REBUILT_ROOT/k${k}/${dataset}"
    mkdir -p "$out_dir"
    for run_id in $(seq 0 $((RUNS-1))); do
      o0="$out_dir/run_${run_id}_p0.txt"; o2="$out_dir/run_${run_id}_p2.txt"
      if has_breakdown "$o0" && has_breakdown "$o2"; then
        skip_cnt=$((skip_cnt+1)); continue
      fi
      ok=0
      for attempt in 1 2 3; do
        pkill -9 -f test_rect_knn_e2e_network 2>/dev/null; sleep 1
        PORT_CTR=$(( (PORT_CTR+1) % 6000 )); base=$(( 41000 + PORT_CTR*4 ))
        p0p1=$base; p0p2=$((base+1)); p1p2=$((base+2))
        o1="$out_dir/run_${run_id}_p1.txt"
        args="--data_dir $DATA --dataset $dataset --vn_dir $DATA --k $k --scmpgroupsize 12"
        timeout $RUN_TIMEOUT "$BIN" --party 0 --p0_port_p1 $p0p1 --p0_port_p2 $p0p2 $args >"$o0" 2>&1 &
        pid0=$!; sleep 1
        timeout $RUN_TIMEOUT "$BIN" --party 1 --p0_ip 127.0.0.1 --p0_port_p1 $p0p1 --p1_port_p2 $p1p2 $args >"$o1" 2>&1 &
        pid1=$!; sleep 2
        timeout $RUN_TIMEOUT "$BIN" --party 2 --p0_ip 127.0.0.1 --p0_port_p2 $p0p2 --p1_ip 127.0.0.1 --p1_port_p2 $p1p2 $args >"$o2" 2>&1 &
        pid2=$!
        wait $pid0 $pid1 $pid2 2>/dev/null
        kill -9 $pid0 $pid1 $pid2 2>/dev/null
        if has_breakdown "$o0" && has_breakdown "$o2"; then ok=1; break; fi
        sleep 1
      done
      if [ $ok -eq 1 ]; then done_cnt=$((done_cnt+1));
        [ $((done_cnt % 20)) -eq 0 ] && say "  progress: done=$done_cnt skip=$skip_cnt fail=$fail_cnt (k=$k n=$n run=$run_id)"
      else fail_cnt=$((fail_cnt+1)); say "  FAIL k=$k n=$n run=$run_id"; fi
    done
  done
  say "Phase D: finished k=$k (done=$done_cnt skip=$skip_cnt fail=$fail_cnt)"
done
say "Phase D complete: done=$done_cnt skip=$skip_cnt fail=$fail_cnt"

# ---------------------------------------------------------------- Phase E
say "Phase E: aggregating"
$PY scripts/aggregate_syn.py --results-root "$REBUILT_ROOT" \
    --output "$REBUILT_ROOT/summary.txt" || say "WARN: aggregate_syn failed"
$PY scripts/build_3dataset_1M_comparison.py || say "WARN: 3-dataset comparison failed"

say "==================== MASTER SYN REBUILD DONE ===================="
