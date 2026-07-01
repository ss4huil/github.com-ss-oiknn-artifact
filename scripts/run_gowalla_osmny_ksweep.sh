#!/usr/bin/env bash
# Robust, resume-capable driver for Gowalla + OSMNY MPC kNN experiments,
# k = 20,30,...,90 across six scales, 10 runs each.
# Fixes over the first version:
#   * per-run hard timeout so a hung party can never deadlock the batch
#   * guaranteed kill of all 3 party PIDs after every run (no orphans holding ports)
#   * resume: skip a run whose p0+p2 outputs already contain a valid BREAKDOWN
#   * unique monotonic ports across attempts to dodge TIME_WAIT bind collisions
# Output layout matches scripts/aggregate_scaling.py:
#   results/scaling_k<K>/<dataset>/run_<i>_p<party>.txt
set -uo pipefail

BIN="${BIN:-./build/test_rect_knn_e2e_network}"
DATA_DIR="${DATA_DIR:-NN/data}"
GSIZE="${GSIZE:-12}"
RUNS="${RUNS:-10}"
KS="${KS:-20 30 40 50 60 70 80 90}"
RUN_TIMEOUT="${RUN_TIMEOUT:-300}"   # seconds; ceiling per single run
P0_IP="127.0.0.1"

GOWALLA=(gowalla_1k_rects gowalla_4k_rects gowalla_16k_rects \
         gowalla_64k_rects gowalla_256k_rects gowalla_1m_rects)
OSMNY=(osmny_1024_t100_rects osmny_4096_t100_rects osmny_16384_t100_rects \
       osmny_65536_t200_rects osmny_262144_t300_rects osmny_1m_t600_rects)
DATASETS=("${GOWALLA[@]}" "${OSMNY[@]}")

LOG="${LOG:-/tmp/ksweep_progress.log}"

has_breakdown() { [ -f "$1" ] && grep -q '===BREAKDOWN===' "$1"; }

# monotonic port counter, persisted so relaunches keep advancing
PORT_CTR=$(( (RANDOM % 4000) ))

run_one() {
    local dataset="$1" k="$2" run_id="$3" out_dir="$4"
    mkdir -p "$out_dir"
    local o0="$out_dir/run_${run_id}_p0.txt"
    local o1="$out_dir/run_${run_id}_p1.txt"
    local o2="$out_dir/run_${run_id}_p2.txt"
    local args="--data_dir $DATA_DIR --dataset $dataset --vn_dir $DATA_DIR --k $k --scmpgroupsize $GSIZE"

    PORT_CTR=$(( (PORT_CTR + 1) % 5000 ))
    local base=$(( 40000 + PORT_CTR * 4 ))
    local p0p1=$((base + 0)) p0p2=$((base + 1)) p1p2=$((base + 2))

    timeout "$RUN_TIMEOUT" $BIN --party 0 --p0_port_p1 $p0p1 --p0_port_p2 $p0p2 $args > "$o0" 2>&1 &
    local pid0=$!
    sleep 1
    timeout "$RUN_TIMEOUT" $BIN --party 1 --p0_ip $P0_IP --p0_port_p1 $p0p1 --p1_port_p2 $p1p2 $args > "$o1" 2>&1 &
    local pid1=$!
    sleep 2
    timeout "$RUN_TIMEOUT" $BIN --party 2 --p0_ip $P0_IP --p0_port_p2 $p0p2 --p1_ip $P0_IP --p1_port_p2 $p1p2 $args > "$o2" 2>&1 &
    local pid2=$!

    wait $pid0 $pid1 $pid2 2>/dev/null
    # guarantee no orphan survives holding a port
    kill -9 $pid0 $pid1 $pid2 2>/dev/null

    has_breakdown "$o0" && has_breakdown "$o2"
}

# fresh slate for the progress log only if starting clean; keep history otherwise
[ -f "$LOG" ] || : > "$LOG"
echo "=== driver (re)started $(wc -l < "$LOG") prior log lines ===" >> "$LOG"

done_cnt=0 fail_cnt=0 skip_cnt=0
for k in $KS; do
    for dataset in "${DATASETS[@]}"; do
        out_dir="results/scaling_k${k}/${dataset}"
        for run_id in $(seq 0 $((RUNS - 1))); do
            if has_breakdown "$out_dir/run_${run_id}_p0.txt" && \
               has_breakdown "$out_dir/run_${run_id}_p2.txt"; then
                skip_cnt=$((skip_cnt + 1))
                continue
            fi
            ok=0
            for attempt in 1 2 3; do
                pkill -9 -f test_rect_knn_e2e_network 2>/dev/null
                sleep 1
                if run_one "$dataset" "$k" "$run_id" "$out_dir"; then ok=1; break; fi
                sleep 1
            done
            if [ $ok -eq 1 ]; then
                done_cnt=$((done_cnt + 1))
                echo "OK   k=$k $dataset run=$run_id" >> "$LOG"
            else
                fail_cnt=$((fail_cnt + 1))
                echo "FAIL k=$k $dataset run=$run_id" >> "$LOG"
            fi
        done
    done
    echo "=== done k=$k (new_ok=$done_cnt new_fail=$fail_cnt skipped=$skip_cnt) ===" >> "$LOG"
done
echo "ALL DONE new_ok=$done_cnt new_fail=$fail_cnt skipped=$skip_cnt" >> "$LOG"
