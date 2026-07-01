#!/usr/bin/env bash
set -euo pipefail

# 10-run batch for OSMNY final recommended thresholds
BEST=(
    "1024:100"
    "4096:100"
    "16384:100"
    "65536:200"
    "262144:300"
    "1m:600"
)
KS=(1 10 100)
RUNS=10
BASE_SEED=12345

cd "$(dirname "${BASH_SOURCE[0]}")/.."

for spec in "${BEST[@]}"; do
    N=${spec%%:*}
    T=${spec##*:}
    DATASET="osmny_${N}_t${T}_rects"
    VN_DATASET="osmny_${N}_rects_ag"
    for K in "${KS[@]}"; do
        OUT_DIR="results/mpc_osmny_multi/k${K}"
        mkdir -p "$OUT_DIR"
        for RUN in $(seq 0 $((RUNS-1))); do
            SEED=$((BASE_SEED + RUN))
            echo "[$(date +%H:%M:%S)] N=$N T=$T K=$K RUN=$RUN SEED=$SEED"
            DATASET="$DATASET" VN_DATASET="$VN_DATASET" K="$K" QUERY_SEED="$SEED" OUT_DIR="$OUT_DIR" RUN_ID="$RUN" ./scripts/run_knn_network_seed.sh
        done
    done
done

echo "All multi-seed runs completed."
