#!/usr/bin/env bash
set -euo pipefail

BIN="${BIN:-./build/test_rect_knn_e2e_network}"
DATA_DIR="${DATA_DIR:-NN/data}"
VN_DIR="${VN_DIR:-NN/data}"
DATASET="${DATASET:-gowalla_1m_rects}"
K="${K:-1}"
QUERY_SEED="${QUERY_SEED:-12345}"
OUT_DIR="${OUT_DIR:-results/mpc_osmny_multi}"
RUN_ID="${RUN_ID:-0}"
VN_DATASET="${VN_DATASET:-}"

P0_IP="127.0.0.1"
P0_PORT_P1=18101
P0_PORT_P2=18102
P1_PORT_P2=18103

BASE_ARGS="--data_dir $DATA_DIR --dataset $DATASET --vn_dir $VN_DIR --k $K --query_seed $QUERY_SEED"
if [ -n "$VN_DATASET" ]; then
  BASE_ARGS="$BASE_ARGS --vn_dataset $VN_DATASET"
fi

mkdir -p "$OUT_DIR"

P0_LOG="$OUT_DIR/${DATASET}_k${K}_run_${RUN_ID}_p0.txt"
P1_LOG="$OUT_DIR/${DATASET}_k${K}_run_${RUN_ID}_p1.txt"
P2_LOG="$OUT_DIR/${DATASET}_k${K}_run_${RUN_ID}_p2.txt"

wait_log() {
    local file=$1 keyword=$2
    local max_wait=${3:-600}
    for i in $(seq 1 $max_wait); do
        if [[ -f "$file" ]] && grep -q "$keyword" "$file"; then
            return 0
        fi
        sleep 0.2
    done
    echo "Timeout waiting for '$keyword' in $file" >&2
    return 1
}

cleanup() {
    kill $(jobs -p) 2>/dev/null || true
    wait 2>/dev/null || true
}
trap cleanup EXIT

$BIN --party 0 --p0_port_p1 $P0_PORT_P1 --p0_port_p2 $P0_PORT_P2 $BASE_ARGS > "$P0_LOG" 2>&1 &
wait_log "$P0_LOG" "waiting for connection from client..."

$BIN --party 1 --p0_ip $P0_IP --p0_port_p1 $P0_PORT_P1 --p1_port_p2 $P1_PORT_P2 $BASE_ARGS > "$P1_LOG" 2>&1 &
wait_log "$P1_LOG" "waiting for connection from client..."

$BIN --party 2 --p0_ip $P0_IP --p0_port_p2 $P0_PORT_P2 --p1_ip $P0_IP --p1_port_p2 $P1_PORT_P2 $BASE_ARGS > "$P2_LOG" 2>&1 &

wait
