#!/usr/bin/env bash
set -euo pipefail

BIN="${BIN:-./build/test_rect_knn_e2e_network}"
DATA_DIR="${DATA_DIR:-NN/data}"
VN_DIR="${VN_DIR:-NN/data}"
DATASET="${DATASET:-gowalla_1m_rects}"
K="${K:-100}"
GSIZE="${GSIZE:-12}"
RUN_ID="${RUN_ID:-0}"

BASE_PORT=$((48200 + RUN_ID * 10))
P0_IP="127.0.0.1"
P0_PORT_P1=$((BASE_PORT + 1))
P0_PORT_P2=$((BASE_PORT + 2))
P1_PORT_P2=$((BASE_PORT + 3))

OUT_P0="/tmp/1m_k100_gsize${GSIZE}_run_${RUN_ID}_p0.txt"
OUT_P1="/tmp/1m_k100_gsize${GSIZE}_run_${RUN_ID}_p1.txt"
OUT_P2="/tmp/1m_k100_gsize${GSIZE}_run_${RUN_ID}_p2.txt"

BASE_ARGS="--data_dir $DATA_DIR --dataset $DATASET --vn_dir $VN_DIR --k $K --scmpgroupsize $GSIZE"

cleanup() {
    kill $(jobs -p) 2>/dev/null || true
    wait 2>/dev/null || true
}
trap cleanup EXIT

$BIN --party 0 --p0_port_p1 $P0_PORT_P1 --p0_port_p2 $P0_PORT_P2 $BASE_ARGS > "$OUT_P0" 2>&1 &
sleep 1
$BIN --party 1 --p0_ip $P0_IP --p0_port_p1 $P0_PORT_P1 --p1_port_p2 $P1_PORT_P2 $BASE_ARGS > "$OUT_P1" 2>&1 &
sleep 3
$BIN --party 2 --p0_ip $P0_IP --p0_port_p2 $P0_PORT_P2 --p1_ip $P0_IP --p1_port_p2 $P1_PORT_P2 $BASE_ARGS > "$OUT_P2" 2>&1 &

wait
