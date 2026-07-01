#!/usr/bin/env bash
set -euo pipefail

BIN="${BIN:-./build/test_rect_knn_e2e_network}"
DATA_DIR="${DATA_DIR:-NN/data}"
VN_DIR="${VN_DIR:-NN/data}"
DATASET="${DATASET:-gowalla_1m_rects}"
K="${K:-100}"
P0_IP="127.0.0.1"
P0_PORT_P1=18101
P0_PORT_P2=18102
P1_PORT_P2=18103

BASE_ARGS="--data_dir $DATA_DIR --dataset $DATASET --vn_dir $VN_DIR --k $K"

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

# Launch P0 and capture PID
$BIN --party 0 --p0_port_p1 $P0_PORT_P1 --p0_port_p2 $P0_PORT_P2 $BASE_ARGS > /tmp/p0_out.txt 2>&1 &
P0_PID=$!
wait_log /tmp/p0_out.txt "waiting for connection from client..."

# Launch P1 and capture PID
$BIN --party 1 --p0_ip $P0_IP --p0_port_p1 $P0_PORT_P1 --p1_port_p2 $P1_PORT_P2 $BASE_ARGS > /tmp/p1_out.txt 2>&1 &
P1_PID=$!
wait_log /tmp/p1_out.txt "waiting for connection from client..."

# Launch P2
$BIN --party 2 --p0_ip $P0_IP --p0_port_p2 $P0_PORT_P2 --p1_ip $P0_IP --p1_port_p2 $P1_PORT_P2 $BASE_ARGS > /tmp/p2_out.txt 2>&1 &
P2_PID=$!

# Attach perf to P0 and P1
PERF_EVENTS="cycles,instructions,cache-references,cache-misses,branch-misses,page-faults,context-switches"
sudo perf stat -e "$PERF_EVENTS" -p "$P0_PID" > /tmp/perf_p0.txt 2>&1 &
PERF_P0_PID=$!
sudo perf stat -e "$PERF_EVENTS" -p "$P1_PID" > /tmp/perf_p1.txt 2>&1 &
PERF_P1_PID=$!

# Wait for the actual protocol to finish
wait "$P0_PID"
wait "$P1_PID"
wait "$P2_PID"

# Give perf a moment to flush
sleep 1
kill $PERF_P0_PID $PERF_P1_PID 2>/dev/null || true
wait 2>/dev/null || true

echo "===== P0 perf ====="
cat /tmp/perf_p0.txt
echo ""
echo "===== P1 perf ====="
cat /tmp/perf_p1.txt
echo ""
echo "===== P0 output (tail) ====="
tail -40 /tmp/p0_out.txt
echo ""
echo "===== P1 output (tail) ====="
tail -40 /tmp/p1_out.txt
echo ""
echo "===== P2 output (tail) ====="
tail -20 /tmp/p2_out.txt
