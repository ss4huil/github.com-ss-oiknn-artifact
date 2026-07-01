#!/usr/bin/env bash
set -euo pipefail

BIN="${BIN:-./build/test_rect_knn_e2e_network}"
DATA_DIR="${DATA_DIR:-NN/data}"
VN_DIR="${VN_DIR:-NN/data}"
DATASET="${DATASET:-gowalla_1m_rects}"
K="${K:-1}"
P0_IP="127.0.0.1"
P0_PORT_P1=18101
P0_PORT_P2=18102
P1_PORT_P2=18103

VN_DATASET="${VN_DATASET:-}"

BASE_ARGS="--data_dir $DATA_DIR --dataset $DATASET --vn_dir $VN_DIR --k $K"
if [ -n "$VN_DATASET" ]; then
  BASE_ARGS="$BASE_ARGS --vn_dataset $VN_DATASET"
fi

# 等待日志文件中出现指定关键字（表示该 party 已完成数据加载并开始监听）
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

$BIN --party 0 --p0_port_p1 $P0_PORT_P1 --p0_port_p2 $P0_PORT_P2 $BASE_ARGS > /tmp/p0_out.txt 2>&1 &
wait_log /tmp/p0_out.txt "waiting for connection from client..."

$BIN --party 1 --p0_ip $P0_IP --p0_port_p1 $P0_PORT_P1 --p1_port_p2 $P1_PORT_P2 $BASE_ARGS > /tmp/p1_out.txt 2>&1 &
# P1 先作为客户端连接 P0，然后再开始监听 P2；必须等 P1 也开始监听才能启动 P2
wait_log /tmp/p1_out.txt "waiting for connection from client..."

$BIN --party 2 --p0_ip $P0_IP --p0_port_p2 $P0_PORT_P2 --p1_ip $P0_IP --p1_port_p2 $P1_PORT_P2 $BASE_ARGS > /tmp/p2_out.txt 2>&1 &

wait

echo "===== P0 output ====="
cat /tmp/p0_out.txt
echo "===== P1 output ====="
cat /tmp/p1_out.txt
echo "===== P2 output ====="
cat /tmp/p2_out.txt
