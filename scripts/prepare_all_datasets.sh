#!/usr/bin/env bash
set -euo pipefail

# ============================================================================
# One-command data-preprocessing pipeline for the OiKNN secure kNN protocol.
#
# This script can optionally download the raw datasets first, then generate
# all 31-bit .npy files, adaptive rect cuttings, Voronoi/AG tables, and the
# final RSS binary share files consumed by the C++ protocol.
#
# Raw dataset sources:
#   Gowalla: https://snap.stanford.edu/data/loc-gowalla.html
#   OSMNY:   https://download.geofabrik.de/north-america/us/new-york.html
#
# Usage:
#   ./scripts/prepare_all_datasets.sh --download          # download + process all
#   ./scripts/prepare_all_datasets.sh --download --build  # download + process + build
#   ./scripts/prepare_all_datasets.sh --dataset osmny --scales 1024,4096,16384
# ============================================================================

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

GOWALLA_RAW="${REPO_ROOT}/datasets/loc-gowalla_totalCheckins.txt"
OSMNY_RAW="${REPO_ROOT}/datasets/new-york-latest.osm.pbf"
OUTPUT_DIR="${REPO_ROOT}/NN/data"
DATASET="all"
SCALES="all"
BUILD_CPP=0
DOWNLOAD=0

GOWALLA_URL="https://snap.stanford.edu/data/loc-gowalla_totalCheckins.txt.gz"
OSMNY_URL="https://download.geofabrik.de/north-america/us/new-york-latest.osm.pbf"

# ----------------------------------------------------------------------------
# Final experiment configurations
# ----------------------------------------------------------------------------
# Gowalla: (scale -> name, rect threshold, AG max-group-size / vnmax)
GOWALLA_NAME[1024]="1k"
GOWALLA_NAME[4096]="4k"
GOWALLA_NAME[16384]="16k"
GOWALLA_NAME[65536]="64k"
GOWALLA_NAME[262144]="256k"
GOWALLA_NAME[1048576]="1m"

GOWALLA_THRESH[1024]=30
GOWALLA_THRESH[4096]=50
GOWALLA_THRESH[16384]=60
GOWALLA_THRESH[65536]=200
GOWALLA_THRESH[262144]=400
GOWALLA_THRESH[1048576]=1500

GOWALLA_VNMAX[1024]=18
GOWALLA_VNMAX[4096]=23
GOWALLA_VNMAX[16384]=32
GOWALLA_VNMAX[65536]=40
GOWALLA_VNMAX[262144]=51
GOWALLA_VNMAX[1048576]=47

# OSMNY: (scale -> rect threshold, AG max-group-size / vnmax)
OSMNY_THRESH[1024]=100
OSMNY_THRESH[4096]=100
OSMNY_THRESH[16384]=100
OSMNY_THRESH[65536]=200
OSMNY_THRESH[262144]=300
OSMNY_THRESH[1048576]=600

OSMNY_VNMAX[1024]=26
OSMNY_VNMAX[4096]=32
OSMNY_VNMAX[16384]=38
OSMNY_VNMAX[65536]=58
OSMNY_VNMAX[262144]=71
OSMNY_VNMAX[1048576]=70

# SYN: (scale -> rect threshold, AG max-group-size / vnmax)
SYN_THRESH[1024]=100
SYN_THRESH[4096]=100
SYN_THRESH[16384]=100
SYN_THRESH[65536]=200
SYN_THRESH[262144]=300
SYN_THRESH[1048576]=1500

SYN_VNMAX[1024]=11
SYN_VNMAX[4096]=11
SYN_VNMAX[16384]=12
SYN_VNMAX[65536]=13
SYN_VNMAX[262144]=14
SYN_VNMAX[1048576]=24

ALL_SCALES=(1024 4096 16384 65536 262144 1048576)

# ----------------------------------------------------------------------------
usage() {
    cat <<EOF
Usage: $(basename "$0") [OPTIONS]

Options:
  --download           Download raw datasets before processing
  --gowalla-raw PATH   Path to loc-gowalla_totalCheckins.txt
  --osmny-raw PATH     Path to new-york-latest.osm.pbf
  --output-dir DIR     Output directory for .npy and .bin files (default: NN/data)
  --dataset DATASET    Process 'gowalla', 'osmny', 'syn', or 'all' (default: all)
  --scales SCALES      Comma-separated list of scales, or 'all' (default: all)
  --build              Also build the C++ binary after preparing data
  -h, --help           Show this help

Examples:
  $(basename "$0") --download
  $(basename "$0") --download --dataset osmny --scales 1024,4096 --build
EOF
}

# ----------------------------------------------------------------------------
parse_args() {
    while [[ $# -gt 0 ]]; do
        case "$1" in
            --download) DOWNLOAD=1; shift ;;
            --gowalla-raw) GOWALLA_RAW="$2"; shift 2 ;;
            --osmny-raw) OSMNY_RAW="$2"; shift 2 ;;
            --output-dir) OUTPUT_DIR="$2"; shift 2 ;;
            --dataset) DATASET="$2"; shift 2 ;;
            --scales) SCALES="$2"; shift 2 ;;
            --build) BUILD_CPP=1; shift ;;
            -h|--help) usage; exit 0 ;;
            *) echo "Unknown option: $1"; usage; exit 1 ;;
        esac
    done
}

# ----------------------------------------------------------------------------
download_file() {
    local url="$1"
    local output="$2"
    mkdir -p "$(dirname "${output}")"

    local has_wget=0
    local has_curl=0
    command -v wget >/dev/null 2>&1 && has_wget=1
    command -v curl >/dev/null 2>&1 && has_curl=1

    if [[ "${has_wget}" -eq 0 && "${has_curl}" -eq 0 ]]; then
        echo "ERROR: neither wget nor curl is available. Please install one of them."
        return 1
    fi

    # Try wget first; if it fails, fall back to curl.
    if [[ "${has_wget}" -eq 1 ]]; then
        echo "  Downloading with wget: ${url}"
        if wget -O "${output}" "${url}"; then
            return 0
        fi
        echo "  wget failed, trying curl ..."
    fi

    if [[ "${has_curl}" -eq 1 ]]; then
        echo "  Downloading with curl: ${url}"
        curl -L -o "${output}" "${url}"
        return $?
    fi

    echo "ERROR: download failed with both wget and curl."
    return 1
}

# ----------------------------------------------------------------------------
download_gowalla() {
    if [[ -f "${GOWALLA_RAW}" ]]; then
        echo "[Download] Gowalla raw file already exists: ${GOWALLA_RAW}"
        return 0
    fi
    local gz_path="${GOWALLA_RAW}.gz"
    if [[ ! -f "${gz_path}" ]]; then
        echo "[Download] Downloading Gowalla dataset ..."
        download_file "${GOWALLA_URL}" "${gz_path}"
    fi
    echo "[Download] Decompressing ${gz_path} ..."
    gunzip -c "${gz_path}" > "${GOWALLA_RAW}"
    echo "[Download] Gowalla ready: ${GOWALLA_RAW}"
}

# ----------------------------------------------------------------------------
download_osmny() {
    if [[ -f "${OSMNY_RAW}" ]]; then
        echo "[Download] OSMNY raw file already exists: ${OSMNY_RAW}"
        return 0
    fi
    echo "[Download] Downloading OSMNY PBF (this may take a while) ..."
    download_file "${OSMNY_URL}" "${OSMNY_RAW}"
    echo "[Download] OSMNY ready: ${OSMNY_RAW}"
}

# ----------------------------------------------------------------------------
ensure_gowalla_raw() {
    if [[ ! -f "${GOWALLA_RAW}" ]]; then
        if [[ "${DOWNLOAD}" -eq 1 ]]; then
            download_gowalla
        else
            echo "ERROR: Gowalla raw file not found: ${GOWALLA_RAW}"
            echo "       Run with --download to fetch it automatically, or download manually from:"
            echo "       https://snap.stanford.edu/data/loc-gowalla.html"
            return 1
        fi
    fi
}

# ----------------------------------------------------------------------------
ensure_osmny_raw() {
    if [[ ! -f "${OSMNY_RAW}" ]]; then
        if [[ "${DOWNLOAD}" -eq 1 ]]; then
            download_osmny
        else
            echo "ERROR: OSMNY raw file not found: ${OSMNY_RAW}"
            echo "       Run with --download to fetch it automatically, or download manually from:"
            echo "       https://download.geofabrik.de/north-america/us/new-york.html"
            return 1
        fi
    fi
}

# ----------------------------------------------------------------------------
prepare_gowalla() {
    echo "============================================================"
    echo "== Preparing Gowalla dataset"
    echo "============================================================"

    ensure_gowalla_raw

    echo "[Gowalla] Step 1/4: raw -> 31-bit .npy"
    python3 "${REPO_ROOT}/scripts/prepare_raw_gowalla.py" \
        --raw "${GOWALLA_RAW}" \
        --output-dir "${OUTPUT_DIR}"

    echo "[Gowalla] Step 2/4: generate N-point subsets"
    for n in "${SCALES_ARR[@]}"; do
        if [[ "$n" -eq 1048576 ]]; then
            continue  # 1M subset already produced by prepare_raw_gowalla.py
        fi
        python3 "${REPO_ROOT}/scripts/subsample_gowalla.py" --n "$n"
    done

    echo "[Gowalla] Step 3/4: rect cutting + AG table"
    for n in "${SCALES_ARR[@]}"; do
        local name="${GOWALLA_NAME[$n]}"
        local thresh="${GOWALLA_THRESH[$n]}"
        local vnmax="${GOWALLA_VNMAX[$n]}"
        local npy="${OUTPUT_DIR}/gowalla_${name}_31bit.npy"
        local rect="${OUTPUT_DIR}/gowalla_${name}_rects.txt"
        local prefix="${OUTPUT_DIR}/gowalla_${name}_rects"

        echo "  [scale=${n}] rect cutting (threshold=${thresh})"
        python3 "${REPO_ROOT}/scripts/generate_rect_dataset.py" \
            --input "${npy}" \
            --output "${rect}" \
            --threshold "${thresh}" --max-depth 25

        echo "  [scale=${n}] AG table (vnmax=${vnmax})"
        python3 "${REPO_ROOT}/scripts/build_ag_table.py" \
            --input "${npy}" \
            --output-prefix "${prefix}" \
            --max-group-size "${vnmax}"
    done

    echo "[Gowalla] Step 4/4: RSS shares"
    for n in "${SCALES_ARR[@]}"; do
        local name="${GOWALLA_NAME[$n]}"
        local rect="${OUTPUT_DIR}/gowalla_${name}_rects.txt"
        local prefix="${OUTPUT_DIR}/gowalla_${name}_rects"

        python3 "${REPO_ROOT}/scripts/prepare_rect_shares.py" \
            --input "${rect}" \
            --point-to-group "${prefix}_point_to_group.json" \
            --output-dir "${OUTPUT_DIR}"

        python3 "${REPO_ROOT}/scripts/prepare_ag_shares.py" \
            --input "${prefix}_ag.txt" \
            --output-dir "${OUTPUT_DIR}"
    done

    echo "[Gowalla] Done."
}

# ----------------------------------------------------------------------------
prepare_osmny() {
    echo "============================================================"
    echo "== Preparing OSMNY dataset"
    echo "============================================================"

    ensure_osmny_raw

    echo "[OSMNY] Step 1/5: raw OSM PBF -> 31-bit .npy"
    python3 "${REPO_ROOT}/scripts/prepare_raw_osmny.py" \
        --raw "${OSMNY_RAW}" \
        --output-dir "${OUTPUT_DIR}"

    echo "[OSMNY] Step 2/5: generate small N-point subsets (seed=42)"
    python3 - <<PY
import numpy as np
from pathlib import Path
src = np.load("${OUTPUT_DIR}/osmny_31bit.npy")
rng = np.random.default_rng(42)
for n in [1024, 4096, 16384, 65536, 262144]:
    idx = rng.choice(len(src), size=n, replace=False)
    out = Path("${OUTPUT_DIR}") / f"osmny_{n}_31bit.npy"
    np.save(out, src[idx].astype(np.uint32))
    print(f"  saved osmny_{n}_31bit.npy")
PY

    echo "[OSMNY] Step 3/5: build baseline AG tables (independent of rect threshold)"
    for n in "${SCALES_ARR[@]}"; do
        local vnmax="${OSMNY_VNMAX[$n]}"
        local npy="${OUTPUT_DIR}/osmny_${n}_31bit.npy"
        local prefix="${OUTPUT_DIR}/osmny_${n}_rects"

        echo "  [scale=${n}] AG table (vnmax=${vnmax})"
        python3 "${REPO_ROOT}/scripts/build_ag_table.py" \
            --input "${npy}" \
            --output-prefix "${prefix}" \
            --max-group-size "${vnmax}"
    done

    echo "[OSMNY] Step 4/5: rect cutting for each recommended threshold"
    for n in "${SCALES_ARR[@]}"; do
        local thresh="${OSMNY_THRESH[$n]}"
        local npy="${OUTPUT_DIR}/osmny_${n}_31bit.npy"
        local rect="${OUTPUT_DIR}/osmny_${n}_t${thresh}_rects.txt"

        echo "  [scale=${n}] rect cutting (threshold=${thresh})"
        python3 "${REPO_ROOT}/scripts/generate_rect_dataset.py" \
            --input "${npy}" \
            --output "${rect}" \
            --threshold "${thresh}" --max-depth 25
    done

    echo "[OSMNY] Step 5/5: RSS shares"
    for n in "${SCALES_ARR[@]}"; do
        local thresh="${OSMNY_THRESH[$n]}"
        local rect="${OUTPUT_DIR}/osmny_${n}_t${thresh}_rects.txt"
        local prefix="${OUTPUT_DIR}/osmny_${n}_rects"

        # Rect shares use the baseline point-to-group mapping
        python3 "${REPO_ROOT}/scripts/prepare_rect_shares.py" \
            --input "${rect}" \
            --point-to-group "${prefix}_point_to_group.json" \
            --output-dir "${OUTPUT_DIR}"

        # AG shares come from the baseline AG table
        python3 "${REPO_ROOT}/scripts/prepare_ag_shares.py" \
            --input "${prefix}_ag.txt" \
            --output-dir "${OUTPUT_DIR}"
    done

    echo "[OSMNY] Done."
}

# ----------------------------------------------------------------------------
prepare_syn() {
    echo "============================================================"
    echo "== Preparing SYN (synthetic uniform) dataset"
    echo "============================================================"

    echo "[SYN] Step 1/4: generate uniform random points + subsets"
    python3 "${REPO_ROOT}/scripts/generate_syn_data.py" \
        --total 2097152 \
        --output-dir "${OUTPUT_DIR}"

    echo "[SYN] Step 2/4: build baseline AG tables (independent of rect threshold)"
    for n in "${SCALES_ARR[@]}"; do
        local vnmax="${SYN_VNMAX[$n]}"
        local npy="${OUTPUT_DIR}/syn_${n}_31bit.npy"
        local prefix="${OUTPUT_DIR}/syn_${n}_rects"

        echo "  [scale=${n}] AG table (vnmax=${vnmax})"
        python3 "${REPO_ROOT}/scripts/build_ag_table.py" \
            --input "${npy}" \
            --output-prefix "${prefix}" \
            --max-group-size "${vnmax}"
    done

    echo "[SYN] Step 3/4: rect cutting for each recommended threshold"
    for n in "${SCALES_ARR[@]}"; do
        local thresh="${SYN_THRESH[$n]}"
        local npy="${OUTPUT_DIR}/syn_${n}_31bit.npy"
        local rect="${OUTPUT_DIR}/syn_${n}_rects.txt"

        echo "  [scale=${n}] rect cutting (threshold=${thresh})"
        python3 "${REPO_ROOT}/scripts/generate_rect_dataset.py" \
            --input "${npy}" \
            --output "${rect}" \
            --threshold "${thresh}" --max-depth 25
    done

    echo "[SYN] Step 4/4: RSS shares"
    for n in "${SCALES_ARR[@]}"; do
        local rect="${OUTPUT_DIR}/syn_${n}_rects.txt"
        local prefix="${OUTPUT_DIR}/syn_${n}_rects"

        python3 "${REPO_ROOT}/scripts/prepare_rect_shares.py" \
            --input "${rect}" \
            --point-to-group "${prefix}_point_to_group.json" \
            --output-dir "${OUTPUT_DIR}"

        python3 "${REPO_ROOT}/scripts/prepare_ag_shares.py" \
            --input "${prefix}_ag.txt" \
            --output-dir "${OUTPUT_DIR}"
    done

    echo "[SYN] Done."
}

# ----------------------------------------------------------------------------
build_cpp() {
    echo "============================================================"
    echo "== Building C++ protocol binary"
    echo "============================================================"
    mkdir -p "${REPO_ROOT}/build"
    cd "${REPO_ROOT}/build"
    cmake ..
    make -j"$(nproc)" test_rect_knn_e2e_network
    echo "[Build] Binary: ${REPO_ROOT}/build/test_rect_knn_e2e_network"
}

# ----------------------------------------------------------------------------
main() {
    parse_args "$@"

    mkdir -p "${OUTPUT_DIR}"

    # Resolve scales
    if [[ "${SCALES}" == "all" ]]; then
        SCALES_ARR=("${ALL_SCALES[@]}")
    else
        IFS=',' read -ra SCALES_ARR <<< "${SCALES}"
    fi

    echo "============================================================"
    echo "OiKNN data-preprocessing pipeline"
    echo "  repo root: ${REPO_ROOT}"
    echo "  output:    ${OUTPUT_DIR}"
    echo "  dataset:   ${DATASET}"
    echo "  scales:    ${SCALES_ARR[*]}"
    echo "  download:  ${DOWNLOAD}"
    echo "============================================================"

    case "${DATASET}" in
        gowalla)
            prepare_gowalla
            ;;
        osmny)
            prepare_osmny
            ;;
        syn)
            prepare_syn
            ;;
        all)
            prepare_gowalla
            prepare_osmny
            prepare_syn
            ;;
        *)
            echo "Unknown dataset: ${DATASET}"
            usage
            exit 1
            ;;
    esac

    if [[ "${BUILD_CPP}" -eq 1 ]]; then
        build_cpp
    fi

    echo "============================================================"
    echo "All done. Share files are in ${OUTPUT_DIR}"
    echo "============================================================"
}

main "$@"
