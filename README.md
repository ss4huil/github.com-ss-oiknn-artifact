# Secure Oblivious kNN (OiKNN) — Network Protocol

This repository contains the implementation of the AG-table based secure kNN protocol used in the paper experiments, together with the data-preprocessing scripts, measurement scripts, and archived results.

## Repository layout

```
.
├── CMakeLists.txt              # build configuration
├── src/                        # protocol source
│   ├── test_rect_knn_e2e_network.cpp   # main 3-party network protocol
│   ├── fk_impl.{h,cpp}         # fixed-key DPF/DCF/SCMP helpers
│   ├── rank_protocol.{h,cpp}   # secure rank / shuffle primitives
│   └── rank_comms.h            # TCP channel wrappers
├── third_party/EzPC-FSS/       # vendored EzPC FSS library (with patch)
├── scripts/                    # data generation and experiment runners
│   ├── prepare_raw_gowalla.py  # raw Gowalla → 31-bit .npy subsets
│   ├── subsample_gowalla.py    # deterministic N-point subsets
│   ├── generate_syn_data.py    # synthetic uniform dataset generator
│   ├── sweep_syn_thresholds.py # SYN rect-threshold calibration helper
│   ├── generate_rect_dataset.py# adaptive rect-cut → rects.txt
│   ├── build_ag_table.py       # Voronoi neighbors + greedy grouping → AG table
│   ├── prepare_rect_shares.py  # rects.txt → _bounds_ / _gdata_ RSS shares
│   ├── prepare_ag_shares.py    # AG table → _ag_ RSS shares
│   ├── verify_plaintext_knn.py # correctness checker for rect+AG kNN
│   ├── benchmark_vnmax_500.py  # VNmax 500-run distribution benchmark
│   ├── run_knn_network.sh      # quick local 3-party run
│   ├── run_scaling_k100.sh     # single scaling run template
│   ├── run_syn_experiments.py  # full SYN multi-scale / multi-k runner
│   ├── aggregate_scaling.py    # aggregate 10-run breakdown JSONs
│   └── aggregate_syn.py        # aggregate full SYN experiment matrix
├── results/                    # archived 10-run raw outputs + summaries
│   ├── k1/
│   ├── k100/
│   ├── scaling_k1/
│   └── scaling_k100/
└── NN/data/                    # generated share files (empty in repo; not committed)
```

> **Generated data and build artifacts:** The generated share files (`NN/data/`, several GB) and the `build/` directory are not committed. Run the preprocessing scripts below to create them locally.

## Dependencies

- CMake >= 3.13
- C++17 compiler (g++ / clang++)
- Eigen3 (`sudo apt install libeigen3-dev` on Ubuntu)
- OpenMP (usually installed with the compiler)
- Python 3 with `numpy`, `scipy`, `shapely`, `pandas`, `matplotlib` (optional)
- The EzPC FSS dependency is vendored under `third_party/EzPC-FSS/`, so no separate clone is required.

## Build

```bash
mkdir -p build && cd build
cmake ..
make -j$(nproc) test_rect_knn_e2e_network
```

The binary will be at `./build/test_rect_knn_e2e_network`.

## Data pipeline

The protocol reads pre-processed RSS share files.  The full pipeline from the raw Gowalla check-in file to share files is:

### One-command pipeline

If you have not downloaded the raw datasets yet, a single command can download and process everything:

```bash
./scripts/prepare_all_datasets.sh --download
```

To also build the C++ binary afterwards:

```bash
./scripts/prepare_all_datasets.sh --download --build
```

If you already have the raw files, omit `--download`:

```bash
# Assumes datasets/loc-gowalla_totalCheckins.txt and datasets/new-york-latest.osm.pbf exist
./scripts/prepare_all_datasets.sh
```

Other options:

```bash
./scripts/prepare_all_datasets.sh --dataset osmny --scales 1024,4096,16384
./scripts/prepare_all_datasets.sh --dataset gowalla --build
```

### 1. Raw Gowalla preprocessing

```bash
python3 scripts/prepare_raw_gowalla.py \
    --raw /path/to/loc-gowalla_totalCheckins.txt \
    --output-dir NN/data
```

This produces `NN/data/gowalla_31bit.npy`, `gowalla_1m_31bit.npy`, and `gowalla_64k_31bit.npy`.

### 2. Deterministic N-point subsets

```bash
for n in 1024 4096 16384 65536 262144 1048576; do
    python3 scripts/subsample_gowalla.py --n $n
done
```

### 3. VNmax distribution benchmark (500 runs)

```bash
python3 scripts/benchmark_vnmax_500.py \
    --input NN/data/gowalla_31bit.npy \
    --output-dir results/vnmax_500
```

The conservative `max_group_size` / AG column size for each scale is the maximum VNmax observed in the summary CSV.

### 4. Adaptive rectangle cutting

```bash
python3 scripts/generate_rect_dataset.py \
    --input NN/data/gowalla_1m_31bit.npy \
    --output NN/data/gowalla_1m_rects.txt \
    --threshold 1500 --max-depth 25
```

This outputs `gowalla_1m_rects.txt` and determines `R` (number of rectangles) and `M` (max overlapping cells, padded with dummies).

### 5. AG table construction

```bash
python3 scripts/build_ag_table.py \
    --input NN/data/gowalla_1m_31bit.npy \
    --output-prefix NN/data/gowalla_1m_rects \
    --max-group-size 47
```

This produces `gowalla_1m_rects_ag.txt` and `gowalla_1m_rects_point_to_group.json`.  Use the VNmax threshold from Step 3 as `--max-group-size`.

### 6. RSS sharing

```bash
# Rect bounds + rect entries with group id
python3 scripts/prepare_rect_shares.py \
    --input NN/data/gowalla_1m_rects.txt \
    --point-to-group NN/data/gowalla_1m_rects_point_to_group.json \
    --output-dir NN/data

# AG table shares
python3 scripts/prepare_ag_shares.py \
    --input NN/data/gowalla_1m_rects_ag.txt \
    --output-dir NN/data
```

After these steps `NN/data/` contains:

```text
gowalla_1m_rects_bounds_party_0.bin
gowalla_1m_rects_bounds_party_1.bin
gowalla_1m_rects_gdata_party_0.bin
gowalla_1m_rects_gdata_party_1.bin
gowalla_1m_rects_gdata_party_2.bin
gowalla_1m_rects_ag_party_0.bin     # for k > 1
gowalla_1m_rects_ag_party_1.bin
gowalla_1m_rects_ag_party_2.bin
```

For `k = 1` the AG files are not required.

### SYN (synthetic uniform) dataset

The SYN dataset is generated locally; no external download is needed.  To produce all six scales (1k, 4k, 16k, 64k, 256k, 1m), the calibrated rect thresholds, the exact-Voronoi AG tables, and the RSS share files:

```bash
./scripts/prepare_all_datasets.sh --dataset syn
```

You can also regenerate just the random points:

```bash
python3 scripts/generate_syn_data.py --total 2097152 --output-dir NN/data
```

To calibrate rect thresholds for a different random draw, sweep candidate thresholds with:

```bash
python3 scripts/sweep_syn_thresholds.py \
    --input NN/data/syn_1048576_31bit.npy \
    --output-prefix NN/data/syn_1048576 \
    --thresholds 100,200,300,600,1500
```

After the shares are generated, verify the plaintext rect+AG kNN algorithm matches brute-force kNN:

```bash
python3 scripts/verify_plaintext_knn.py \
    --points NN/data/syn_1024_31bit.npy \
    --rects NN/data/syn_1024_rects.txt \
    --ag NN/data/syn_1024_rects_ag.txt \
    --point-to-group NN/data/syn_1024_rects_point_to_group.json \
    --k 100 --queries 100
```

Run the full secure MPC matrix (10 runs × 6 scales × 11 k values) with:

```bash
python3 scripts/run_syn_experiments.py --results-root results/scaling_syn --runs 10
```

and aggregate with:

```bash
python3 scripts/aggregate_syn.py --results-root results/scaling_syn --output results/scaling_syn/summary.txt
```

## Quick local experiment

From the repository root:

```bash
./scripts/run_knn_network.sh
```

This launches P0, P1, and P2 on `127.0.0.1` with distinct ports and prints all three outputs. Use environment variables to change parameters:

```bash
DATASET=gowalla_1m_rects K=100 ./scripts/run_knn_network.sh
```

## Multi-server deployment

The same binary supports deployment on three different machines. Replace the IPs in the runner scripts or run each party manually:

```bash
# P0
./build/test_rect_knn_e2e_network --party 0 \
  --p0_port_p1 10001 --p0_port_p2 10002 \
  --data_dir NN/data --dataset gowalla_1m_rects --k 100

# P1
./build/test_rect_knn_e2e_network --party 1 \
  --p0_ip <P0_IP> --p0_port_p1 10001 --p1_port_p2 10003 \
  --data_dir NN/data --dataset gowalla_1m_rects --k 100

# P2 (user)
./build/test_rect_knn_e2e_network --party 2 \
  --p0_ip <P0_IP> --p0_port_p2 10002 \
  --p1_ip <P1_IP> --p1_port_p2 10003 \
  --data_dir NN/data --dataset gowalla_1m_rects --k 100
```

For cross-machine wall-clock comparisons, NTP/PTP clock synchronization is recommended.

## Reproducing the archived results

The `results/k1/`, `results/k100/`, `results/scaling_k1/`, and `results/scaling_k100/` directories contain raw per-party outputs from 10 runs each, plus `summary.txt`.  Re-run individual experiments with the runner templates and aggregate with:

```bash
python3 scripts/aggregate_scaling.py scaling_k100
python3 scripts/aggregate_scaling.py scaling_k1
```

## Notes

- `NN/data/` and `build/` are listed in `.gitignore` and should not be committed.
- The vendored `third_party/EzPC-FSS/src/comms.h` contains a small patch (`setSocketBufferSizes`) required by the network binary; see `third_party/EzPC-FSS/README.md`.
- `scripts/generate_vn_data.py` has been removed; the protocol now uses the AG-table shares produced by `build_ag_table.py` + `prepare_ag_shares.py`.
