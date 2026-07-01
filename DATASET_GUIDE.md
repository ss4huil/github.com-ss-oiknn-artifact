# Dataset Generation Guide

This document describes the complete pipeline from the raw Gowalla check-in dataset to the RSS share files consumed by the secure kNN protocol.

## 1. Raw data preprocessing

### 1.1 Source

- File: `datasets/loc-gowalla_totalCheckins.txt`
- Size: 6,442,892 tab-separated check-ins
- Columns: `user_id`, `timestamp`, `latitude`, `longitude`, `location_id`

### 1.2 Projection and normalization

```text
Miller projection:
    x = longitude (radians)
    y = 1.25 * ln(tan(pi/4 + 0.4 * latitude))

31-bit normalization:
    x' = floor((x - x_min) / (x_max - x_min) * (2^31 - 1))
    y' = floor((y - y_min) / (y_max - y_min) * (2^31 - 1))
```

The preprocessing script deduplicates check-ins, yielding 1,256,693 unique locations, then saves:

- `NN/data/gowalla_31bit.npy` — full 1.25M points
- `NN/data/gowalla_1m_31bit.npy` — 1,048,576-point subset, seed=42
- `NN/data/gowalla_64k_31bit.npy` — 65,536-point subset of the 1M subset, seed=42

Other scales are generated on demand with `subsample_gowalla.py` from the 1M subset (or the full set for 1M).

## 2. N-point subsets

All rect-cut and AG-table steps for a given scale must use **exactly the same N points**.  The subsampling script fixes `seed=42` so the same scale always produces the same sample.

| Scale N | Source .npy | Output .npy |
|---|---|---|
| 1,024 (2^10) | `gowalla_1m_31bit.npy` | `gowalla_1k_31bit.npy` |
| 4,096 (2^12) | `gowalla_1m_31bit.npy` | `gowalla_4k_31bit.npy` |
| 16,384 (2^14) | `gowalla_1m_31bit.npy` | `gowalla_16k_31bit.npy` |
| 65,536 (2^16) | `gowalla_64k_31bit.npy` | `gowalla_64k_31bit.npy` |
| 262,144 (2^18) | `gowalla_1m_31bit.npy` | `gowalla_256k_31bit.npy` |
| 1,048,576 (2^20) | `gowalla_31bit.npy` | `gowalla_1m_31bit.npy` |

## 3. VNmax threshold determination

The AG table stores, for each group of points, the union of their Voronoi neighbors.  The column width `vnmax` must be large enough to hold the largest such union observed for the scale.

The conservative threshold is obtained empirically:

1. For each scale N, repeat 500 times:
   - Sample N points from the full 1.25M dataset (different sample each experiment).
   - Build a Voronoi diagram.
   - Record the maximum Voronoi-neighbor count.
2. Set `vnmax = max observed count` over the 500 experiments.

Run:

```bash
python3 scripts/benchmark_vnmax_500.py \
    --input NN/data/gowalla_31bit.npy \
    --output-dir results/vnmax_500
```

The resulting `vnmax_500_summary.csv` gives the threshold for each scale.

## 4. Adaptive rectangle cutting

The space is recursively split with a median cut.  A leaf stops splitting when the number of Voronoi cells intersecting it is at most `threshold`.

```bash
python3 scripts/generate_rect_dataset.py \
    --input NN/data/gowalla_1m_31bit.npy \
    --output NN/data/gowalla_1m_rects.txt \
    --threshold 1500 --max-depth 25
```

Output statistics:

| Scale | Threshold | Rectangles R | Max cells M |
|---|---|---|---|
| 2^10 | 30 | 85 | 30 |
| 2^12 | 50 | 198 | 50 |
| 2^14 | 60 | 543 | 60 |
| 2^16 | 200 | 521 | 200 |
| 2^18 | 400 | 1,055 | 398 |
| 2^20 | 1,500 | 1,069 | 1,497 |

The output file format is:

```text
x_min,y_min,x_max,y_max: x1,y1,id1; x2,y2,id2; ...; 0,0,0;
```

Every row is padded to exactly M entries with `0,0,0` dummies.

## 5. AG table construction

The AG table is built by greedy grouping:

1. Build the Voronoi diagram of the N points.
2. Compute Voronoi neighbors via `vor.ridge_points`.
3. Greedily form groups such that the union of external neighbors of a group does not exceed `max_group_size = vnmax`.
4. For each group, write its external neighbors as one AG row, padded to `vnmax` entries.

```bash
python3 scripts/build_ag_table.py \
    --input NN/data/gowalla_1m_31bit.npy \
    --output-prefix NN/data/gowalla_1m_rects \
    --max-group-size 47
```

Outputs:

- `NN/data/gowalla_1m_rects_ag.txt` — AG table text file
- `NN/data/gowalla_1m_rects_point_to_group.json` — point id → group id mapping

The point-to-group mapping is needed when sharing the rect data, because each rect entry must carry the AG group id of its point.

## 6. RSS sharing

### 6.1 Rect data

`prepare_rect_shares.py` parses the rect text file, looks up the AG group id for every non-dummy entry, and produces:

- `_bounds_party_0.bin`, `_bounds_party_1.bin` — 2-party additive shares of rectangle bounds
- `_gdata_party_0.bin`, `_gdata_party_1.bin`, `_gdata_party_2.bin` — 3-party replicated shares of `(idx, x, y, group_id)`

```bash
python3 scripts/prepare_rect_shares.py \
    --input NN/data/gowalla_1m_rects.txt \
    --point-to-group NN/data/gowalla_1m_rects_point_to_group.json \
    --output-dir NN/data
```

### 6.2 AG table

`prepare_ag_shares.py` parses the AG table text file and produces `_ag_party_0.bin`, `_ag_party_1.bin`, `_ag_party_2.bin`.

```bash
python3 scripts/prepare_ag_shares.py \
    --input NN/data/gowalla_1m_rects_ag.txt \
    --output-dir NN/data
```

### 6.3 File layout

All binary share files share a 64-byte-aligned header:

```text
magic (uint64), R/M (uint64), M/R (uint64), version (uint64), party_id (uint64), padding
```

The C++ loaders expect the magic constants defined in `src/test_rect_knn_e2e_network.cpp`:

| File | Magic | Shares per entry |
|---|---|---|
| `_bounds_party_*.bin` | `RECTBOUN` | xmin, xmax, ymin, ymax (2P-ASS) |
| `_gdata_party_*.bin` | `RECTGDAT` | idx, x, y, group_id (3P-RSS) |
| `_ag_party_*.bin` | `VORONOAG` | idx, x, y, group_id (3P-RSS) |

## 7. Final file list for one scale

For `gowalla_1m_rects`:

```text
NN/data/
  gowalla_1m_rects_bounds_party_0.bin
  gowalla_1m_rects_bounds_party_1.bin
  gowalla_1m_rects_gdata_party_0.bin
  gowalla_1m_rects_gdata_party_1.bin
  gowalla_1m_rects_gdata_party_2.bin
  gowalla_1m_rects_ag_party_0.bin
  gowalla_1m_rects_ag_party_1.bin
  gowalla_1m_rects_ag_party_2.bin
```

For `k = 1` the AG files are not loaded by the protocol.

## 8. Reproducibility checklist

- [ ] Raw Gowalla file placed at `datasets/loc-gowalla_totalCheckins.txt`.
- [ ] `prepare_raw_gowalla.py` executed to create the 31-bit `.npy` files.
- [ ] For the target scale, the same `.npy` file is used for rect cutting and AG construction.
- [ ] The VNmax threshold used as `--max-group-size` is at least the 500-run maximum for that scale.
- [ ] `prepare_rect_shares.py` receives the point-to-group JSON produced by `build_ag_table.py`.
- [ ] `prepare_ag_shares.py` receives the AG `.txt` produced by `build_ag_table.py`.
- [ ] `NN/data/` and `build/` are not committed (they are `.gitignore`d).
