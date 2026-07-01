#!/usr/bin/env python3
"""Prepare the raw Gowalla dataset for the secure kNN pipeline.

Input:
    datasets/loc-gowalla_totalCheckins.txt  (6.4M check-ins, tab-separated)

Outputs (written to NN/data/):
    gowalla_31bit.npy      -- all 1,256,693 unique locations, uint31 coordinates
    gowalla_1m_31bit.npy   -- 1,048,576-point subset (seed=42)
    gowalla_64k_31bit.npy  --   65,536-point subset (seed=42)
"""

import argparse
import math
import numpy as np
import os
import pandas as pd
from pathlib import Path


def miller_projection(lats, lons):
    """Miller cylindrical projection. Returns x, y in radians*R units."""
    phi = np.radians(lats)
    lam = np.radians(lons)
    x = lam
    y = 1.25 * np.log(np.tan(np.pi / 4.0 + 0.4 * phi))
    return x, y


def normalize_to_31bit(coords):
    """Normalize 2D coordinates to uint31 range [0, 2^31-1]."""
    coords = coords.astype(np.float64)
    min_vals = coords.min(axis=0)
    max_vals = coords.max(axis=0)
    ranges = max_vals - min_vals
    ranges[ranges == 0] = 1.0
    norm = (coords - min_vals) / ranges
    norm = np.clip(norm, 0.0, 1.0)
    scaled = (norm * (2**31 - 1)).astype(np.uint32)
    return scaled


def process_gowalla(raw_path, output_dir, seed=42):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"[Gowalla] Reading raw data from {raw_path}...")
    df = pd.read_csv(raw_path, sep='\t', header=None,
                     names=['user_id', 'timestamp', 'lat', 'lon', 'loc_id'])
    print(f"[Gowalla] Total check-ins: {len(df):,}")

    # Extract unique coordinates (dedup)
    coords = df[['lat', 'lon']].drop_duplicates().values
    print(f"[Gowalla] Unique locations: {len(coords):,}")

    # Miller projection
    print("[Gowalla] Miller projection...")
    x, y = miller_projection(coords[:, 0], coords[:, 1])
    projected = np.column_stack([x, y])

    # Normalize to 31-bit
    print("[Gowalla] Normalizing to 31-bit...")
    normalized = normalize_to_31bit(projected)

    full_path = output_dir / "gowalla_31bit.npy"
    np.save(full_path, normalized)
    print(f"[Gowalla] Saved {full_path}, shape={normalized.shape}, dtype={normalized.dtype}")
    print(f"[Gowalla] Range: [{normalized.min()}, {normalized.max()}]")

    rng = np.random.default_rng(seed)

    # 1M subset
    n_1m = 1 << 20
    subset_1m = normalized[rng.choice(len(normalized), size=n_1m, replace=False)]
    path_1m = output_dir / "gowalla_1m_31bit.npy"
    np.save(path_1m, subset_1m)
    print(f"[Gowalla] Saved {path_1m} ({n_1m:,} points)")

    # 64K subset (must be a subset of the 1M subset so scales match)
    n_64k = 1 << 16
    subset_64k = subset_1m[rng.choice(n_1m, size=n_64k, replace=False)]
    path_64k = output_dir / "gowalla_64k_31bit.npy"
    np.save(path_64k, subset_64k)
    print(f"[Gowalla] Saved {path_64k} ({n_64k:,} points)")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw", default="datasets/loc-gowalla_totalCheckins.txt",
                        help="Path to the raw Gowalla check-in file")
    parser.add_argument("--output-dir", default="NN/data",
                        help="Directory for the output .npy files")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed for deterministic subsampling")
    args = parser.parse_args()

    process_gowalla(args.raw, args.output_dir, args.seed)
    print("\nAll raw datasets prepared!")


if __name__ == "__main__":
    main()
