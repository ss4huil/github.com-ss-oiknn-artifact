#!/usr/bin/env python3
"""Prepare the OSMNY dataset from the raw OSM PBF for the secure kNN pipeline.

This script extracts **all** nodes from the New York OSM PBF (no bounding-box
filter), deduplicates by coordinate, applies Miller projection, and normalizes
to 31-bit unsigned integers.

Input:
    The OSM PBF file. Default: datasets/new-york-latest.osm.pbf

Outputs (written to NN/data/):
    osmny_31bit.npy        -- all unique locations
    osmny_full_31bit.npy   -- alias for the full file
    osmny_1m_31bit.npy     -- 1,048,576-point subset (seed=42)
    osmny_2m_31bit.npy     -- 2,097,152-point subset (seed=42)
    osmny_4m_31bit.npy     -- 4,194,304-point subset (seed=42)
    osmny_8m_31bit.npy     -- 8,388,608-point subset (seed=42)
    osmny_10m_31bit.npy    -- 10,000,000-point subset (seed=42), if available

Point ids are implicit and 1-based: row i corresponds to point id = i + 1.
"""

import argparse
import math
import numpy as np
import os
from pathlib import Path

try:
    import osmium
except ImportError as e:
    raise ImportError(
        "pyosmium is required to parse the OSM PBF. "
        "Install with: pip install osmium"
    ) from e


# Target subset sizes.  If the full dataset is smaller than a target, that
# subset is skipped.
SUBSETS = {
    "1m": 1 << 20,
    "2m": 1 << 21,
    "4m": 1 << 22,
    "8m": 1 << 23,
    "10m": 10_000_000,
}

SCALE = 1e7  # OSM integer coordinates are 1e7 * degrees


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


class NodeCounter(osmium.SimpleHandler):
    def __init__(self):
        super().__init__()
        self.count = 0

    def node(self, n):
        if n.location.valid():
            self.count += 1


class NodeCollector(osmium.SimpleHandler):
    def __init__(self, out_x, out_y):
        super().__init__()
        self.out_x = out_x
        self.out_y = out_y
        self.pos = 0
        self.last_print = 0

    def node(self, n):
        if not n.location.valid():
            return
        self.out_x[self.pos] = n.location.x
        self.out_y[self.pos] = n.location.y
        self.pos += 1
        if self.pos - self.last_print >= 1_000_000:
            print(f"  ... collected {self.pos:,} nodes")
            self.last_print = self.pos


def extract_all_nodes(pbf_path):
    print(f"[OSMNY] Counting nodes in {pbf_path} ...")
    counter = NodeCounter()
    counter.apply_file(pbf_path)
    total = counter.count
    print(f"[OSMNY] Total valid nodes: {total:,}")

    print("[OSMNY] Collecting coordinates ...")
    xs = np.empty(total, dtype=np.int32)
    ys = np.empty(total, dtype=np.int32)
    collector = NodeCollector(xs, ys)
    collector.apply_file(pbf_path)
    assert collector.pos == total
    return xs, ys


def dedup_coordinates(xs, ys):
    print(f"[OSMNY] Deduplicating {len(xs):,} coordinates ...")
    coords = np.column_stack((xs, ys))
    # View each row as a bytes object so np.unique works on pairs.
    void_dtype = np.dtype((np.void, coords.dtype.itemsize * coords.shape[1]))
    uniq = np.unique(coords.view(void_dtype))
    uniq = uniq.view(coords.dtype).reshape(-1, coords.shape[1])
    print(f"[OSMNY] Unique coordinates: {len(uniq):,}")
    return uniq


def process_osmny(pbf_path, output_dir, seed=42):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    xs, ys = extract_all_nodes(pbf_path)
    uniq = dedup_coordinates(xs, ys)
    del xs, ys

    # Convert integer coordinates back to degrees.
    lons = uniq[:, 0].astype(np.float64) / SCALE
    lats = uniq[:, 1].astype(np.float64) / SCALE
    print(f"[OSMNY] Longitude range: [{lons.min():.6f}, {lons.max():.6f}]")
    print(f"[OSMNY] Latitude range:  [{lats.min():.6f}, {lats.max():.6f}]")

    print("[OSMNY] Miller projection ...")
    x, y = miller_projection(lats, lons)
    projected = np.column_stack([x, y])

    print("[OSMNY] Normalizing to 31-bit ...")
    normalized = normalize_to_31bit(projected)

    full_path = output_dir / "osmny_31bit.npy"
    np.save(full_path, normalized)
    print(f"[OSMNY] Saved {full_path}, shape={normalized.shape}, dtype={normalized.dtype}")
    print(f"[OSMNY] Range: [{normalized.min()}, {normalized.max()}]")

    # Alias for the full dataset.
    full_alias = output_dir / "osmny_full_31bit.npy"
    np.save(full_alias, normalized)
    print(f"[OSMNY] Saved {full_alias}")

    rng = np.random.default_rng(seed)
    n_total = len(normalized)

    for name, n in SUBSETS.items():
        if n > n_total:
            print(f"[OSMNY] Skipping {name} subset ({n:,}) -- not enough points ({n_total:,})")
            continue
        subset = normalized[rng.choice(n_total, size=n, replace=False)]
        path = output_dir / f"osmny_{name}_31bit.npy"
        np.save(path, subset)
        print(f"[OSMNY] Saved {path} ({n:,} points)")

    print(f"\n[OSMNY] Maximum available scale: {n_total:,} unique points")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--raw",
        default="datasets/new-york-latest.osm.pbf",
        help="Path to the OSM PBF file",
    )
    parser.add_argument("--output-dir", default="NN/data",
                        help="Directory for the output .npy files")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed for deterministic subsampling")
    args = parser.parse_args()

    if not os.path.exists(args.raw):
        raise FileNotFoundError(f"OSMNY PBF not found: {args.raw}")

    process_osmny(args.raw, args.output_dir, args.seed)
    print("\nAll OSMNY datasets prepared!")


if __name__ == "__main__":
    main()
