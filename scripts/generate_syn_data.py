#!/usr/bin/env python3
"""Generate a synthetic (SYN) random dataset for the secure kNN pipeline.

The coordinates are uniformly random 31-bit unsigned integers.  This avoids
any geographic projection; the protocol only sees (x, y) in uint31 space.
"""

import argparse
import numpy as np
from pathlib import Path


SCALES = [1024, 4096, 16384, 65536, 262144, 1048576]


def generate_syn_data(total, output_dir, seed=42):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(seed)
    print(f"[SYN] Generating {total:,} random points ...")
    coords = rng.integers(0, 2**31, size=(total, 2), dtype=np.uint32)

    # Deduplicate coordinates
    void_dtype = np.dtype((np.void, coords.dtype.itemsize * coords.shape[1]))
    uniq = np.unique(coords.view(void_dtype))
    uniq = uniq.view(coords.dtype).reshape(-1, coords.shape[1])
    print(f"[SYN] Unique coordinates: {len(uniq):,}")

    full_path = output_dir / "syn_31bit.npy"
    np.save(full_path, uniq)
    print(f"[SYN] Saved {full_path}")

    # Subsets
    sub_rng = np.random.default_rng(seed)
    n_total = len(uniq)
    for n in SCALES:
        if n > n_total:
            print(f"[SYN] Skipping {n:,} subset (total only {n_total:,})")
            continue
        idx = sub_rng.choice(n_total, size=n, replace=False)
        out = output_dir / f"syn_{n}_31bit.npy"
        np.save(out, uniq[idx].astype(np.uint32))
        print(f"[SYN] Saved {out} ({n:,} points)")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--total", type=int, default=2_097_152,
                        help="Total number of random points to generate")
    parser.add_argument("--output-dir", default="NN/data",
                        help="Directory for output .npy files")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed")
    args = parser.parse_args()
    generate_syn_data(args.total, args.output_dir, args.seed)
    print("\n[SYN] All synthetic datasets prepared!")


if __name__ == "__main__":
    main()
