#!/usr/bin/env python3
"""Generate deterministic N-point subsets of the Gowalla 31-bit dataset.

Used to make sure the rect-cut step and the AG/VN construction step see exactly
the same N points.
"""

import argparse
import numpy as np
from pathlib import Path


NAMES = {
    1024: "gowalla_1k_31bit.npy",
    4096: "gowalla_4k_31bit.npy",
    16384: "gowalla_16k_31bit.npy",
    65536: "gowalla_64k_31bit.npy",
    262144: "gowalla_256k_31bit.npy",
    1048576: "gowalla_1m_31bit.npy",
}


def subsample(input_path, n, output_path, seed=42):
    data = np.load(input_path)
    if n > len(data):
        raise ValueError(f"Requested n={n} but input only has {len(data)} points")

    rng = np.random.default_rng(seed)
    idx = rng.choice(len(data), size=n, replace=False)
    subset = data[idx].astype(np.uint32)

    np.save(output_path, subset)
    print(f"Saved {output_path}: {n:,} points sampled from {input_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="NN/data/gowalla_1m_31bit.npy",
                        help="Source .npy file (full or 1M subset)")
    parser.add_argument("--n", type=int, required=True,
                        help="Number of points to sample (e.g. 1024, 4096, ...)")
    parser.add_argument("--output", default=None,
                        help="Output .npy path (default: NN/data/gowalla_<n>_31bit.npy)")
    parser.add_argument("--output-dir", default="NN/data",
                        help="Directory for default output name")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed for reproducibility")
    args = parser.parse_args()

    if args.output is None:
        if args.n not in NAMES:
            raise ValueError(f"Please provide --output for n={args.n}")
        args.output = str(Path(args.output_dir) / NAMES[args.n])

    subsample(args.input, args.n, args.output, args.seed)


if __name__ == "__main__":
    main()
