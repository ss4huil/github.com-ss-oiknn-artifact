#!/usr/bin/env python3
"""VNmax distribution benchmark: 500 experiments per N.

For each scale N = 2^10 .. 2^20, sample N points (without replacement) from the
full Gowalla 31-bit dataset, build a Voronoi diagram, and record the maximum
Voronoi-neighbor count.  The conservative VNmax threshold used by the AG table
is taken as the maximum observed over the 500 runs.

Outputs (in results/vnmax_500/):
    vnmax_500_summary.csv
    vnmax_500_results.csv
    vnmax_500_distribution.png
"""

import argparse
import os
import time
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from scipy.spatial import Voronoi

N_VALUES = [1024, 4096, 16384, 65536, 262144, 1048576]
K = 500
WORKERS = 6
SEED_BASE = 42


def parse_n_values(s):
    return [int(x.strip()) for x in s.split(",") if x.strip()]

_worker_data = None
_worker_n = None


def _worker_init(npy_path, n):
    global _worker_data, _worker_n
    _worker_data = np.load(npy_path, mmap_mode="r")
    _worker_n = n


def _run_single(args):
    exp_idx, seed = args
    rng = np.random.default_rng(seed)
    n_total = len(_worker_data)
    indices = rng.choice(n_total, size=_worker_n, replace=False)
    sample = _worker_data[indices].astype(np.float64)

    xmin, xmax = sample[:, 0].min(), sample[:, 0].max()
    ymin, ymax = sample[:, 1].min(), sample[:, 1].max()
    cx, cy = (xmin + xmax) / 2.0, (ymin + ymax) / 2.0
    pad = max(xmax - xmin, ymax - ymin) * 100.0
    far = np.array([
        [cx + pad, cy], [cx - pad, cy], [cx, cy + pad], [cx, cy - pad],
        [cx + pad, cy + pad], [cx - pad, cy - pad],
        [cx + pad, cy - pad], [cx - pad, cy + pad]
    ], dtype=np.float64)
    all_pts = np.vstack([sample, far])

    vor = Voronoi(all_pts)
    n = _worker_n
    nc = [0] * n
    for i, j in vor.ridge_points:
        if 0 <= i < n:
            nc[i] += 1
        if 0 <= j < n:
            nc[j] += 1

    return exp_idx, max(nc) if nc else 0


def run_vnmax_for_n(n, k, workers, npy_path):
    print(f"\n  N = {n:,} (2^{int(np.log2(n))}), K={k} ...")
    seeds = [(i, SEED_BASE + i) for i in range(1, k + 1)]
    t0 = time.time()
    with Pool(processes=workers, initializer=_worker_init, initargs=(npy_path, n)) as pool:
        results = pool.map(_run_single, seeds)
    t1 = time.time()
    results.sort(key=lambda x: x[0])
    vnmax_list = [vn for _, vn in results]

    counter = Counter(vnmax_list)
    min_vn = min(vnmax_list)
    max_vn = max(vnmax_list)
    mean_vn = np.mean(vnmax_list)
    median_vn = np.median(vnmax_list)
    mode_vn, _ = counter.most_common(1)[0]
    std_vn = np.std(vnmax_list)

    print(f"    Done in {t1 - t0:.1f}s")
    print(f"    Min={min_vn} Max={max_vn} Mean={mean_vn:.2f} Median={median_vn} Mode={mode_vn} Std={std_vn:.2f}")
    return vnmax_list


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="NN/data/gowalla_31bit.npy",
                        help="Full 31-bit .npy file")
    parser.add_argument("--output-dir", default="results/vnmax_500",
                        help="Directory for CSV/plot outputs")
    parser.add_argument("--output-prefix", default="vnmax_500",
                        help="Prefix for output files (e.g. vnmax_500_osmny)")
    parser.add_argument("--n-values", type=str, default=None,
                        help="Comma-separated N values (default: 1K..1M powers of two)")
    parser.add_argument("--workers", type=int, default=WORKERS)
    args = parser.parse_args()

    n_values = parse_n_values(args.n_values) if args.n_values else N_VALUES
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    prefix = args.output_prefix

    print("=" * 70)
    print("VNmax 500-run benchmark")
    print(f"N values: {n_values}")
    print(f"K = {K} experiments per N")
    print(f"Workers: {args.workers}")
    print(f"Dataset: {args.input}")
    print(f"Output prefix: {prefix}")
    print("=" * 70)

    all_results = []
    for n in n_values:
        vnmax_list = run_vnmax_for_n(n, K, args.workers, args.input)
        all_results.append({
            "n": n,
            "vnmax_list": vnmax_list,
            "min": min(vnmax_list),
            "max": max(vnmax_list),
            "mean": np.mean(vnmax_list),
            "median": np.median(vnmax_list),
            "mode": Counter(vnmax_list).most_common(1)[0][0],
            "std": np.std(vnmax_list),
        })

    print(f"\n{'='*80}")
    print("SUMMARY: VNmax across all N (500 runs)")
    print(f"{'='*80}")
    print(f"{'N':>10} {'2^p':>6} {'Min':>5} {'Max':>5} {'Mean':>7} {'Median':>7} {'Mode':>6} {'Std':>6} {'Threshold(M)':>12}")
    print("-" * 80)
    for r in all_results:
        p = int(np.log2(r['n']))
        print(f"{r['n']:>10,} {p:>6} {r['min']:>5} {r['max']:>5} {r['mean']:>7.2f} {r['median']:>7} {r['mode']:>6} {r['std']:>6.2f} {r['max']:>12}")

    # Distribution plot
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(14, 7))
        colors = plt.cm.tab10(np.linspace(0, 1, len(all_results)))
        for idx, r in enumerate(all_results):
            vn_list = r['vnmax_list']
            min_v, max_v = min(vn_list), max(vn_list)
            bins = np.arange(min_v - 0.5, max_v + 1.5, 1)
            label = f"N=2^{int(np.log2(r['n']))} (max={r['max']})"
            ax.hist(vn_list, bins=bins, alpha=0.5, label=label,
                    color=colors[idx], edgecolor='black', linewidth=0.5)
        ax.set_xlabel("VNmax (Maximum Voronoi Neighbor Count)")
        ax.set_ylabel("Frequency")
        ax.set_title(f"VNmax Distribution Across N (500 runs)")
        ax.legend(loc='upper right')
        ax.grid(axis='y', alpha=0.3)
        plt.tight_layout()
        plot_path = out_dir / f"{prefix}_distribution.png"
        plt.savefig(plot_path, dpi=150)
        print(f"\nDistribution plot saved to: {plot_path}")
        plt.close()
    except Exception as e:
        print(f"\nCould not generate plot: {e}")

    # Raw CSV
    raw_path = out_dir / f"{prefix}_results.csv"
    with open(raw_path, "w") as f:
        f.write("n,exp_idx,vnmax\n")
        for r in all_results:
            for i, vn in enumerate(r['vnmax_list'], start=1):
                f.write(f"{r['n']},{i},{vn}\n")
    print(f"Raw values saved to: {raw_path}")

    # Summary CSV
    summary_path = out_dir / f"{prefix}_summary.csv"
    with open(summary_path, "w") as f:
        f.write("n,log2_n,min,max,mean,median,mode,std,threshold_M\n")
        for r in all_results:
            p = int(np.log2(r['n']))
            f.write(f"{r['n']},{p},{r['min']},{r['max']},{r['mean']:.2f},{r['median']},{r['mode']},{r['std']:.2f},{r['max']}\n")
    print(f"Summary saved to: {summary_path}")


if __name__ == "__main__":
    main()
