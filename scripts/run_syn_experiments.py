#!/usr/bin/env python3
"""Run the full SYN multi-scale, multi-k MPC experiment matrix (10 seeds)."""

import argparse
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SCALES = [1024, 4096, 16384, 65536, 262144, 1048576]
KS = [1, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100]


def run_one(scale, k, run_id, results_root):
    dataset = f"syn_{scale}_rects"
    out_dir = results_root / f"k{k}" / dataset
    out_dir.mkdir(parents=True, exist_ok=True)

    env = {
        "BIN": str(ROOT / "build" / "test_rect_knn_e2e_network"),
        "DATA_DIR": str(ROOT / "NN" / "data"),
        "VN_DIR": str(ROOT / "NN" / "data"),
        "DATASET": dataset,
        "K": str(k),
        "GSIZE": "12",
        "RUN_ID": str(run_id),
        "OUT_DIR": str(out_dir),
    }
    cmd = [str(ROOT / "scripts" / "run_scaling_k100.sh")]
    start = time.time()
    res = subprocess.run(cmd, cwd=ROOT, env={**dict(subprocess.os.environ), **env},
                         stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    elapsed = time.time() - start
    if res.returncode != 0:
        log = out_dir / f"run_{run_id}_error.log"
        log.write_text(res.stdout)
        return False, elapsed
    return True, elapsed


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-root", default="results/scaling_syn",
                        help="Root directory for all SYN scaling results")
    parser.add_argument("--runs", type=int, default=10,
                        help="Number of random seeds/runs per configuration")
    parser.add_argument("--scales", default=",".join(map(str, SCALES)),
                        help="Comma-separated scales")
    parser.add_argument("--ks", default=",".join(map(str, KS)),
                        help="Comma-separated k values")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    scales = [int(x) for x in args.scales.split(",")]
    ks = [int(x) for x in args.ks.split(",")]
    results_root = ROOT / args.results_root
    results_root.mkdir(parents=True, exist_ok=True)

    total = len(scales) * len(ks) * args.runs
    progress_path = results_root / "progress.log"
    print(f"Running {total} experiments ({len(scales)} scales x {len(ks)} k values x {args.runs} runs)")
    print(f"Results will be saved under {results_root}")

    completed = 0
    failed = 0
    t0 = time.time()
    with open(progress_path, "a") as prog:
        for k in ks:
            for scale in scales:
                for run_id in range(args.runs):
                    completed += 1
                    label = f"k={k} scale={scale} run={run_id}"
                    if args.dry_run:
                        print(f"[dry] {label}")
                        continue
                    print(f"[{completed}/{total}] {label} ...", end=" ", flush=True)
                    ok, elapsed = run_one(scale, k, run_id, results_root)
                    status = "OK" if ok else "FAIL"
                    line = f"[{completed}/{total}] {label}: {status} {elapsed:.1f}s"
                    print(line)
                    prog.write(line + "\n")
                    prog.flush()
                    if not ok:
                        failed += 1
                        print(f"  WARNING: {label} failed")
    total_elapsed = time.time() - t0
    print(f"\nAll done in {total_elapsed:.1f}s ({failed} failures)")
    print(f"Results: {results_root}")


if __name__ == "__main__":
    main()
