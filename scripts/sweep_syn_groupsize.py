#!/usr/bin/env python3
"""Scan max_group_size for a SYN scale.

The Voronoi neighbour graph is independent of max_group_size, so we compute it
ONCE per scale (the expensive step) and cache it, then re-group cheaply for many
candidate max_group_size values.  For each candidate we report:
    agNum        = number of AG groups
    pts/group    = mean points per group (compression)
    DPF domain   = next power of two >= agNum  (drives knn_extract cost)

It also writes a neighbour cache (<prefix>_neighbors.npz) reused by the builder.
"""

import argparse
import json
import numpy as np
from pathlib import Path

from build_ag_table import compute_voronoi_neighbors, greedy_grouping, build_ag_table


def next_pow2(n):
    p = 1
    while p < n:
        p <<= 1
    return p


def load_or_build_neighbors(npy_path, cache_path):
    if cache_path.exists():
        data = np.load(cache_path, allow_pickle=True)
        flat = data["flat"]
        offs = data["offs"]
        n = len(offs) - 1
        neighbors = [set(flat[offs[i]:offs[i + 1]].tolist()) for i in range(n)]
        return neighbors
    points = np.load(npy_path).astype(np.float64)
    neighbors = compute_voronoi_neighbors(points)
    # serialise as CSR-like flat array
    offs = np.zeros(len(neighbors) + 1, dtype=np.int64)
    flat = []
    for i, s in enumerate(neighbors):
        lst = sorted(s)
        flat.extend(lst)
        offs[i + 1] = len(flat)
    np.savez(cache_path, flat=np.array(flat, dtype=np.int64), offs=offs)
    return neighbors


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--cache", required=True)
    ap.add_argument("--candidates", default="",
                    help="comma-separated max_group_size values to scan")
    ap.add_argument("--json-out", default="")
    ap.add_argument("--build", type=int, default=0,
                    help="if set, build AG table for this max_group_size")
    ap.add_argument("--output-prefix", default="",
                    help="output prefix for --build mode")
    args = ap.parse_args()

    neighbors = load_or_build_neighbors(Path(args.input), Path(args.cache))
    n = len(neighbors)

    if args.build:
        points = np.load(args.input).astype(np.float64)
        M = args.build
        groups, point_to_group = greedy_grouping(neighbors, M)
        ag_rows = build_ag_table(points, groups, neighbors, point_to_group, M)
        out_prefix = Path(args.output_prefix)
        out_prefix.parent.mkdir(parents=True, exist_ok=True)
        ag_path = out_prefix.parent / (out_prefix.name + "_ag.txt")
        with open(ag_path, "w") as f:
            for entries in ag_rows:
                f.write(";".join(f"{x},{y},{pid},{gid}" for x, y, pid, gid in entries) + ";\n")
        pg_path = out_prefix.parent / (out_prefix.name + "_point_to_group.json")
        with open(pg_path, "w") as f:
            json.dump({str(k + 1): int(v) for k, v in point_to_group.items()}, f)
        print(f"built M={M}: agNum={len(groups)} -> {ag_path}")
        return

    cand = [int(x) for x in args.candidates.split(",")]
    degs = [len(neighbors[i]) for i in range(n)]
    dmin, dmean, dmax = min(degs), sum(degs) / n, max(degs)
    print(f"N={n}  per-point degree min/mean/max = {dmin}/{dmean:.1f}/{dmax}")
    print(f"{'M':>5} {'agNum':>9} {'pts/grp':>8} {'DPF_dom':>9}")
    rows = []
    for M in cand:
        if M < dmax:
            # rows would overflow; skip but note
            print(f"{M:>5} {'(M<maxdeg, skip)':>27}")
            continue
        groups, _ = greedy_grouping(neighbors, M)
        ag = len(groups)
        dom = next_pow2(ag)
        ppg = n / ag
        print(f"{M:>5} {ag:>9} {ppg:>8.2f} {dom:>9}")
        rows.append({"M": M, "agNum": ag, "pts_per_group": ppg, "dpf_domain": dom})
    if args.json_out:
        Path(args.json_out).write_text(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
