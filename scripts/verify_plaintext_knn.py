#!/usr/bin/env python3
"""Plaintext correctness verifier for the rect+AG secure kNN pipeline.

Reads the raw rect/AG text files and the point .npy file, simulates the
kNN expansion algorithm used by the MPC protocol, and compares the result
with brute-force kNN for a set of random queries.
"""

import argparse
import json
import numpy as np
import time
from pathlib import Path


def load_rects(path):
    """Load rect table. Returns (bounds, entries_list).

    bounds[i] = (xmin, ymin, xmax, ymax)
    entries_list[i] = list of (x, y, pid) excluding dummies.
    """
    bounds = []
    entries_list = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            header, body = line.split(':', 1)
            xmin, ymin, xmax, ymax = (int(v) for v in header.split(','))
            bounds.append((xmin, ymin, xmax, ymax))
            entries = []
            for token in body.rstrip(';').split(';'):
                if not token:
                    continue
                x, y, pid = (int(v) for v in token.split(','))
                if pid != 0:
                    entries.append((x, y, pid))
            entries_list.append(entries)
    return bounds, entries_list


def load_ag(path):
    """Load AG table. Returns list of groups, each a list of (x, y, pid, gid)."""
    groups = []
    with open(path) as f:
        for line in f:
            entries = []
            for token in line.strip().rstrip(';').split(';'):
                if not token:
                    continue
                x, y, pid, gid = (int(v) for v in token.split(','))
                if pid != 0:
                    entries.append((x, y, pid, gid))
            groups.append(entries)
    return groups


def brute_force_knn(points, q, k):
    """Return list of 1-based point IDs of the k exact nearest neighbors."""
    diffs = points.astype(np.float64) - q.astype(np.float64)
    dists = np.einsum('ij,ij->i', diffs, diffs)
    if k == 1:
        best = int(np.argmin(dists))
        return [best + 1]
    part = np.argpartition(dists, k - 1)[:k]
    part_dists = dists[part]
    order = np.argsort(part_dists)
    return [int(p + 1) for p in part[order]]


def rect_knn(points, bounds, entries_list, ag_groups, point_to_group, q, k):
    """Simulate rect + AG kNN expansion."""
    # 1) Locate the leaf rectangle containing q (leaves are disjoint).
    leaf_entries = None
    for (xmin, ymin, xmax, ymax), entries in zip(bounds, entries_list):
        if xmin <= q[0] <= xmax and ymin <= q[1] <= ymax:
            leaf_entries = entries
            break
    if leaf_entries is None:
        raise ValueError(f"Query {q} is outside all rectangles")

    # Candidate pool: id -> (x, y)
    candidates = {}
    for x, y, pid in leaf_entries:
        candidates[pid] = (x, y)

    selected = []

    def sqdist(p):
        dx = float(p[0]) - float(q[0])
        dy = float(p[1]) - float(q[1])
        return dx * dx + dy * dy

    for _ in range(k):
        if not candidates:
            raise ValueError("Ran out of candidates before finding kNN")
        # Pick closest candidate
        best_pid = min(candidates, key=lambda pid: sqdist(candidates[pid]))
        selected.append(best_pid)
        del candidates[best_pid]

        # Expand using the AG row of the previous NN's group (skip after last NN).
        if len(selected) < k:
            gid = point_to_group[str(best_pid)]
            for x, y, pid, _ in ag_groups[gid]:
                if pid not in candidates and pid not in selected:
                    candidates[pid] = (x, y)

    return selected


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--points', required=True, help='Input .npy file (N x 2)')
    parser.add_argument('--rects', required=True, help='Rect table .txt file')
    parser.add_argument('--ag', required=True, help='AG table .txt file')
    parser.add_argument('--point-to-group', required=True, help='point-to-group .json file')
    parser.add_argument('--k', type=int, default=10, help='Number of nearest neighbors')
    parser.add_argument('--queries', type=int, default=100, help='Number of random queries')
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()

    points = np.load(args.points).astype(np.float64)
    n = len(points)
    print(f"Loaded {n:,} points")

    print("Loading rect table...")
    bounds, entries_list = load_rects(args.rects)
    print(f"  {len(bounds)} rectangles")

    print("Loading AG table...")
    ag_groups = load_ag(args.ag)
    print(f"  {len(ag_groups)} groups")

    print("Loading point-to-group mapping...")
    with open(args.point_to_group) as f:
        point_to_group = json.load(f)
    print(f"  {len(point_to_group)} mappings")

    # Use bounding box of data for random queries.
    xmin, xmax = points[:, 0].min(), points[:, 0].max()
    ymin, ymax = points[:, 1].min(), points[:, 1].max()
    rng = np.random.default_rng(args.seed)
    queries = rng.uniform([xmin, ymin], [xmax, ymax], size=(args.queries, 2))

    print(f"\nRunning {args.queries} queries (k={args.k})...")
    t0 = time.time()
    mismatches = 0
    mismatch_examples = []

    for i, q in enumerate(queries):
        bf = brute_force_knn(points, q, args.k)
        approx = rect_knn(points, bounds, entries_list, ag_groups, point_to_group, q, args.k)
        if bf != approx:
            mismatches += 1
            if len(mismatch_examples) < 5:
                mismatch_examples.append((i, q.tolist(), bf, approx))
        if (i + 1) % 10 == 0 or i == 0:
            print(f"  {i + 1}/{args.queries} done, mismatches so far: {mismatches}")

    elapsed = time.time() - t0
    print(f"\nFinished in {elapsed:.1f}s")
    print(f"Mismatches: {mismatches} / {args.queries}")
    if mismatches == 0:
        print("RESULT: PASS - rect+AG kNN matches brute force on all queries.")
    else:
        print("RESULT: FAIL")
        for ex in mismatch_examples:
            print(f"  query #{ex[0]} at {ex[1]}: brute={ex[2]}, rect+ag={ex[3]}")


if __name__ == '__main__':
    main()
