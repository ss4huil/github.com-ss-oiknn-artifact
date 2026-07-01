#!/usr/bin/env python3
"""Simulate the MPC protocol's pruned candidate-set kNN policy for OSMNY."""
import argparse
import json
import numpy as np
from pathlib import Path


def load_rects(path):
    bounds = []
    entries_list = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            header, body = line.split(':', 1)
            bounds.append(tuple(int(v) for v in header.split(',')))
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
    diffs = points.astype(np.float64) - q.astype(np.float64)
    dists = np.einsum('ij,ij->i', diffs, diffs)
    part = np.argpartition(dists, k - 1)[:k]
    order = np.argsort(dists[part])
    return [int(p + 1) for p in part[order]]


def protocol_knn(points, bounds, entries_list, ag_groups, point_to_group, q, k,
                 vnmax, cmax):
    leaf_entries = None
    for (xmin, ymin, xmax, ymax), entries in zip(bounds, entries_list):
        if xmin <= q[0] <= xmax and ymin <= q[1] <= ymax:
            leaf_entries = entries
            break
    if leaf_entries is None:
        raise ValueError(f"Query {q} not in any leaf")

    def sqdist(p):
        dx = float(p[0]) - float(q[0])
        dy = float(p[1]) - float(q[1])
        return dx * dx + dy * dy

    candidates = {}
    for x, y, pid in leaf_entries:
        candidates[pid] = (x, y)

    selected = []
    for kk in range(1, k + 1):
        if not candidates:
            raise ValueError("ran out of candidates")
        best_pid = min(candidates, key=lambda pid: sqdist(candidates[pid]))
        selected.append(best_pid)
        del candidates[best_pid]

        if kk < k:
            # Add AG row of previous NN's group (pad to vnmax with dummies)
            gid = point_to_group[str(best_pid)]
            row = ag_groups[gid]
            # simulate dummies as entries with pid 0 -> they don't add real
            # candidates and take up slots in cmax
            added = 0
            for x, y, pid, _ in row:
                if pid != 0 and pid not in candidates and pid not in selected:
                    candidates[pid] = (x, y)
                added += 1
            # Pad with dummy slots up to vnmax (they occupy capacity but are ignored)
            # We model capacity by limiting total entries (real+dummy) in candidates.
            # This is approximate; real implementation keeps dummies as MAX_DIS slots.
            # For simplicity, if len(candidates) > cmax, keep closest cmax real candidates
            # (dummies would be dropped first due to MAX_DIS).
            if len(candidates) > cmax:
                # Keep closest cmax candidates (real only)
                sorted_cands = sorted(candidates.items(),
                                      key=lambda item: sqdist(item[1]))
                candidates = dict(sorted_cands[:cmax])

            # Prune to keep top-(k - kk + 1) real candidates
            keep = k - kk + 1
            if len(candidates) > keep:
                sorted_cands = sorted(candidates.items(),
                                      key=lambda item: sqdist(item[1]))
                candidates = dict(sorted_cands[:keep])
    return selected


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--points', required=True)
    parser.add_argument('--rects', required=True)
    parser.add_argument('--ag', required=True)
    parser.add_argument('--point-to-group', required=True)
    parser.add_argument('--k', type=int, default=100)
    parser.add_argument('--vnmax', type=int, default=70)
    parser.add_argument('--cmax', type=int, default=None)
    args = parser.parse_args()

    points = np.load(args.points).astype(np.float64)
    bounds, entries_list = load_rects(args.rects)
    ag_groups = load_ag(args.ag)
    with open(args.point_to_group) as f:
        point_to_group = json.load(f)

    min_x, max_x = int(points[:, 0].min()), int(points[:, 0].max())
    min_y, max_y = int(points[:, 1].min()), int(points[:, 1].max())
    q_rng = np.random.default_rng(12345)
    qx = min_x + (int(q_rng.integers(0, 1 << 63)) % (max_x - min_x + 1))
    qy = min_y + (int(q_rng.integers(0, 1 << 63)) % (max_y - min_y + 1))
    q = np.array([qx, qy], dtype=np.float64)
    print(f"Query: ({qx}, {qy})")

    bf = brute_force_knn(points, q, args.k)
    print(f"Brute force first 10: {bf[:10]}")

    cmax = args.cmax if args.cmax is not None else args.k + args.vnmax
    print(f"vnmax={args.vnmax}, cmax={cmax}")
    prot = protocol_knn(points, bounds, entries_list, ag_groups, point_to_group,
                        q, args.k, args.vnmax, cmax)
    print(f"Protocol first 10: {prot[:10]}")

    for i, (a, b) in enumerate(zip(bf, prot)):
        if a != b:
            print(f"First mismatch at position {i}: bf={a}, prot={b}")
            break
    else:
        print("Exact match")


if __name__ == '__main__':
    main()
