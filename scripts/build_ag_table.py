#!/usr/bin/env python3
"""Build the Adjacent-Generator (AG) table used for kNN expansion.

Steps:
  1. Build bounded Voronoi polygons with shapely.
  2. Compute Voronoi neighbors by sharing polygon edges.
  3. Greedy grouping: each group is a set of points whose full neighbor-union
     size does not exceed max_group_size.
  4. For each group, list the union of neighbors of its members (including
     neighbors inside the group), with (x, y, id, group_id).
  5. Pad every row to max_entries = max_group_size with dummies.

Outputs:
  <prefix>_ag.txt            -- AG table text file
  <prefix>_point_to_group.json -- mapping point id -> group id
"""

import argparse
import json
import numpy as np
import time
from collections import defaultdict
from pathlib import Path
from shapely import voronoi_polygons
from shapely.geometry import Polygon, box


def compute_voronoi_neighbors(points):
    """Derive Voronoi adjacency by sharing edges of bounded Voronoi polygons."""
    n = len(points)
    xmin, xmax = points[:, 0].min(), points[:, 0].max()
    ymin, ymax = points[:, 1].min(), points[:, 1].max()
    pad = max(xmax - xmin, ymax - ymin)
    bbox = box(xmin - pad, ymin - pad, xmax + pad, ymax + pad)

    mp = __import__('shapely.geometry', fromlist=['MultiPoint']).MultiPoint(points)
    vor = voronoi_polygons(mp, extend_to=bbox, ordered=True)

    polys = []
    for i, poly in enumerate(vor.geoms):
        if not poly.is_valid:
            poly = poly.buffer(0)
        if poly.geom_type == 'MultiPolygon':
            poly = max(poly.geoms, key=lambda p: p.area)
        if poly.is_valid and poly.area > 0:
            polys.append(poly)
        else:
            polys.append(None)

    def edge_key(a, b):
        a = (round(float(a[0]), 4), round(float(a[1]), 4))
        b = (round(float(b[0]), 4), round(float(b[1]), 4))
        return (a, b) if a < b else (b, a)

    edge_map = defaultdict(list)
    for pid, poly in enumerate(polys):
        if poly is None:
            continue
        coords = list(poly.exterior.coords)[:-1]
        m = len(coords)
        for k in range(m):
            key = edge_key(coords[k], coords[(k + 1) % m])
            edge_map[key].append(pid)

    neighbors = [set() for _ in range(n)]
    for pids in edge_map.values():
        if len(pids) < 2:
            continue
        # Degenerate vertices can be shared by more than two cells; connecting
        # all pairs is a safe over-approximation of the true Voronoi graph.
        for i in range(len(pids)):
            for j in range(i + 1, len(pids)):
                a, b = pids[i], pids[j]
                neighbors[a].add(b)
                neighbors[b].add(a)

    # Points with no valid polygon are linked to their nearest neighbor.
    no_poly = [i for i, p in enumerate(polys) if p is None]
    if no_poly:
        print(f"  {len(no_poly)} points had no valid polygon; linking to nearest neighbor")
    for i in no_poly:
        if n == 1:
            continue
        dists = np.linalg.norm(points - points[i], axis=1)
        dists[i] = np.inf
        nn = int(np.argmin(dists))
        neighbors[i].add(nn)
        neighbors[nn].add(i)

    return neighbors


def greedy_grouping(neighbors, max_group_size):
    """Greedy grouping with full neighbor-union constraint.

    Each group row must contain the union of Voronoi neighbors of all its
    members, including neighbors that happen to belong to the same group.
    This matches the AG/VC table semantics used in the Gowalla baseline.
    """
    n = len(neighbors)
    ungrouped = set(range(n))
    groups = []
    point_to_group = {}
    order = sorted(range(n), key=lambda i: len(neighbors[i]), reverse=True)

    for seed in order:
        if seed not in ungrouped:
            continue
        group = {seed}
        ungrouped.remove(seed)
        # full neighbor union of the group (group members appear when they are
        # neighbors of each other)
        neighbor_union = set(neighbors[seed])

        changed = True
        while changed:
            changed = False
            candidates = set()
            for p in group:
                for q in neighbors[p]:
                    if q in ungrouped:
                        candidates.add(q)
            # Prefer high-degree candidates to keep groups compact
            for q in sorted(candidates, key=lambda x: len(neighbors[x]), reverse=True):
                new_union = neighbor_union | neighbors[q]
                if len(new_union) <= max_group_size:
                    group.add(q)
                    ungrouped.remove(q)
                    neighbor_union = new_union
                    changed = True
                    break

        gid = len(groups)
        for p in group:
            point_to_group[p] = gid
        groups.append(group)

    return groups, point_to_group


def build_ag_table(points, groups, neighbors, point_to_group, max_entries):
    ag_rows = []
    for gid, group in enumerate(groups):
        # Full neighbor union: include neighbors inside the group as well.
        # This ensures every Voronoi neighbor of every member is present in the
        # AG row, matching the Gowalla baseline semantics.
        neighbor_set = set()
        for p in group:
            neighbor_set.update(neighbors[p])
        entries = []
        for q in neighbor_set:
            entries.append((int(points[q, 0]), int(points[q, 1]), int(q) + 1, int(point_to_group[q])))
        entries.sort(key=lambda e: e[2])
        while len(entries) < max_entries:
            entries.append((0, 0, 0, 0))
        if len(entries) > max_entries:
            entries = entries[:max_entries]
        ag_rows.append(entries)
    return ag_rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--input', required=True, help='Input .npy file (N x 2)')
    parser.add_argument('--output-prefix', required=True,
                        help='Output prefix, e.g. NN/data/gowalla_1m_rects')
    parser.add_argument('--max-group-size', type=int, required=True,
                        help='Max external neighbor union size (use the VNmax threshold)')
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()

    points = np.load(args.input).astype(np.float64)
    n = len(points)
    print(f"Loaded {n:,} points")

    print("Computing Voronoi neighbors from shared polygon edges...")
    t0 = time.time()
    neighbors = compute_voronoi_neighbors(points)
    print(f"  Done in {time.time() - t0:.1f}s")

    actual_max = max(len(neighbors[i]) for i in range(n))
    print(f"  Actual per-point max degree: {actual_max}")
    if actual_max > args.max_group_size:
        print(f"  WARNING: per-point degree > max_group_size; AG rows may overflow.")

    print(f"\nGreedy grouping (max_group_size={args.max_group_size})...")
    t0 = time.time()
    groups, point_to_group = greedy_grouping(neighbors, args.max_group_size)
    print(f"  {len(groups)} groups in {time.time() - t0:.1f}s")
    group_sizes = [len(g) for g in groups]
    singletons = sum(1 for s in group_sizes if s == 1)
    print(f"  Group size: min={min(group_sizes)}, max={max(group_sizes)}, "
          f"mean={sum(group_sizes) / len(group_sizes):.1f}, singletons={singletons}")

    print("\nBuilding AG table...")
    t0 = time.time()
    ag_rows = build_ag_table(points, groups, neighbors, point_to_group, args.max_group_size)
    print(f"  {len(ag_rows)} rows in {time.time() - t0:.1f}s")
    real_counts = [sum(1 for e in row if e[2] != 0) for row in ag_rows]
    print(f"  Row real-entry count: min={min(real_counts)}, max={max(real_counts)}, "
          f"mean={sum(real_counts) / len(real_counts):.1f}")

    out_prefix = Path(args.output_prefix)
    out_prefix.parent.mkdir(parents=True, exist_ok=True)

    ag_path = out_prefix.parent / (out_prefix.name + "_ag.txt")
    print(f"\nSaving AG table to {ag_path}...")
    with open(ag_path, 'w') as f:
        for entries in ag_rows:
            f.write(";".join(f"{x},{y},{pid},{gid}" for x, y, pid, gid in entries) + ";\n")

    pg_path = out_prefix.parent / (out_prefix.name + "_point_to_group.json")
    print(f"Saving point-to-group mapping to {pg_path}...")
    with open(pg_path, 'w') as f:
        json.dump({str(k + 1): int(v) for k, v in point_to_group.items()}, f)

    print("\nDone!")


if __name__ == '__main__':
    main()
