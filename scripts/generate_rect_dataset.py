#!/usr/bin/env python3
"""Adaptive rectangle cutting for the secure rect kNN protocol.

Output format (one line per rectangle):
    x_min,y_min,x_max,y_max: x1,y1,id1; x2,y2,id2; ...; 0,0,0;

Each rectangle is padded with dummy entries (0,0,0) so every row has exactly
M entries, where M is the maximum number of overlapping Voronoi cells across
all rectangles.
"""

import argparse
import numpy as np
import time
from dataclasses import dataclass
from pathlib import Path
from shapely import voronoi_polygons
from shapely.geometry import Polygon, box
from shapely.strtree import STRtree


@dataclass
class Rect:
    x_min: float
    x_max: float
    y_min: float
    y_max: float

    def width(self):
        return self.x_max - self.x_min

    def height(self):
        return self.y_max - self.y_min

    def area(self):
        return self.width() * self.height()


def build_adaptive_tree(points, rect, depth, max_depth, threshold, count_fn, min_size=1.0):
    """Return leaf list [(rect, overlapping_cells, points_inside)]."""
    mask = ((points[:, 0] >= rect.x_min) & (points[:, 0] <= rect.x_max) &
            (points[:, 1] >= rect.y_min) & (points[:, 1] <= rect.y_max))
    pts_inside = int(mask.sum())
    cells = count_fn(rect)

    if (cells <= threshold or depth >= max_depth or
            rect.area() < min_size or pts_inside <= 1):
        return [(rect, cells, pts_inside)]

    best = None
    best_cost = float('inf')

    for dim in ['x', 'y']:
        if dim == 'x':
            if rect.width() < min_size:
                continue
            coords = points[mask, 0]
            if len(coords) <= 1:
                continue
            pos = float(np.median(coords))
            if not (rect.x_min < pos < rect.x_max):
                continue
            r1 = Rect(rect.x_min, pos, rect.y_min, rect.y_max)
            r2 = Rect(pos, rect.x_max, rect.y_min, rect.y_max)
        else:
            if rect.height() < min_size:
                continue
            coords = points[mask, 1]
            if len(coords) <= 1:
                continue
            pos = float(np.median(coords))
            if not (rect.y_min < pos < rect.y_max):
                continue
            r1 = Rect(rect.x_min, rect.x_max, rect.y_min, pos)
            r2 = Rect(rect.x_min, rect.x_max, pos, rect.y_max)

        c1 = count_fn(r1)
        c2 = count_fn(r2)
        cost = max(c1, c2)
        if cost < best_cost:
            best_cost = cost
            best = (dim, pos, r1, r2)

    if best is None:
        return [(rect, cells, pts_inside)]

    _, _, r1, r2 = best
    return (build_adaptive_tree(points, r1, depth + 1, max_depth, threshold, count_fn, min_size) +
            build_adaptive_tree(points, r2, depth + 1, max_depth, threshold, count_fn, min_size))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--input', required=True, help='Input .npy file (N x 2)')
    parser.add_argument('--output', required=True, help='Output rects .txt file')
    parser.add_argument('--threshold', type=int, default=1500,
                        help='Adaptive cut threshold (max overlapping cells per leaf)')
    parser.add_argument('--max-depth', type=int, default=25,
                        help='Max recursion depth')
    args = parser.parse_args()

    points = np.load(args.input).astype(np.float64)
    n = len(points)
    print(f"Loaded {n:,} points")
    print(f"Range: X=[{points[:, 0].min():.0f}, {points[:, 0].max():.0f}], "
          f"Y=[{points[:, 1].min():.0f}, {points[:, 1].max():.0f}]")

    # Build bounded Voronoi polygons using shapely (handles degenerate OSM data
    # better than scipy+farthest points and avoids precision problems).
    xmin, xmax = points[:, 0].min(), points[:, 0].max()
    ymin, ymax = points[:, 1].min(), points[:, 1].max()
    pad = max(xmax - xmin, ymax - ymin)
    bbox = box(xmin - pad, ymin - pad, xmax + pad, ymax + pad)

    print("\nBuilding Voronoi polygons...")
    t0 = time.time()
    mp = __import__('shapely.geometry', fromlist=['MultiPoint']).MultiPoint(points)
    vor = voronoi_polygons(mp, extend_to=bbox, ordered=True)
    polys = []
    for i, poly in enumerate(vor.geoms):
        if poly.is_valid and poly.area > 0:
            polys.append(poly)
        elif not poly.is_valid:
            poly = poly.buffer(0)
            if poly.geom_type == 'MultiPolygon':
                poly = max(poly.geoms, key=lambda p: p.area)
            if poly.is_valid and poly.area > 0:
                polys.append(poly)
        else:
            # keep placeholder so indices stay aligned with input points
            polys.append(None)
    print(f"  {sum(1 for p in polys if p is not None)} polygons in {time.time() - t0:.1f}s")

    print("Building STRtree...")
    t0 = time.time()
    valid_polys = [p for p in polys if p is not None]
    tree = STRtree(valid_polys)
    print(f"  Done in {time.time() - t0:.1f}s")

    point_to_poly_idx = {i: i for i, p in enumerate(polys) if p is not None}
    poly_to_point = {i: i for i, p in enumerate(polys) if p is not None}

    def count_rect(rect):
        q = box(rect.x_min, rect.y_min, rect.x_max, rect.y_max)
        hits = tree.query(q)
        return sum(1 for idx in hits if valid_polys[idx].intersects(q))

    def get_rect_cells(rect):
        q = box(rect.x_min, rect.y_min, rect.x_max, rect.y_max)
        hits = tree.query(q)
        result = []
        seen = set()
        for idx in hits:
            poly = valid_polys[idx]
            if poly.intersects(q):
                pid = poly_to_point[idx]
                if pid not in seen:
                    seen.add(pid)
                    result.append(pid)
        return result

    print(f"\nBuilding adaptive tree (threshold={args.threshold})...")
    t0 = time.time()
    root_rect = Rect(xmin, xmax, ymin, ymax)
    leaves = build_adaptive_tree(points, root_rect, 0, args.max_depth, args.threshold, count_rect, min_size=1.0)
    print(f"  {len(leaves)} leaves in {time.time() - t0:.1f}s")

    print("\nComputing overlapping cells for each leaf...")
    leaf_data = []
    for i, (rect, _, _) in enumerate(leaves):
        if i % 100 == 0:
            print(f"  {i}/{len(leaves)}...")
        pids = get_rect_cells(rect)
        entries = [(int(points[pid, 0]), int(points[pid, 1]), pid + 1) for pid in pids]
        leaf_data.append((rect, entries))

    M = max(len(entries) for _, entries in leaf_data)
    print(f"\nMax overlapping cells (M): {M}")
    print(f"Total leaves: {len(leaf_data)}")

    print(f"\nSaving to {args.output}...")
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, 'w') as f:
        for rect, entries in leaf_data:
            header = f"{int(rect.x_min)},{int(rect.y_min)},{int(rect.x_max)},{int(rect.y_max)}:"
            body_entries = [f"{x},{y},{pid}" for x, y, pid in entries]
            while len(body_entries) < M:
                body_entries.append("0,0,0")
            if len(body_entries) > M:
                body_entries = body_entries[:M]
            f.write(header + ";".join(body_entries) + ";\n")

    print("Done!")
    print(f"  Rows: {len(leaf_data)}")
    print(f"  Entries per row: {M}")
    print(f"  Entry format: x,y,id")
    print(f"  Dummy: 0,0,0")


if __name__ == '__main__':
    main()
