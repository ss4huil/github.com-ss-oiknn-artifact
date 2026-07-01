#!/usr/bin/env python3
"""Patch rect tables so every point appears in at least one leaf.

Voronoi polygon construction can skip a handful of degenerate points (e.g.
cocircular / on the convex hull).  This script finds any point id that is
missing from all rect rows and inserts it into the leaf rectangle that
contains its coordinate, then re-pads all rows to the new maximum M.
"""

import argparse
import numpy as np
from pathlib import Path


def patch_rects(points_path, rects_path, output_path=None):
    points = np.load(points_path).astype(np.float64)
    n = len(points)

    # Parse rect file
    rows = []
    with open(rects_path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            header, body = line.split(':', 1)
            bounds = tuple(int(v) for v in header.split(','))
            entries = []
            for token in body.rstrip(';').split(';'):
                if not token:
                    continue
                x, y, pid = (int(v) for v in token.split(','))
                entries.append((x, y, pid))
            rows.append((bounds, entries))

    covered = set()
    for bounds, entries in rows:
        for x, y, pid in entries:
            if pid != 0:
                covered.add(pid)

    missing = [i + 1 for i in range(n) if i + 1 not in covered]
    print(f"Loaded {n:,} points; {len(missing)} missing from rect table")

    # Insert each missing point into its containing leaf
    for pid in missing:
        x, y = points[pid - 1]
        x, y = int(x), int(y)
        inserted = False
        for bounds, entries in rows:
            xmin, ymin, xmax, ymax = bounds
            if xmin <= x <= xmax and ymin <= y <= ymax:
                entries.append((x, y, pid))
                inserted = True
                break
        if not inserted:
            print(f"  WARNING: point {pid} at ({x},{y}) not contained in any leaf; appending to leaf 0")
            rows[0][1].append((x, y, pid))

    # Recompute M and pad
    M = max(len(entries) for _, entries in rows)
    print(f"New M = {M}")

    out_path = Path(output_path) if output_path else Path(rects_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, 'w') as f:
        for bounds, entries in rows:
            header = f"{bounds[0]},{bounds[1]},{bounds[2]},{bounds[3]}:"
            body = [f"{x},{y},{pid}" for x, y, pid in entries]
            while len(body) < M:
                body.append("0,0,0")
            if len(body) > M:
                body = body[:M]
            f.write(header + ";".join(body) + ";\n")

    print(f"Wrote patched rect table to {out_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--points', required=True)
    parser.add_argument('--rects', required=True)
    parser.add_argument('--output', default=None, help='Output path (default: overwrite input)')
    args = parser.parse_args()
    patch_rects(args.points, args.rects, args.output)


if __name__ == '__main__':
    main()
