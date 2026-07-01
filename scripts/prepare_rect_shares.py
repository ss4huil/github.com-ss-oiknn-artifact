#!/usr/bin/env python3
"""Convert an adaptive-rect .txt file into the RSS share files expected by the
secure kNN protocol:

    <dataset>_bounds_party_{0,1}.bin   -- 2-party ASS of rectangle bounds
    <dataset>_gdata_party_{0,1,2}.bin  -- 3-party RSS of rect entries
                                          (idx, x, y, group_id)

The group_id for each entry is read from the point-to-group JSON produced by
build_ag_table.py.
"""

import argparse
import json
import numpy as np
import os
import struct
from pathlib import Path

RECT_BOUNDS_MAGIC = 0x52454354424F554E  # "RECTBOUN"
RECT_GDATA_MAGIC  = 0x5245435447444154  # "RECTGDAT"
VERSION = 1
HEADER_SIZE = 40
ALIGN = 64
DUMMY_IDX = 1 << 40


def parse_rects_file(path):
    rects = []
    max_m = 0
    with open(path, 'r') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            header, body = line.split(':', 1)
            x_min, y_min, x_max, y_max = map(int, header.split(','))
            entries = []
            for entry_str in body.split(';'):
                entry_str = entry_str.strip()
                if not entry_str:
                    continue
                parts = entry_str.split(',')
                if len(parts) != 3:
                    continue
                x, y, pid = map(int, parts)
                nid = DUMMY_IDX if pid == 0 else pid
                entries.append((nid, x, y))
            rects.append(((x_min, x_max, y_min, y_max), entries))
            max_m = max(max_m, len(entries))

    R = len(rects)
    M = max_m

    bounds = np.zeros((R, 4), dtype=np.uint64)
    entries_arr = np.zeros((R, M, 4), dtype=np.uint64)  # idx, x, y, g

    for i, (bound, ents) in enumerate(rects):
        bounds[i, 0] = bound[0]
        bounds[i, 1] = bound[1]
        bounds[i, 2] = bound[2]
        bounds[i, 3] = bound[3]
        for j, (pid, x, y) in enumerate(ents):
            entries_arr[i, j, 0] = pid
            entries_arr[i, j, 1] = x
            entries_arr[i, j, 2] = y
            # group id filled later

    return bounds, entries_arr, R, M


def share_2pass(values, rng):
    s0 = np.frombuffer(rng.bytes(values.nbytes), dtype=np.uint64).reshape(values.shape)
    s1 = (values.astype(np.uint64) - s0) & np.uint64(0xFFFFFFFFFFFFFFFF)
    return s0, s1


def share_rss(values, rng):
    s01 = np.frombuffer(rng.bytes(values.nbytes), dtype=np.uint64).reshape(values.shape)
    s12 = np.frombuffer(rng.bytes(values.nbytes), dtype=np.uint64).reshape(values.shape)
    s20 = (values.astype(np.uint64) - s01 - s12) & np.uint64(0xFFFFFFFFFFFFFFFF)
    return s01, s12, s20


def write_bounds_file(path, party_id, R, M, bounds_share):
    with open(path, 'wb') as f:
        f.write(struct.pack('<QQQQQ', RECT_BOUNDS_MAGIC, R, M, VERSION, party_id))
        f.write(b'\x00' * (ALIGN - HEADER_SIZE))
        f.write(bounds_share[:, 0].astype(np.int64).tobytes())
        f.write(bounds_share[:, 1].astype(np.int64).tobytes())
        f.write(bounds_share[:, 2].astype(np.int64).tobytes())
        f.write(bounds_share[:, 3].astype(np.int64).tobytes())


def write_gdata_file(path, party_id, R, M,
                     idx_sh0, idx_sh1,
                     x_sh0, x_sh1,
                     y_sh0, y_sh1,
                     g_sh0, g_sh1):
    with open(path, 'wb') as f:
        f.write(struct.pack('<QQQQQ', RECT_GDATA_MAGIC, R, M, VERSION, party_id))
        f.write(b'\x00' * (ALIGN - HEADER_SIZE))
        f.write(idx_sh0.astype(np.int64).tobytes())
        f.write(idx_sh1.astype(np.int64).tobytes())
        f.write(x_sh0.astype(np.int64).tobytes())
        f.write(x_sh1.astype(np.int64).tobytes())
        f.write(y_sh0.astype(np.int64).tobytes())
        f.write(y_sh1.astype(np.int64).tobytes())
        f.write(g_sh0.astype(np.int64).tobytes())
        f.write(g_sh1.astype(np.int64).tobytes())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--input', required=True, help='Input rects .txt file')
    parser.add_argument('--point-to-group', required=True,
                        help='JSON file mapping point id to group id')
    parser.add_argument('--output-dir', required=True, help='Output directory')
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    rng = np.random.default_rng(args.seed)

    print("Parsing rects file...")
    bounds, entries, R, M = parse_rects_file(args.input)
    print(f"  R={R}, M={M}")

    with open(args.point_to_group, 'r') as f:
        point_to_group = {int(k): int(v) for k, v in json.load(f).items()}

    # Fill group ids
    for i in range(R):
        for j in range(M):
            pid = int(entries[i, j, 0])
            if pid == DUMMY_IDX:
                entries[i, j, 3] = 0
            else:
                entries[i, j, 3] = point_to_group.get(pid, 0)

    idx = entries[:, :, 0]
    x = entries[:, :, 1]
    y = entries[:, :, 2]
    g = entries[:, :, 3]

    print("Generating 2P-ASS for bounds...")
    b_s0, b_s1 = share_2pass(bounds, rng)
    b_recon = (b_s0.astype(np.uint64) + b_s1) & np.uint64(0xFFFFFFFFFFFFFFFF)
    assert np.array_equal(b_recon, bounds)
    print("  bounds verify: PASS")

    print("Generating RSS for rect entries (with group id)...")
    idx_s01, idx_s12, idx_s20 = share_rss(idx, rng)
    x_s01, x_s12, x_s20 = share_rss(x, rng)
    y_s01, y_s12, y_s20 = share_rss(y, rng)
    g_s01, g_s12, g_s20 = share_rss(g, rng)

    def verify(s01, s12, s20, orig):
        recon = (s01.astype(np.uint64) + s12 + s20) & np.uint64(0xFFFFFFFFFFFFFFFF)
        return np.array_equal(recon, orig)
    assert verify(idx_s01, idx_s12, idx_s20, idx)
    assert verify(x_s01, x_s12, x_s20, x)
    assert verify(y_s01, y_s12, y_s20, y)
    assert verify(g_s01, g_s12, g_s20, g)
    print("  RSS verify: PASS")

    base_name = Path(args.input).stem

    for party_id, b_sh in [(0, b_s0), (1, b_s1)]:
        path = Path(args.output_dir) / f"{base_name}_bounds_party_{party_id}.bin"
        write_bounds_file(path, party_id, R, M, b_sh)
        print(f"  Bounds Party {party_id}: {path} ({path.stat().st_size / 1024:.1f} KB)")

    parties_gdata = [
        (0, idx_s01, idx_s20, x_s01, x_s20, y_s01, y_s20, g_s01, g_s20),
        (1, idx_s01, idx_s12, x_s01, x_s12, y_s01, y_s12, g_s01, g_s12),
        (2, idx_s12, idx_s20, x_s12, x_s20, y_s12, y_s20, g_s12, g_s20),
    ]
    for party_id, i0, i1, x0, x1, y0, y1, g0, g1 in parties_gdata:
        path = Path(args.output_dir) / f"{base_name}_gdata_party_{party_id}.bin"
        write_gdata_file(path, party_id, R, M, i0, i1, x0, x1, y0, y1, g0, g1)
        print(f"  GData Party {party_id}: {path} ({path.stat().st_size / (1024 * 1024):.1f} MB)")

    meta = {
        'R': int(R), 'M': int(M), 'seed': args.seed,
        'input': args.input, 'point_to_group': args.point_to_group,
        'magic_bounds': RECT_BOUNDS_MAGIC, 'magic_gdata': RECT_GDATA_MAGIC,
        'dummy_idx': DUMMY_IDX,
    }
    meta_path = Path(args.output_dir) / f"{base_name}_meta.npy"
    np.save(meta_path, meta)
    print(f"  Metadata: {meta_path}")
    print("Done.")


if __name__ == '__main__':
    main()
