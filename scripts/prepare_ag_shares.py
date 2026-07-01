#!/usr/bin/env python3
"""Convert an AG table .txt file into 3-party RSS share files.

Input format per line:
    x1,y1,id1,gid1; x2,y2,id2,gid2; ...; 0,0,0,0;

Output:
    <dataset>_ag_party_{0,1,2}.bin
"""

import argparse
import numpy as np
import os
import struct
from pathlib import Path

AG_DATA_MAGIC = 0x564F524F4E4F4147  # "VORONOAG"
VERSION = 1
HEADER_SIZE = 40
ALIGN = 64
DUMMY_IDX = 1 << 40


def parse_ag_file(path):
    rows = []
    max_m = 0
    with open(path, 'r') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            entries = []
            for entry_str in line.split(';'):
                entry_str = entry_str.strip()
                if not entry_str:
                    continue
                parts = entry_str.split(',')
                if len(parts) != 4:
                    continue
                x, y, pid, gid = map(int, parts)
                nid = DUMMY_IDX if pid == 0 else pid
                entries.append((nid, x, y, gid))
            rows.append(entries)
            max_m = max(max_m, len(entries))

    N = len(rows)
    M = max_m
    arr = np.zeros((N, M, 4), dtype=np.uint64)
    for i, ents in enumerate(rows):
        for j, (pid, x, y, gid) in enumerate(ents):
            arr[i, j, 0] = pid
            arr[i, j, 1] = x
            arr[i, j, 2] = y
            arr[i, j, 3] = gid
    return arr, N, M


def share_rss(values, rng):
    s01 = np.frombuffer(rng.bytes(values.nbytes), dtype=np.uint64).reshape(values.shape)
    s12 = np.frombuffer(rng.bytes(values.nbytes), dtype=np.uint64).reshape(values.shape)
    s20 = (values.astype(np.uint64) - s01 - s12) & np.uint64(0xFFFFFFFFFFFFFFFF)
    return s01, s12, s20


def write_ag_file(path, party_id, N, M,
                  idx_sh0, idx_sh1,
                  x_sh0, x_sh1,
                  y_sh0, y_sh1,
                  g_sh0, g_sh1):
    with open(path, 'wb') as f:
        f.write(struct.pack('<QQQQQ', AG_DATA_MAGIC, N, M, VERSION, party_id))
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
    parser.add_argument('--input', required=True, help='Input AG .txt file')
    parser.add_argument('--output-dir', required=True, help='Output directory')
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    rng = np.random.default_rng(args.seed)

    print("Parsing AG file...")
    arr, N, M = parse_ag_file(args.input)
    print(f"  N={N}, M={M}")

    idx = arr[:, :, 0]
    x = arr[:, :, 1]
    y = arr[:, :, 2]
    g = arr[:, :, 3]

    print("Generating RSS for AG entries...")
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
    parties = [
        (0, idx_s01, idx_s20, x_s01, x_s20, y_s01, y_s20, g_s01, g_s20),
        (1, idx_s01, idx_s12, x_s01, x_s12, y_s01, y_s12, g_s01, g_s12),
        (2, idx_s12, idx_s20, x_s12, x_s20, y_s12, y_s20, g_s12, g_s20),
    ]
    for party_id, i0, i1, x0, x1, y0, y1, g0, g1 in parties:
        path = Path(args.output_dir) / f"{base_name}_party_{party_id}.bin"
        write_ag_file(path, party_id, N, M, i0, i1, x0, x1, y0, y1, g0, g1)
        print(f"  Party {party_id}: {path} ({path.stat().st_size / (1024 * 1024):.1f} MB)")

    meta = {
        'N': int(N), 'M': int(M), 'seed': args.seed,
        'input': args.input, 'magic_ag': AG_DATA_MAGIC,
        'dummy_idx': DUMMY_IDX,
    }
    meta_path = Path(args.output_dir) / f"{base_name}_meta.npy"
    np.save(meta_path, meta)
    print(f"  Metadata: {meta_path}")
    print("Done.")


if __name__ == '__main__':
    main()
