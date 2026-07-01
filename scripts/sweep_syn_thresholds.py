#!/usr/bin/env python3
"""Sweep rect-cutting thresholds for a SYN scale and report R/M."""

import argparse
import subprocess
from pathlib import Path


def parse_rects_file(path):
    max_m = 0
    r = 0
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            _, body = line.split(':', 1)
            entries = [e.strip() for e in body.split(';') if e.strip()]
            max_m = max(max_m, len(entries))
            r += 1
    return r, max_m


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--input', required=True)
    parser.add_argument('--output-prefix', required=True)
    parser.add_argument('--thresholds', default='50,100,150,200,300,600,1500')
    args = parser.parse_args()

    thresholds = [int(x) for x in args.thresholds.split(',')]
    print(f"{'Threshold':>10} {'R':>8} {'M':>8}")
    for t in thresholds:
        out = f"{args.output_prefix}_t{t}_rects.txt"
        subprocess.run([
            'python3', 'scripts/generate_rect_dataset.py',
            '--input', args.input,
            '--output', out,
            '--threshold', str(t), '--max-depth', '25'
        ], check=True)
        r, m = parse_rects_file(out)
        print(f"{t:>10} {r:>8} {m:>8}")


if __name__ == '__main__':
    main()
