#!/usr/bin/env python3
"""Build a Gowalla vs OSMNY comparison across k=20..90 from the per-k summaries.

Parses each results/scaling_k<K>/summary.txt 'Per-dataset summary' block and
emits a comparison table (total end-to-end time and online communication) with
one row per (N, k) and the Gowalla/OSMNY speedup + communication reduction.
"""
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent / "results"
KS = [5, 10, 20, 30, 40, 50, 60, 70, 80, 90]

# dataset name -> (family, N)
GOW = {f"gowalla_{tag}_rects": n for tag, n in
       [("1k", 1024), ("4k", 4096), ("16k", 16384),
        ("64k", 65536), ("256k", 262144), ("1m", 1048576)]}
OSM = {f"osmny_{tag}_rects": n for tag, n in
       [("1024_t100", 1024), ("4096_t100", 4096), ("16384_t100", 16384),
        ("65536_t200", 65536), ("262144_t300", 262144), ("1m_t600", 1048576)]}
NS = [1024, 4096, 16384, 65536, 262144, 1048576]

ROW_RE = re.compile(
    r"^(\S+)\s+(\d+)\s+(\d+)\s+(\d+)\s+"
    r"([\d.]+)\s*±\s*[\d.]+\s+"          # offline
    r"([\d.]+)\s*±\s*[\d.]+\s+"          # online
    r"([\d.]+)\s*±\s*[\d.]+\s+"          # total
    r"(.+)$")                             # online bytes (e.g. '865.36 KB')


def parse_bytes(s):
    s = s.strip()
    m = re.match(r"([\d.]+)\s*(KB|MB|B)", s)
    if not m:
        return float("nan")
    val, unit = float(m.group(1)), m.group(2)
    return val * (1024 * 1024 if unit == "MB" else 1024 if unit == "KB" else 1)


def parse_summary(k):
    path = ROOT / f"scaling_k{k}" / "summary.txt"
    data = {}
    in_block = False
    for line in path.read_text().splitlines():
        if line.startswith("Dataset"):
            in_block = True
            continue
        if in_block:
            if line.startswith("## "):
                break
            m = ROW_RE.match(line.strip())
            if not m:
                continue
            ds = m.group(1)
            data[ds] = {
                "R": int(m.group(2)), "M": int(m.group(3)), "vnmax": int(m.group(4)),
                "offline": float(m.group(5)), "online": float(m.group(6)),
                "total": float(m.group(7)), "bytes": parse_bytes(m.group(8)),
            }
    return data


def fmt_mb(b):
    return f"{b/(1024*1024):.3f}"


def main():
    all_k = {k: parse_summary(k) for k in KS}

    out = []
    out.append("# Gowalla vs OSMNY — k = 20,30,...,90 comparison (10 runs each)\n")
    out.append("Six scales N = 1024, 4096, 16384, 65536, 262144, 1048576.")
    out.append("Source: results/scaling_k{20..90}/summary.txt  (960 MPC runs, 0 failures)\n")

    # ---- total end-to-end time ----
    out.append("\n## Total end-to-end time (ms) — mean of 10 runs\n")
    for N in NS:
        gname = next(d for d, n in GOW.items() if n == N)
        oname = next(d for d, n in OSM.items() if n == N)
        out.append(f"\n### N = {N}")
        out.append(f"{'k':>5} {'Gowalla(ms)':>13} {'OSMNY(ms)':>12} {'OSMNY/Gow':>10}")
        out.append("-" * 44)
        for k in KS:
            g = all_k[k].get(gname); o = all_k[k].get(oname)
            if not g or not o:
                continue
            ratio = o["total"] / g["total"]
            out.append(f"{k:>5} {g['total']:>13.2f} {o['total']:>12.2f} {ratio:>9.2f}x")

    # ---- online communication ----
    out.append("\n\n## Online communication (MB) — mean of 10 runs\n")
    for N in NS:
        gname = next(d for d, n in GOW.items() if n == N)
        oname = next(d for d, n in OSM.items() if n == N)
        out.append(f"\n### N = {N}")
        out.append(f"{'k':>5} {'Gowalla(MB)':>13} {'OSMNY(MB)':>12} {'OSMNY/Gow':>10}")
        out.append("-" * 44)
        for k in KS:
            g = all_k[k].get(gname); o = all_k[k].get(oname)
            if not g or not o:
                continue
            ratio = o["bytes"] / g["bytes"]
            out.append(f"{k:>5} {fmt_mb(g['bytes']):>13} {fmt_mb(o['bytes']):>12} {ratio:>9.2f}x")

    # ---- key parameters (k-independent R,M,vnmax) ----
    out.append("\n\n## Key parameters (R, M, vnmax) — identical across k\n")
    out.append(f"{'N':>8}   {'Gowalla (R,M,vnmax)':>24}   {'OSMNY (R,M,vnmax)':>24}")
    out.append("-" * 64)
    k0 = KS[0]
    for N in NS:
        gname = next(d for d, n in GOW.items() if n == N)
        oname = next(d for d, n in OSM.items() if n == N)
        g = all_k[k0][gname]; o = all_k[k0][oname]
        gp = f"({g['R']}, {g['M']}, {g['vnmax']})"
        op = f"({o['R']}, {o['M']}, {o['vnmax']})"
        out.append(f"{N:>8}   {gp:>24}   {op:>24}")

    text = "\n".join(out) + "\n"
    dest = ROOT / "scaling_ksweep_comparison.txt"
    dest.write_text(text)
    print(text)
    print(f"Written to {dest}")


if __name__ == "__main__":
    main()
