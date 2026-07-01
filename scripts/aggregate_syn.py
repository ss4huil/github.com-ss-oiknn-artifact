#!/usr/bin/env python3
"""Aggregate the full SYN scaling matrix (6 scales x 11 k values x 10 runs)."""

import argparse
import json
import re
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from aggregate_scaling import parse_breakdown, stats, fmt_ms, fmt_bytes


def combine_one(dataset_dir, run_id):
    d = Path(dataset_dir)
    p0 = parse_breakdown(d / f"run_{run_id}_p0.txt")
    p1 = parse_breakdown(d / f"run_{run_id}_p1.txt")
    p2 = parse_breakdown(d / f"run_{run_id}_p2.txt")

    offline_e2e_ms = max(p0["offline_wall_ms"], p1["offline_wall_ms"], p2["offline_wall_ms"])
    online_e2e_ms = max(p0["online_wall_ms"], p1["online_wall_ms"], p2["online_wall_ms"])

    on_bytes = dict(p0["online_bytes"])
    phase0_byte_keys = ["query_distribution", "rect_locate", "dpf_extract", "pidis",
                        "dummy_check", "layer1", "layer2", "result_reconstruct"]
    knn_byte_keys = ["knn_extract_total", "knn_pidis_total", "knn_dedup_total", "knn_rank_total"]
    total_online_bytes = sum(on_bytes[k] for k in phase0_byte_keys if k in on_bytes) + \
                         sum(on_bytes[k] for k in knn_byte_keys if k in on_bytes)

    return {
        "k": p0["k"],
        "R": p0["R"], "M": p0["M"], "vnmax": p0["vnmax"], "cmax": p0["cmax"],
        "offline_e2e_ms": offline_e2e_ms,
        "online_e2e_ms": online_e2e_ms,
        "total_e2e_ms": offline_e2e_ms + online_e2e_ms,
        "total_online_bytes": total_online_bytes,
    }


def summarize_dataset(dataset_dir):
    runs = [combine_one(dataset_dir, i) for i in range(10)]
    r0 = runs[0]
    keys = ["offline_e2e_ms", "online_e2e_ms", "total_e2e_ms", "total_online_bytes"]
    summary = {key: stats([r[key] for r in runs]) for key in keys}
    return r0, summary, runs


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-root", default="results/scaling_syn",
                        help="Root directory containing k*/ subdirectories")
    parser.add_argument("--output", default="results/scaling_syn/summary.txt",
                        help="Where to write the summary")
    args = parser.parse_args()

    root = Path(args.results_root)
    if not root.is_dir():
        print(f"ERROR: {root} does not exist", file=sys.stderr)
        sys.exit(1)

    # Discover k values
    k_dirs = sorted([p for p in root.iterdir() if p.is_dir() and p.name.startswith("k")],
                    key=lambda p: int(p.name[1:]))
    if not k_dirs:
        print(f"ERROR: no k* subdirectories found in {root}", file=sys.stderr)
        sys.exit(1)

    out_lines = []
    out_lines.append("# SYN Scaling Experiment Summary\n")
    out_lines.append(f"Results root: {root.resolve()}\n\n")

    # Master table: one row per (scale, k)
    out_lines.append("## Per-scale, per-k summary (10 runs each)\n")
    out_lines.append(f"{'scale':>8} {'k':>4} {'R':>6} {'M':>6} {'vnmax':>7} "
                     f"{'offline_e2e(ms)':>18} {'online_e2e(ms)':>17} {'total_e2e(ms)':>16} {'online_bytes':>14}")
    out_lines.append("-" * 110)

    all_data = []
    for k_dir in k_dirs:
        k = int(k_dir.name[1:])
        datasets = sorted([p for p in k_dir.iterdir() if p.is_dir()],
                          key=lambda p: int(re.search(r'syn_(\d+)_rects', p.name).group(1)))
        for dataset in datasets:
            r0, summary, runs = summarize_dataset(dataset)
            scale = int(re.search(r'syn_(\d+)_rects', dataset.name).group(1))
            off_mean, off_std = summary["offline_e2e_ms"]
            on_mean, on_std = summary["online_e2e_ms"]
            tot_mean, tot_std = summary["total_e2e_ms"]
            b_mean, _ = summary["total_online_bytes"]
            row = (f"{scale:>8} {k:>4} {r0['R']:>6} {r0['M']:>6} {r0['vnmax']:>7} "
                   f"{fmt_ms(off_mean)} ± {fmt_ms(off_std):<10} "
                   f"{fmt_ms(on_mean)} ± {fmt_ms(on_std):<9} "
                   f"{fmt_ms(tot_mean)} ± {fmt_ms(tot_std):<8} "
                   f"{fmt_bytes(b_mean):>14}")
            out_lines.append(row)
            all_data.append({
                "scale": scale, "k": k, "R": r0["R"], "M": r0["M"], "vnmax": r0["vnmax"],
                "offline_e2e_ms_mean": off_mean, "offline_e2e_ms_std": off_std,
                "online_e2e_ms_mean": on_mean, "online_e2e_ms_std": on_std,
                "total_e2e_ms_mean": tot_mean, "total_e2e_ms_std": tot_std,
                "total_online_bytes_mean": b_mean,
            })

    # Per-k details
    out_lines.append("\n\n## Per-k detailed tables\n")
    for k_dir in k_dirs:
        k = int(k_dir.name[1:])
        datasets = sorted([p for p in k_dir.iterdir() if p.is_dir()],
                          key=lambda p: int(re.search(r'syn_(\d+)_rects', p.name).group(1)))
        out_lines.append(f"\n### k = {k}\n")
        out_lines.append(f"{'scale':>8} {'run':>4} {'off_e2e':>10} {'on_e2e':>10} {'total_e2e':>11} "
                         f"{'online_bytes':>14}")
        out_lines.append("-" * 75)
        for dataset in datasets:
            scale = int(re.search(r'syn_(\d+)_rects', dataset.name).group(1))
            r0, summary, runs = summarize_dataset(dataset)
            for run_id, r in enumerate(runs):
                out_lines.append(f"{scale:>8} {run_id:>4} {r['offline_e2e_ms']:>10.3f} "
                                 f"{r['online_e2e_ms']:>10.3f} {r['total_e2e_ms']:>11.3f} "
                                 f"{fmt_bytes(r['total_online_bytes']):>14}")
            sm = summary
            out_lines.append(f"{'mean':>8} {'--':>4} {sm['offline_e2e_ms'][0]:>10.3f} "
                             f"{sm['online_e2e_ms'][0]:>10.3f} {sm['total_e2e_ms'][0]:>11.3f} "
                             f"{fmt_bytes(sm['total_online_bytes'][0]):>14}")
            out_lines.append(f"{'std':>8} {'--':>4} {sm['offline_e2e_ms'][1]:>10.3f} "
                             f"{sm['online_e2e_ms'][1]:>10.3f} {sm['total_e2e_ms'][1]:>11.3f}")

    out_text = "\n".join(out_lines)
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(out_text + "\n")
    print(out_text)
    print(f"\nSummary written to {out_path}")

    # Also emit JSON for downstream plotting
    json_path = out_path.with_suffix(".json")
    json_path.write_text(json.dumps(all_data, indent=2))
    print(f"JSON summary written to {json_path}")


if __name__ == "__main__":
    main()
