#!/usr/bin/env python3
"""Aggregate 10-run scaling experiment outputs (k=100) across N=2^10..2^18."""
import json
import os
import re
import statistics
import sys
from pathlib import Path

SUBDIR = sys.argv[1] if len(sys.argv) > 1 else "scaling_k100"
ROOT = Path(__file__).resolve().parent.parent / "results" / SUBDIR



def parse_breakdown(path):
    text = Path(path).read_text()
    m = re.search(r"===BREAKDOWN===(\n\{.*?\n\})", text, re.DOTALL)
    if not m:
        raise ValueError(f"No BREAKDOWN found in {path}")
    return json.loads(m.group(1))


def stats(values):
    if len(values) <= 1:
        return values[0] if values else 0.0, 0.0
    return statistics.mean(values), statistics.stdev(values)


def fmt_ms(v):
    return f"{v:.3f}"


def fmt_bytes(v):
    if v >= 1024 * 1024:
        return f"{v / (1024 * 1024):.2f} MB"
    if v >= 1024:
        return f"{v / 1024:.2f} KB"
    return f"{v} B"


def combine_run(dataset, run_id):
    d = ROOT / dataset
    p0 = parse_breakdown(d / f"run_{run_id}_p0.txt")
    p1 = parse_breakdown(d / f"run_{run_id}_p1.txt")
    p2 = parse_breakdown(d / f"run_{run_id}_p2.txt")

    k = p0["k"]
    knn_rounds = max(0, k - 1)

    off_ms = {}
    for key in p2["offline_ms"]:
        off_ms[key] = max(p0["offline_ms"].get(key, 0.0),
                          p1["offline_ms"].get(key, 0.0),
                          p2["offline_ms"].get(key, 0.0))
    off_bytes = dict(p2["offline_bytes"])
    on_ms_p0 = dict(p0["online_ms"])
    on_ms_p1 = dict(p1["online_ms"])
    on_bytes = dict(p0["online_bytes"])
    on_rounds = dict(p0["online_rounds"])

    result_reconstruct_ms = max(on_ms_p0.get("result_reconstruct", 0.0),
                                on_ms_p1.get("result_reconstruct", 0.0),
                                p2["online_ms"].get("result_reconstruct", 0.0))
    query_distribution_ms = max(on_ms_p0.get("query_distribution", 0.0),
                                on_ms_p1.get("query_distribution", 0.0),
                                p2["online_ms"].get("query_distribution", 0.0))

    offline_e2e_ms = max(p0["offline_wall_ms"], p1["offline_wall_ms"], p2["offline_wall_ms"])
    online_e2e_ms = max(p0["online_wall_ms"], p1["online_wall_ms"], p2["online_wall_ms"])

    # Phase 0 online bytes / time (P0-centric + result reconstruct)
    phase0_byte_keys = ["query_distribution", "rect_locate", "dpf_extract", "pidis",
                        "dummy_check", "layer1", "layer2", "result_reconstruct"]
    total_online_phase0_bytes = sum(on_bytes[k] for k in phase0_byte_keys)
    total_online_phase0_time = (query_distribution_ms +
                                on_ms_p0["rect_locate"] + on_ms_p0["dpf_extract"] +
                                on_ms_p0["pidis"] + on_ms_p0["dummy_check"] +
                                on_ms_p0["layer1"] + on_ms_p0["layer2"] +
                                result_reconstruct_ms)

    # kNN expansion totals
    knn_time = (on_ms_p0["knn_extract"] + on_ms_p0["knn_pidis"] +
                on_ms_p0["knn_dedup"] + on_ms_p0["knn_rank"])
    knn_bytes = (on_bytes["knn_extract_total"] + on_bytes["knn_pidis_total"] +
                 on_bytes["knn_dedup_total"] + on_bytes["knn_rank_total"])

    total_online_bytes = total_online_phase0_bytes + knn_bytes
    total_online_time = total_online_phase0_time + knn_time

    return {
        "k": k,
        "R": p0["R"], "M": p0["M"], "n_groups": p0["n_groups"],
        "vnmax": p0["vnmax"], "cmax": p0["cmax"],
        "offline_wall_ms": offline_e2e_ms,
        "online_wall_ms": online_e2e_ms,
        "total_e2e_ms": offline_e2e_ms + online_e2e_ms,
        "offline_gen_ms": sum(off_ms[k] for k in ["rect_cmp", "gamma", "dummy", "scmp", "knn_prep"]),
        "offline_send_ms": off_ms.get("p2_send_all", 0.0),
        "offline_recv_ms": max(off_ms.get("p0_recv_prep", 0.0), off_ms.get("p1_recv_prep", 0.0)),
        "offline_gen_bytes": sum(off_bytes[k] for k in ["rect_cmp", "gamma", "dummy", "scmp", "knn_prep"]),
        "online_phase0_ms": total_online_phase0_time,
        "knn_expand_ms": knn_time,
        "total_online_time": total_online_time,
        "total_online_bytes": total_online_bytes,
        "query_distribution_ms": query_distribution_ms,
        "result_reconstruct_ms": result_reconstruct_ms,
        "rect_locate_ms": on_ms_p0["rect_locate"],
        "layer1_ms": on_ms_p0["layer1"],
        "layer2_ms": on_ms_p0["layer2"],
    }


def summarize_dataset(dataset):
    runs = [combine_run(dataset, i) for i in range(10)]
    r0 = runs[0]
    rows = []
    for r in runs:
        rows.append({
            "run": len(rows),
            "offline_wall_ms": r["offline_wall_ms"],
            "online_wall_ms": r["online_wall_ms"],
            "total_e2e_ms": r["total_e2e_ms"],
            "offline_gen_ms": r["offline_gen_ms"],
            "offline_send_ms": r["offline_send_ms"],
            "offline_recv_ms": r["offline_recv_ms"],
            "online_phase0_ms": r["online_phase0_ms"],
            "knn_expand_ms": r["knn_expand_ms"],
            "total_online_time": r["total_online_time"],
            "total_online_bytes": r["total_online_bytes"],
            "rect_locate_ms": r["rect_locate_ms"],
            "layer1_ms": r["layer1_ms"],
            "layer2_ms": r["layer2_ms"],
        })

    def mean_std(key):
        vals = [row[key] for row in rows]
        return stats(vals)

    summary = {key: mean_std(key) for key in rows[0].keys() if key != "run"}
    return r0["R"], r0["M"], r0["vnmax"], rows, summary


def main():
    datasets = sorted([p.name for p in ROOT.iterdir() if p.is_dir()])
    if not datasets:
        print(f"No datasets found in {ROOT}", file=sys.stderr)
        sys.exit(1)

    sample = next((ROOT / d / "run_0_p0.txt" for d in datasets if (ROOT / d / "run_0_p0.txt").exists()), None)
    k = parse_breakdown(sample)["k"] if sample else "?"

    print(f"# Scaling k={k} Experiment Summary\n")
    print("Per-dataset summary (10 runs each):\n")
    print(f"{'Dataset':<18} {'R':>5} {'M':>5} {'vnmax':>6} {'offline_e2e(ms)':>18} {'online_e2e(ms)':>17} {'total_e2e(ms)':>16} {'online_bytes':>14}")
    print("-" * 115)

    for dataset in datasets:
        R, M, vnmax, rows, summary = summarize_dataset(dataset)
        off_mean, off_std = summary["offline_wall_ms"]
        on_mean, on_std = summary["online_wall_ms"]
        tot_mean, tot_std = summary["total_e2e_ms"]
        b_mean, _ = summary["total_online_bytes"]
        print(f"{dataset:<18} {R:>5} {M:>5} {vnmax:>6} "
              f"{fmt_ms(off_mean)} ± {fmt_ms(off_std):<10} "
              f"{fmt_ms(on_mean)} ± {fmt_ms(on_std):<9} "
              f"{fmt_ms(tot_mean)} ± {fmt_ms(tot_std):<8} "
              f"{fmt_bytes(b_mean):>14}")

    print("\n## Per-run details\n")
    for dataset in datasets:
        R, M, vnmax, rows, summary = summarize_dataset(dataset)
        print(f"\n### {dataset} (R={R}, M={M}, vnmax={vnmax})\n")
        print(f"{'run':>4} {'off_e2e':>10} {'on_e2e':>10} {'total_e2e':>11} "
              f"{'off_gen':>10} {'off_send':>10} {'off_recv':>10} "
              f"{'phase0':>10} {'kNN_exp':>10} {'online_total':>13} {'online_bytes':>14}")
        print("-" * 125)
        for row in rows:
            print(f"{row['run']:>4} "
                  f"{row['offline_wall_ms']:>10.3f} {row['online_wall_ms']:>10.3f} {row['total_e2e_ms']:>11.3f} "
                  f"{row['offline_gen_ms']:>10.3f} {row['offline_send_ms']:>10.3f} {row['offline_recv_ms']:>10.3f} "
                  f"{row['online_phase0_ms']:>10.3f} {row['knn_expand_ms']:>10.3f} {row['total_online_time']:>13.3f} "
                  f"{fmt_bytes(row['total_online_bytes']):>14}")
        sm = summary
        print(f" mean "
              f"{sm['offline_wall_ms'][0]:>10.3f} {sm['online_wall_ms'][0]:>10.3f} {sm['total_e2e_ms'][0]:>11.3f} "
              f"{sm['offline_gen_ms'][0]:>10.3f} {sm['offline_send_ms'][0]:>10.3f} {sm['offline_recv_ms'][0]:>10.3f} "
              f"{sm['online_phase0_ms'][0]:>10.3f} {sm['knn_expand_ms'][0]:>10.3f} {sm['total_online_time'][0]:>13.3f} "
              f"{fmt_bytes(sm['total_online_bytes'][0]):>14}")
        print(f"  std "
              f"{sm['offline_wall_ms'][1]:>10.3f} {sm['online_wall_ms'][1]:>10.3f} {sm['total_e2e_ms'][1]:>11.3f} "
              f"{sm['offline_gen_ms'][1]:>10.3f} {sm['offline_send_ms'][1]:>10.3f} {sm['offline_recv_ms'][1]:>10.3f} "
              f"{sm['online_phase0_ms'][1]:>10.3f} {sm['knn_expand_ms'][1]:>10.3f} {sm['total_online_time'][1]:>13.3f}")


if __name__ == "__main__":
    main()
