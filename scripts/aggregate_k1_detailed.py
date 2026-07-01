#!/usr/bin/env python3
"""Aggregate detailed k=1 rerun results.

Reads raw run_{i}_p{0,1,2}.txt outputs from a directory and produces:
  * <out_dir>/detailed_summary.json
  * <out_dir>/detailed_summary.txt

Per-run metrics (max across the 3 parties for wall times, sum for bytes):
  - offline_wall_ms, online_wall_ms, total_wall_ms
  - offline_bytes, online_bytes, total_bytes
  - per-module online_ms and online_bytes
  - metadata: R, M, n_groups, vnmax, cmax, k, dataset

Aggregated statistics: mean ± std over valid runs.
"""
import argparse
import json
import re
import statistics
from pathlib import Path


MODULES = [
    "query_distribution", "rect_locate", "dpf_extract", "pidis", "dummy_check",
    "layer1", "layer2", "result_reconstruct",
    "knn_extract", "knn_pidis", "knn_dedup", "knn_rank",
]


def parse_breakdown(path):
    text = Path(path).read_text()
    m = re.search(r"===BREAKDOWN===(\n\{.*?\n\})", text, re.DOTALL)
    return json.loads(m.group(1)) if m else None


def parse_run(run_dir, run_id):
    paths = [run_dir / f"run_{run_id}_p{p}.txt" for p in range(3)]
    if not all(p.exists() for p in paths):
        return None
    bs = [parse_breakdown(p) for p in paths]
    if any(b is None for b in bs):
        return None
    # Use first valid party for metadata (they are identical across parties)
    b0 = bs[0]
    meta = {k: b0.get(k) for k in ("dataset", "k", "R", "M", "n_groups", "vnmax", "cmax")}

    # Wall times: max across parties
    off_ms = max(b["offline_wall_ms"] for b in bs)
    on_ms = max(b["online_wall_ms"] for b in bs)
    total_ms = off_ms + on_ms

    # Offline bytes from P2 (generation + sending)
    p2 = bs[-1]
    off_bytes = sum(v for v in (p2.get("offline_bytes") or {}).values() if isinstance(v, int))

    # Online bytes from P0 (main online-phase communication)
    p0_bytes = b0.get("online_bytes") or {}
    on_bytes = sum(v for k, v in p0_bytes.items() if isinstance(v, int) and not k.endswith("_per_round"))

    total_bytes = off_bytes + on_bytes

    # Per-module online times: max across parties
    on_mod = {}
    for mod in MODULES:
        vals = [b.get("online_ms", {}).get(mod) for b in bs]
        vals = [v for v in vals if isinstance(v, (int, float))]
        on_mod[mod] = max(vals) if vals else None

    # Per-module online bytes from P0
    on_mod_bytes = {mod: p0_bytes.get(mod) for mod in MODULES}

    return {
        "run_id": run_id,
        **meta,
        "offline_wall_ms": off_ms,
        "online_wall_ms": on_ms,
        "total_wall_ms": total_ms,
        "offline_bytes": off_bytes,
        "online_bytes": on_bytes,
        "total_bytes": total_bytes,
        "online_modules_ms": on_mod,
        "online_modules_bytes": on_mod_bytes,
    }


def aggregate_dataset(run_dir):
    runs = []
    for i in range(1000):
        rec = parse_run(run_dir, i)
        if rec is None:
            break
        runs.append(rec)
    if not runs:
        return None

    numeric_keys = ["offline_wall_ms", "online_wall_ms", "total_wall_ms",
                    "offline_bytes", "online_bytes", "total_bytes"]
    agg = {"n_runs": len(runs), "dataset": runs[0].get("dataset")}
    for k in numeric_keys:
        vals = [r[k] for r in runs]
        agg[f"{k}_mean"] = statistics.mean(vals)
        agg[f"{k}_std"] = statistics.stdev(vals) if len(vals) > 1 else 0.0
        agg[f"{k}_min"] = min(vals)
        agg[f"{k}_max"] = max(vals)

    for mod in MODULES:
        vals = [r["online_modules_ms"][mod] for r in runs if r["online_modules_ms"].get(mod) is not None]
        if vals:
            agg[f"on_{mod}_ms_mean"] = statistics.mean(vals)
            agg[f"on_{mod}_ms_std"] = statistics.stdev(vals) if len(vals) > 1 else 0.0
        bvals = [r["online_modules_bytes"][mod] for r in runs if r["online_modules_bytes"].get(mod) is not None]
        if bvals:
            agg[f"on_{mod}_bytes_mean"] = statistics.mean(bvals)

    return {"runs": runs, "aggregate": agg}


def human_bytes(n):
    for unit in ["B", "KB", "MB", "GB"]:
        if n < 1024:
            return f"{n:.2f} {unit}"
        n /= 1024
    return f"{n:.2f} TB"


def fmt_ms(m, s):
    return f"{m:10.2f} ± {s:6.2f}"


def write_text_summary(results, out_path):
    lines = []
    lines.append("# Detailed k=1 aggregation summary")
    lines.append("")
    for ds_name, data in sorted(results.items()):
        agg = data["aggregate"]
        lines.append(f"## {ds_name}  (n_runs={agg['n_runs']})")
        lines.append("")
        lines.append(f"{'Metric':<25} {'mean':>12} {'std':>10} {'min':>12} {'max':>12}")
        lines.append("-" * 75)
        for suffix in ["_wall_ms", "_bytes"]:
            for prefix in ["offline", "online", "total"]:
                key = f"{prefix}{suffix}"
                m, s, mn, mx = agg[f"{key}_mean"], agg[f"{key}_std"], agg[f"{key}_min"], agg[f"{key}_max"]
                if suffix == "_bytes":
                    lines.append(f"{key:<25} {human_bytes(m):>12} {human_bytes(s):>10} {human_bytes(mn):>12} {human_bytes(mx):>12}")
                else:
                    lines.append(f"{key:<25} {fmt_ms(m, s):>12} {mn:10.2f} {mx:10.2f}")
        lines.append("")
        lines.append("### Per-module online time (ms)")
        lines.append(f"{'module':<25} {'mean':>12} {'std':>10}")
        lines.append("-" * 50)
        for mod in MODULES:
            m = agg.get(f"on_{mod}_ms_mean")
            if m is None:
                continue
            s = agg.get(f"on_{mod}_ms_std", 0.0)
            lines.append(f"{mod:<25} {fmt_ms(m, s):>12}")
        lines.append("")
    Path(out_path).write_text("\n".join(lines) + "\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--roots", nargs="+", required=True,
                        help="Root directories containing dataset subdirs with raw runs")
    parser.add_argument("--out", required=True, help="Output JSON path")
    parser.add_argument("--out-txt", help="Output text summary path")
    args = parser.parse_args()

    results = {}
    for root in args.roots:
        root = Path(root)
        if not root.is_dir():
            continue
        for d in sorted(root.iterdir()):
            if not d.is_dir():
                continue
            data = aggregate_dataset(d)
            if data is None:
                continue
            # Key by dataset name if available, else directory name
            key = data["aggregate"].get("dataset") or d.name
            # If same dataset appears in multiple roots, prefer the one with more runs
            if key in results and results[key]["aggregate"]["n_runs"] >= data["aggregate"]["n_runs"]:
                continue
            results[key] = data

    out_json = Path(args.out)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    with open(out_json, "w") as f:
        json.dump(results, f, indent=2)
    print(f"Wrote JSON summary to {out_json}")

    if args.out_txt:
        write_text_summary(results, args.out_txt)
        print(f"Wrote text summary to {args.out_txt}")


if __name__ == "__main__":
    main()
