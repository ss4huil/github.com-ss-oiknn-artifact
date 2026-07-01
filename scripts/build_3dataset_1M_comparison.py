#!/usr/bin/env python3
"""Rebuild the 3-dataset (Gowalla / OSMNY / SYN) 1M offline/online/total
comparison across k, using the REBUILT SYN results.

Gowalla/OSMNY 1M : results/scaling_k<K>/<dataset>/run_*_p*.txt
SYN 1M          : results/scaling_syn_rebuilt/k<K>/syn_1048576_rects/run_*_p*.txt
"""
import re
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent / "results"
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
from aggregate_scaling import parse_breakdown

KS = [20, 30, 40, 50, 60, 70, 80, 90, 100]
RUNS = 10

DATASETS = {
    "Gowalla": ROOT / "scaling_k{K}" / "gowalla_1m_rects",
    "OSMNY":   ROOT / "scaling_k{K}" / "osmny_1m_t600_rects",
    "SYN":     ROOT / "scaling_syn_rebuilt" / "k{K}" / "syn_1048576_rects",
}


def parse_ag_info(path):
    """Read the true AG row count from the binary's 'Loaded AG:' stdout."""
    import re
    text = path.read_text()
    m = re.search(r"Loaded AG: rows=(\d+), agSize=(\d+)", text)
    if not m:
        return None, None
    return int(m.group(1)), int(m.group(2))  # agNum, vnmax


def agg(dataset_dir):
    offs, ons, tots, byts = [], [], [], []
    ag_num = ag_vn = None
    cmax = None
    for i in range(RUNS):
        p0 = dataset_dir / f"run_{i}_p0.txt"
        p1 = dataset_dir / f"run_{i}_p1.txt"
        p2 = dataset_dir / f"run_{i}_p2.txt"
        if not (p0.exists() and p2.exists()):
            continue
        try:
            b0 = parse_breakdown(p0); b1 = parse_breakdown(p1); b2 = parse_breakdown(p2)
        except Exception:
            continue
        off = max(b0["offline_wall_ms"], b1["offline_wall_ms"], b2["offline_wall_ms"])
        on = max(b0["online_wall_ms"], b1["online_wall_ms"], b2["online_wall_ms"])
        offs.append(off); ons.append(on); tots.append(off + on)
        ob = b0["online_bytes"]
        byts.append(sum(ob.values()))
        if ag_num is None:
            ag_num, ag_vn = parse_ag_info(p0)
        cmax = b0.get("cmax")
    if not tots:
        return None
    m = lambda v: statistics.mean(v)
    return {"offline": m(offs), "online": m(ons), "total": m(tots),
            "bytes": m(byts), "ag_num": ag_num, "vnmax": ag_vn, "cmax": cmax, "runs": len(tots)}


def main():
    out = []
    out.append("# Three-dataset 1M comparison (Gowalla / OSMNY / SYN-rebuilt)")
    out.append("# offline / online / total e2e (ms), mean of 10 runs. SYN AG tables rebuilt")
    out.append("# with min-total-time max_group_size per scale.\n")

    # parameter line per dataset (k-independent vnmax/n_groups)
    params = {}
    for name, tmpl in DATASETS.items():
        for K in KS:
            d = Path(str(tmpl).replace("{K}", str(K)))
            a = agg(d)
            if a:
                params[name] = a
                break
    out.append("## 1M AG-table parameters (true AG rows = agNum)")
    out.append(f"{'dataset':>10} {'agNum':>10} {'vnmax':>7} {'cmax(k=20)':>12}")
    for name in DATASETS:
        a = params.get(name)
        if a:
            out.append(f"{name:>10} {str(a['ag_num']):>10} {str(a['vnmax']):>7} {str(a['cmax']):>12}")
    out.append("")

    for metric, label in [("offline", "Offline e2e (ms)"),
                          ("online", "Online e2e (ms)"),
                          ("total", "Total e2e (ms)")]:
        out.append(f"\n## {label} — mean of 10 runs")
        out.append(f"{'k':>4} {'Gowalla':>12} {'OSMNY':>12} {'SYN':>12}")
        out.append("-" * 44)
        for K in KS:
            vals = {}
            for name, tmpl in DATASETS.items():
                d = Path(str(tmpl).replace("{K}", str(K)))
                a = agg(d)
                vals[name] = a[metric] if a else None
            def f(v): return f"{v:>12.1f}" if v is not None else f"{'--':>12}"
            out.append(f"{K:>4} {f(vals['Gowalla'])} {f(vals['OSMNY'])} {f(vals['SYN'])}")

    text = "\n".join(out) + "\n"
    dest = ROOT / "scaling_1M_offline_online_3datasets_rebuilt.txt"
    dest.write_text(text)
    print(text)
    print(f"Written to {dest}")


if __name__ == "__main__":
    main()
