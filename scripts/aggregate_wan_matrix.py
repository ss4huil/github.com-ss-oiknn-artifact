#!/usr/bin/env python3
"""Aggregate the full WAN matrix (3 families x 6 scales x k=20..100).

WAN: tc netem on loopback, delay 49ms (one-way, RTT~98ms), rate 2.5 Gbps, 5 runs.
Layout: results/wan_2p5gbps_lat49/k<K>/<dataset>/run_<i>_p{0,1,2}.txt

Records, mirroring the LAN scaling summaries, per (family, N, k) as mean of the
available runs:
  offline_e2e / online_e2e / total_e2e (ms), total_online_bytes,
  total online rounds, AG params (agNum/vnmax/cmax), and per-module online time.
Output: results/wan_matrix_summary.txt  (+ .json for plotting).
"""
import json
import re
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent / "results"
WAN = ROOT / "wan_2p5gbps_lat49"
KS = [5, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100]
SCALES = [1024, 4096, 16384, 65536, 262144, 1048576]
MAXRUNS = 10  # accept up to 10 (1M/k=100 has 10; others 5)

# family -> {scale: dataset_name}
FAMILIES = {
    "Gowalla": {1024: "gowalla_1k_rects", 4096: "gowalla_4k_rects",
                16384: "gowalla_16k_rects", 65536: "gowalla_64k_rects",
                262144: "gowalla_256k_rects", 1048576: "gowalla_1m_rects"},
    "OSMNY": {1024: "osmny_1024_t100_rects", 4096: "osmny_4096_t100_rects",
              16384: "osmny_16384_t100_rects", 65536: "osmny_65536_t200_rects",
              262144: "osmny_262144_t300_rects", 1048576: "osmny_1m_t600_rects"},
    "SYN": {1024: "syn_1024_rects", 4096: "syn_4096_rects",
            16384: "syn_16384_rects", 65536: "syn_65536_rects",
            262144: "syn_262144_rects", 1048576: "syn_1048576_rects"},
}

OFFLINE = ["rect_cmp", "gamma", "dummy", "scmp", "knn_prep"]
PHASE0 = ["query_distribution", "rect_locate", "dpf_extract", "pidis",
          "dummy_check", "layer1", "layer2", "result_reconstruct"]
KNN = ["knn_extract", "knn_pidis", "knn_dedup", "knn_rank"]
MODULES = OFFLINE + PHASE0 + KNN
ROUND_KEYS = ["rect_locate", "dpf_extract", "pidis", "dummy_check", "layer1",
              "layer2", "query_distribution", "result_reconstruct",
              "knn_extract_total", "knn_pidis_total", "knn_dedup_total", "knn_rank_total"]


def pb(path):
    path = Path(path)
    if not path.exists():
        return None
    m = re.search(r"===BREAKDOWN===(\n\{.*?\n\})", path.read_text(), re.DOTALL)
    return json.loads(m.group(1)) if m else None


def agg(k, dataset):
    d = WAN / f"k{k}" / dataset
    if not d.is_dir():
        return None
    runs = []
    for i in range(MAXRUNS):
        bs = [pb(d / f"run_{i}_p{p}.txt") for p in range(3)]
        if any(b is None for b in bs):
            continue
        r = {"offline": max(b["offline_wall_ms"] for b in bs),
             "online": max(b["online_wall_ms"] for b in bs)}
        for m in MODULES:
            if m in OFFLINE:
                r[m] = max(b["offline_ms"].get(m, 0.0) for b in bs)
            else:
                r[m] = max(b["online_ms"].get(m, 0.0) for b in bs)
        r["total"] = r["offline"] + r["online"]
        b0 = bs[0]
        ob = b0.get("online_bytes", {})
        r["bytes"] = sum(ob.values())
        rd = b0.get("online_rounds", {})
        r["rounds"] = sum(rd.get(x, 0) for x in ROUND_KEYS)
        r["agNum"] = b0.get("n_groups"); r["vnmax"] = b0.get("vnmax"); r["cmax"] = b0.get("cmax")
        runs.append(r)
    if not runs:
        return None
    out = {"n": len(runs)}
    for key in ["offline", "online", "total", "bytes", "rounds"] + MODULES:
        out[key] = statistics.mean(r[key] for r in runs)
    for key in ["agNum", "vnmax", "cmax"]:
        out[key] = runs[0][key]
    return out


def fmt(v):
    return f"{v:>11.1f}" if v is not None else f"{'--':>11}"


def grid(L, fam, data, metric, label):
    L(f"\n### {fam} — {label} (ms), mean of runs")
    hdr = f"{'N':>9} " + " ".join(f"{('k'+str(k)):>9}" for k in KS)
    L(hdr)
    L("-" * len(hdr))
    for n in SCALES:
        cells = []
        for k in KS:
            a = data.get((n, k))
            cells.append(f"{a[metric]:>9.1f}" if a else f"{'--':>9}")
        L(f"{n:>9} " + " ".join(cells))


def main():
    L = (out := []).append
    L("# Full WAN matrix summary — 3 datasets x 6 scales x k=20..100")
    L("# WAN: tc netem on lo, delay 49ms (one-way, RTT~98ms), rate 2.5 Gbps. 5 runs/combo")
    L("# (1M/k=100 reused from the earlier 10-run batch). Times in ms; max across 3 parties.")

    DATA = {}  # (fam, n, k) -> agg
    json_rows = []
    for fam, smap in FAMILIES.items():
        for n in SCALES:
            for k in KS:
                a = agg(k, smap[n])
                if a:
                    DATA[(fam, n, k)] = a
                    json_rows.append({"family": fam, "N": n, "k": k, **a})

    # coverage report
    L("\n## Coverage (runs collected per family; '.'=missing)")
    L(f"{'family':>9} {'N':>9} " + " ".join(f"{('k'+str(k)):>4}" for k in KS))
    for fam in FAMILIES:
        for n in SCALES:
            cells = []
            for k in KS:
                a = DATA.get((fam, n, k))
                cells.append(f"{a['n']:>4}" if a else f"{'.':>4}")
            L(f"{fam:>9} {n:>9} " + " ".join(cells))

    # AG params per family/scale (k-independent)
    L("\n## AG-table parameters per family/scale (agNum / vnmax / cmax@k=20)")
    L(f"{'family':>9} {'N':>9} {'agNum':>8} {'vnmax':>7} {'cmax':>7}")
    for fam in FAMILIES:
        for n in SCALES:
            a = DATA.get((fam, n, 20)) or next((DATA[(fam, n, k)] for k in KS if (fam, n, k) in DATA), None)
            if a:
                L(f"{fam:>9} {n:>9} {str(a['agNum']):>8} {str(a['vnmax']):>7} {str(a['cmax']):>7}")

    # headline grids per family
    for fam in FAMILIES:
        fdata = {(n, k): DATA.get((fam, n, k)) for n in SCALES for k in KS}
        L(f"\n\n## ===== {fam} =====")
        for metric, lab in [("offline", "Offline e2e"), ("online", "Online e2e"),
                            ("total", "Total e2e")]:
            grid(L, fam, fdata, metric, lab)
        # rounds + bytes grids
        L(f"\n### {fam} — online rounds")
        hdr = f"{'N':>9} " + " ".join(f"{('k'+str(k)):>9}" for k in KS)
        L(hdr); L("-" * len(hdr))
        for n in SCALES:
            L(f"{n:>9} " + " ".join(
                (f"{fdata[(n,k)]['rounds']:>9.0f}" if fdata.get((n, k)) else f"{'--':>9}") for k in KS))

    # per-module online breakdown (detailed, one row per family/N/k)
    L("\n\n## Per-module ONLINE time (ms) — detailed")
    L(f"{'family':>9} {'N':>9} {'k':>4} " + " ".join(f"{m[:9]:>9}" for m in MODULES) +
      f" {'on_total':>10}")
    for fam in FAMILIES:
        for n in SCALES:
            for k in KS:
                a = DATA.get((fam, n, k))
                if not a:
                    continue
                L(f"{fam:>9} {n:>9} {k:>4} " +
                  " ".join(f"{a[m]:>9.1f}" for m in MODULES) +
                  f" {a['online']:>10.1f}")

    text = "\n".join(out) + "\n"
    dest = ROOT / "wan_matrix_summary.txt"
    dest.write_text(text)
    (ROOT / "wan_matrix_summary.json").write_text(json.dumps(json_rows, indent=2))
    print(text)
    print(f"Written to {dest}")
    print(f"JSON: {ROOT / 'wan_matrix_summary.json'}")
    done = len(DATA); tot = len(FAMILIES) * len(SCALES) * len(KS)
    print(f"Coverage: {done}/{tot} combos have >=1 run")


if __name__ == "__main__":
    main()
