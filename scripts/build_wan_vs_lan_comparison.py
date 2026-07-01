#!/usr/bin/env python3
"""WAN (2.5Gbps, 49ms one-way / ~98ms RTT) vs LAN comparison at k=100, N=2^20.

For each dataset aggregate 10 runs and report, as mean over runs:
  * total offline time      (offline_wall_ms, max across parties)
  * per-module online time  (max across the 3 parties per module)
  * total online time       (online_wall_ms, max across parties)
  * total e2e               (offline_wall + online_wall)
Then print WAN vs LAN side by side with the slowdown ratio.
"""
import json
import re
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent / "results"

DATASETS = ["gowalla_1m_rects", "osmny_1m_t600_rects", "syn_1048576_rects"]
LABEL = {"gowalla_1m_rects": "Gowalla",
         "osmny_1m_t600_rects": "OSMNY",
         "syn_1048576_rects": "SYN"}

LAN_DIR = {
    "gowalla_1m_rects": ROOT / "scaling_k100" / "gowalla_1m_rects",
    "osmny_1m_t600_rects": ROOT / "scaling_k100" / "osmny_1m_t600_rects",
    "syn_1048576_rects": ROOT / "scaling_syn_rebuilt" / "k100" / "syn_1048576_rects",
}
WAN_DIR = {ds: ROOT / "wan_2p5gbps_lat49" / "k100" / ds for ds in DATASETS}

# online module keys in report order
PHASE0 = ["query_distribution", "rect_locate", "dpf_extract", "pidis",
          "dummy_check", "layer1", "layer2", "result_reconstruct"]
KNN = ["knn_extract", "knn_pidis", "knn_dedup", "knn_rank"]
MODULES = PHASE0 + KNN


def parse_breakdown(path):
    m = re.search(r"===BREAKDOWN===(\n\{.*?\n\})", Path(path).read_text(), re.DOTALL)
    if not m:
        return None
    return json.loads(m.group(1))


def agg(d):
    d = Path(d)
    runs = []
    for i in range(10):
        bs = [parse_breakdown(d / f"run_{i}_p{p}.txt") for p in range(3)]
        if any(b is None for b in bs):
            continue
        b0, b1, b2 = bs
        rec = {
            "offline": max(b["offline_wall_ms"] for b in bs),
            "online": max(b["online_wall_ms"] for b in bs),
        }
        for mod in MODULES:
            rec[mod] = max(b["online_ms"].get(mod, 0.0) for b in bs)
        rec["total"] = rec["offline"] + rec["online"]
        runs.append(rec)
    if not runs:
        return None
    keys = ["offline", "online", "total"] + MODULES
    return {k: statistics.mean(r[k] for r in runs) for k in keys} | {"n": len(runs)}


def main():
    out = []
    P = out.append
    P("# WAN vs LAN comparison — N=2^20 (1,048,576), k=100, mean of 10 runs")
    P("# WAN: tc netem on loopback, delay 49ms (one-way) -> RTT ~98ms, rate 2.5 Gbps")
    P("# LAN: unshaped loopback (RTT ~0.01ms, ~unlimited bandwidth)")
    P("# All times in ms; max across the 3 parties per module, averaged over runs.\n")

    A = {ds: {"LAN": agg(LAN_DIR[ds]), "WAN": agg(WAN_DIR[ds])} for ds in DATASETS}

    # --- summary: offline / total-online / total ---
    P("## Headline: offline / online / total e2e (ms)")
    P(f"{'dataset':>9} {'net':>4} {'runs':>5} {'offline':>11} {'online':>11} {'total':>11}")
    P("-" * 60)
    for ds in DATASETS:
        for net in ("LAN", "WAN"):
            a = A[ds][net]
            if not a:
                P(f"{LABEL[ds]:>9} {net:>4} {'--':>5}")
                continue
            P(f"{LABEL[ds]:>9} {net:>4} {a['n']:>5} {a['offline']:>11.1f} "
              f"{a['online']:>11.1f} {a['total']:>11.1f}")
        # ratio row
        la, wa = A[ds]["LAN"], A[ds]["WAN"]
        if la and wa:
            P(f"{LABEL[ds]:>9} {'x':>4} {'':>5} "
              f"{wa['offline']/la['offline']:>10.1f}x "
              f"{wa['online']/la['online']:>10.1f}x "
              f"{wa['total']/la['total']:>10.1f}x")
        P("")

    # --- per-module online breakdown ---
    P("\n## Per-module ONLINE time (ms) — WAN vs LAN")
    for ds in DATASETS:
        la, wa = A[ds]["LAN"], A[ds]["WAN"]
        if not (la and wa):
            continue
        P(f"\n### {LABEL[ds]}")
        P(f"{'module':>20} {'LAN':>11} {'WAN':>11} {'WAN/LAN':>9}")
        P("-" * 54)
        for mod in MODULES:
            lv, wv = la[mod], wa[mod]
            r = f"{wv/lv:>8.1f}x" if lv > 0 else f"{'--':>9}"
            P(f"{mod:>20} {lv:>11.1f} {wv:>11.1f} {r}")
        P(f"{'TOTAL online':>20} {la['online']:>11.1f} {wa['online']:>11.1f} "
          f"{wa['online']/la['online']:>8.1f}x")
    text = "\n".join(out) + "\n"
    dest = ROOT / "wan_vs_lan_1M_k100.txt"
    dest.write_text(text)
    print(text)
    print(f"Written to {dest}")


if __name__ == "__main__":
    main()
