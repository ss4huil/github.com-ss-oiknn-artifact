#!/usr/bin/env python3
"""Aggregate 10-run breakdown outputs for gowalla_1m_rects k=100."""
import json
import os
import re
import statistics
import sys
from pathlib import Path

NUM_RUNS = 10
FILE_PREFIX = os.environ.get("FILE_PREFIX", "1m_k100_gsize12_run")


def parse_breakdown(path):
    text = Path(path).read_text()
    m = re.search(r"===BREAKDOWN===(\n\{.*?\n\})", text, re.DOTALL)
    if not m:
        raise ValueError(f"No BREAKDOWN found in {path}")
    return json.loads(m.group(1))


def parse_total_ms(path):
    text = Path(path).read_text()
    m = re.search(r"Total:\s+([0-9]+\.[0-9]+)\s+ms", text)
    if not m:
        raise ValueError(f"No Total time found in {path}")
    return float(m.group(1))


def combine_one_run(run_id):
    p0 = parse_breakdown(f"/tmp/{FILE_PREFIX}_{run_id}_p0.txt")
    p1 = parse_breakdown(f"/tmp/{FILE_PREFIX}_{run_id}_p1.txt")
    p2 = parse_breakdown(f"/tmp/{FILE_PREFIX}_{run_id}_p2.txt")

    k = p0["k"]
    knn_rounds = max(0, k - 1)

    # Offline time: max across parties (only one party has each non-zero value)
    off_ms = {}
    for key in p2["offline_ms"]:
        off_ms[key] = max(p0["offline_ms"].get(key, 0.0),
                          p1["offline_ms"].get(key, 0.0),
                          p2["offline_ms"].get(key, 0.0))

    # Offline bytes from P2
    off_bytes = dict(p2["offline_bytes"])

    # Online time from P0 and P1 (for end-to-end online max)
    on_ms_p0 = dict(p0["online_ms"])
    on_ms_p1 = dict(p1["online_ms"])

    # Online bytes/rounds are deterministic formulas; take from P0
    on_bytes = dict(p0["online_bytes"])
    on_rounds = dict(p0["online_rounds"])

    # Result reconstruction time is dominated by the slowest party (P2 receives both shares)
    result_reconstruct_ms = max(on_ms_p0.get("result_reconstruct", 0.0),
                                on_ms_p1.get("result_reconstruct", 0.0),
                                p2["online_ms"].get("result_reconstruct", 0.0))

    # Query distribution time is measured on P2 (user sends shares)
    query_distribution_ms = max(on_ms_p0.get("query_distribution", 0.0),
                                on_ms_p1.get("query_distribution", 0.0),
                                p2["online_ms"].get("query_distribution", 0.0))

    # Wall-clock spans already measured from synchronized barriers inside each party
    offline_e2e_ms = max(p0["offline_wall_ms"], p1["offline_wall_ms"], p2["offline_wall_ms"])
    online_e2e_ms = max(p0["online_wall_ms"], p1["online_wall_ms"], p2["online_wall_ms"])

    return {
        "k": k,
        "knn_rounds": knn_rounds,
        "offline_ms": off_ms,
        "offline_bytes": off_bytes,
        "online_ms_p0": on_ms_p0,
        "online_ms_p1": on_ms_p1,
        "online_bytes": on_bytes,
        "online_rounds": on_rounds,
        "offline_wall_ms": offline_e2e_ms,
        "online_wall_ms": online_e2e_ms,
        "result_reconstruct_ms": result_reconstruct_ms,
        "query_distribution_ms": query_distribution_ms,
    }


def stats(values):
    mean = statistics.mean(values)
    std = statistics.stdev(values) if len(values) > 1 else 0.0
    return mean, std


def fmt_ms(v):
    return f"{v:.3f}"


def fmt_bytes(v):
    if v >= 1024 * 1024:
        return f"{v / (1024 * 1024):.2f} MB"
    if v >= 1024:
        return f"{v / 1024:.2f} KB"
    return f"{v} B"


def main():
    runs = [combine_one_run(i) for i in range(NUM_RUNS)]
    k = runs[0]["k"]
    knn_rounds = runs[0]["knn_rounds"]

    print(f"=== 1M Dataset 10-Run Breakdown (k={k}) ===\n")

    # ---------- Offline breakdown ----------
    print("Offline (dealer P2 key generation + distribution)")
    print(f"{'Module':<14} {'Time (ms)':<18} {'Comm. volume':<18}")
    print("-" * 52)
    off_order = ["rect_cmp", "gamma", "dummy", "scmp", "knn_prep", "p2_send_all", "p0_recv_prep", "p1_recv_prep"]
    for key in off_order:
        times = [r["offline_ms"][key] for r in runs]
        mean_t, std_t = stats(times)
        b = runs[0]["offline_bytes"].get(key, 0)
        print(f"{key:<14} {fmt_ms(mean_t)} ± {fmt_ms(std_t):<10} {fmt_bytes(b):<18}")

    total_off_gen = sum(runs[0]["offline_bytes"][k] for k in ["rect_cmp", "gamma", "dummy", "scmp", "knn_prep"])
    total_off_time_gen = sum(runs[0]["offline_ms"][k] for k in ["rect_cmp", "gamma", "dummy", "scmp", "knn_prep"])
    total_off_time_send = runs[0]["offline_ms"]["p2_send_all"]
    total_off_time_recv = max(runs[0]["offline_ms"]["p0_recv_prep"], runs[0]["offline_ms"]["p1_recv_prep"])
    print(f"{'Total gen':<14} {fmt_ms(total_off_time_gen)}           {fmt_bytes(total_off_gen)}")
    print(f"{'P2 send all':<14} {fmt_ms(total_off_time_send)}")
    print(f"{'P0/P1 recv max':<14} {fmt_ms(total_off_time_recv)}")
    offline_e2e_times = [r["offline_wall_ms"] for r in runs]
    offline_e2e_mean, offline_e2e_std = stats(offline_e2e_times)
    print(f"{'Offline e2e':<14} {fmt_ms(offline_e2e_mean)} ± {fmt_ms(offline_e2e_std)}")
    print()

    # ---------- Online Phase 0 (1NN) breakdown ----------
    print("Online Phase 0 (find 1NN)")
    print(f"{'Module':<14} {'Time (ms)':<18} {'Bytes':<16} {'Rounds':<10}")
    print("-" * 62)
    phase0_modules = [
        ("rect_locate", "rect_locate", "rect_locate"),
        ("dpf_extract", "dpf_extract", "dpf_extract"),
        ("pidis", "pidis", "pidis"),
        ("dummy_check", "dummy_check", "dummy_check"),
        ("layer1", "layer1", "layer1"),
        ("layer2", "layer2", "layer2"),
    ]
    # Query distribution: P2 generates and sends query shares (max across parties)
    qdist_times = [r["query_distribution_ms"] for r in runs]
    qdist_mean, qdist_std = stats(qdist_times)
    qdist_b = runs[0]["online_bytes"]["query_distribution"]
    qdist_r = runs[0]["online_rounds"]["query_distribution"]
    print(f"{'query_distribution':<14} {fmt_ms(qdist_mean)} ± {fmt_ms(qdist_std):<10} {fmt_bytes(qdist_b):<16} {qdist_r:<10}")

    for name, bkey, rkey in phase0_modules:
        times = [r["online_ms_p0"][name] for r in runs]
        mean_t, std_t = stats(times)
        b = runs[0]["online_bytes"][bkey]
        rnd = runs[0]["online_rounds"][rkey]
        print(f"{name:<14} {fmt_ms(mean_t)} ± {fmt_ms(std_t):<10} {fmt_bytes(b):<16} {rnd:<10}")

    # Result reconstruction: P2 receives shares from P0/P1 (max across parties)
    res_times = [r["result_reconstruct_ms"] for r in runs]
    res_mean, res_std = stats(res_times)
    res_b = runs[0]["online_bytes"]["result_reconstruct"]
    res_r = runs[0]["online_rounds"]["result_reconstruct"]
    print(f"{'result_reconstruct':<14} {fmt_ms(res_mean)} ± {fmt_ms(res_std):<10} {fmt_bytes(res_b):<16} {res_r:<10}")
    print()

    # ---------- Online kNN expansion (NN 2..k) breakdown ----------
    print(f"Online kNN expansion (NN 2..{k}, totals over {knn_rounds} rounds)")
    print(f"{'Module':<14} {'Time (ms)':<18} {'Bytes':<16} {'Rounds':<10}")
    print("-" * 62)
    knn_modules = [
        ("knn_extract", "knn_extract_total", "knn_extract_total"),
        ("knn_pidis", "knn_pidis_total", "knn_pidis_total"),
        ("knn_dedup", "knn_dedup_total", "knn_dedup_total"),
        ("knn_rank", "knn_rank_total", "knn_rank_total"),
    ]
    total_knn_t = 0.0
    total_knn_b = 0
    total_knn_r = 0
    for name, bkey, rkey in knn_modules:
        times = [r["online_ms_p0"][name] for r in runs]
        mean_t, std_t = stats(times)
        b = runs[0]["online_bytes"][bkey]
        rnd = runs[0]["online_rounds"][rkey]
        total_knn_t += mean_t
        total_knn_b += b
        total_knn_r += rnd
        print(f"{name:<14} {fmt_ms(mean_t)} ± {fmt_ms(std_t):<10} {fmt_bytes(b):<16} {rnd:<10}")
    print(f"{'kNN total':<14} {fmt_ms(total_knn_t):<18} {fmt_bytes(total_knn_b):<16} {total_knn_r:<10}")
    print()

    # Per-round online kNN numbers
    print(f"Per-round kNN expansion averages (single NN step, over {knn_rounds} rounds)")
    print(f"{'Module':<14} {'Time (ms)':<18} {'Bytes':<16} {'Rounds':<10}")
    print("-" * 62)
    per_round = [
        ("knn_extract", "knn_extract_per_round", "knn_extract_per_round"),
        ("knn_pidis", "knn_pidis_per_round", "knn_pidis_per_round"),
        ("knn_dedup", "knn_dedup_per_round", "knn_dedup_per_round"),
        ("knn_rank", "knn_rank_per_round", "knn_rank_per_round"),
    ]
    for name, bkey, rkey in per_round:
        times = [r["online_ms_p0"][name] for r in runs]
        mean_t_total, std_t_total = stats(times)
        mean_t = mean_t_total / knn_rounds if knn_rounds > 0 else 0.0
        std_t = std_t_total / knn_rounds if knn_rounds > 0 else 0.0
        b = runs[0]["online_bytes"][bkey]
        rnd = runs[0]["online_rounds"][rkey]
        print(f"{name:<14} {fmt_ms(mean_t)} ± {fmt_ms(std_t):<10} {fmt_bytes(b):<16} {rnd:<10}")
    print()

    # ---------- Totals ----------
    total_online_phase0 = sum(runs[0]["online_bytes"][k] for k in ["query_distribution", "rect_locate", "dpf_extract", "pidis", "dummy_check", "layer1", "layer2", "result_reconstruct"])
    total_online_time_phase0 = runs[0]["query_distribution_ms"] + sum(runs[0]["online_ms_p0"][k] for k in ["rect_locate", "dpf_extract", "pidis", "dummy_check", "layer1", "layer2"]) + runs[0]["result_reconstruct_ms"]
    total_online_time = total_online_time_phase0 + total_knn_t
    total_online_bytes = total_online_phase0 + total_knn_b
    total_online_rounds = sum(runs[0]["online_rounds"][k] for k in ["query_distribution", "rect_locate", "dpf_extract", "pidis", "dummy_check", "layer1", "layer2", "result_reconstruct"]) + total_knn_r
    online_e2e_times = [r["online_wall_ms"] for r in runs]
    online_e2e_mean, online_e2e_std = stats(online_e2e_times)
    print("Totals")
    print(f"  Offline gen bytes:    {fmt_bytes(total_off_gen)}")
    print(f"  Offline gen time:     {fmt_ms(total_off_time_gen)} ms")
    print(f"  Offline send time:    {fmt_ms(total_off_time_send)} ms (P2)")
    print(f"  Offline recv time:    {fmt_ms(total_off_time_recv)} ms (P0/P1 max)")
    print(f"  Offline e2e time:     {fmt_ms(offline_e2e_mean)} ± {fmt_ms(offline_e2e_std)} ms")
    print(f"  Online phase0 bytes:  {fmt_bytes(total_online_phase0)}")
    print(f"  Online phase0 time:   {fmt_ms(total_online_time_phase0)} ms (P0 + result reconstruct)")
    print(f"  Online kNN bytes:     {fmt_bytes(total_knn_b)}")
    print(f"  Online kNN time:      {fmt_ms(total_knn_t)} ms")
    print(f"  Total online bytes:   {fmt_bytes(total_online_bytes)}")
    print(f"  Total online rounds:  {total_online_rounds}")
    print(f"  Total online time P0: {fmt_ms(total_online_time)} ms")
    print(f"  Online e2e time:      {fmt_ms(online_e2e_mean)} ± {fmt_ms(online_e2e_std)} ms (max all parties)")

    # Sanity: report total end-to-end time from P0 plus result reconstruction
    total_times = [r["query_distribution_ms"] + r["online_ms_p0"]["rect_locate"] + r["online_ms_p0"]["dpf_extract"] + r["online_ms_p0"]["pidis"]
                   + r["online_ms_p0"]["dummy_check"] + r["online_ms_p0"]["layer1"] + r["online_ms_p0"]["layer2"]
                   + r["result_reconstruct_ms"]
                   + r["online_ms_p0"]["knn_extract"] + r["online_ms_p0"]["knn_pidis"]
                   + r["online_ms_p0"]["knn_dedup"] + r["online_ms_p0"]["knn_rank"]
                   for r in runs]
    mean_tot, std_tot = stats(total_times)
    print(f"  Sum online modules:   {fmt_ms(mean_tot)} ± {fmt_ms(std_tot)} ms")


if __name__ == '__main__':
    main()
