#!/usr/bin/env python3
"""Measure total e2e MPC time for candidate max_group_size values per SYN scale,
then pick the minimum-time max_group_size for each scale.

For each (scale, M):
  1. reuse the scale's rect cutting (syn_<n>_rects.txt) under a sweep prefix
  2. build AG table from the cached Voronoi neighbours (no Voronoi recompute)
  3. generate AG + rect RSS shares for dataset syn_<n>_gm<M>_rects
  4. run the MPC binary at k=K_SELECT for NRUNS runs, record median total e2e
Output: /tmp/syn_sweep/measure_results.json  and a printed table.
"""

import json
import shutil
import statistics
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "NN" / "data"
BIN = ROOT / "build" / "test_rect_knn_e2e_network"
CACHE_DIR = Path("/tmp/syn_sweep")
K_SELECT = 50
NRUNS = 3
GSIZE = "12"
RUN_TIMEOUT = 400

CANDIDATES = {
    1024:    [11, 20, 32, 48, 64],
    4096:    [11, 24, 32, 48, 64],
    16384:   [12, 24, 32, 48, 64],
    65536:   [13, 24, 32, 48, 64],
    262144:  [14, 24, 32, 48, 64],
    1048576: [16, 24, 32, 48, 64],
}

PORT = [40100]


def parse_breakdown(path):
    import re
    text = Path(path).read_text()
    m = re.search(r"===BREAKDOWN===(\n\{.*?\n\})", text, re.DOTALL)
    if not m:
        return None
    return json.loads(m.group(1))


def build_shares(n, M):
    prefix = DATA / f"syn_{n}_gm{M}_rects"
    rect_txt = prefix.with_name(prefix.name + ".txt")
    # reuse the scale's rect cutting
    shutil.copyfile(DATA / f"syn_{n}_rects.txt", rect_txt)
    cache = CACHE_DIR / f"nbr_{n}.npz"
    # 1. AG table from cached neighbours
    subprocess.run([sys.executable, str(ROOT / "scripts" / "sweep_syn_groupsize.py"),
                    "--input", str(DATA / f"syn_{n}_31bit.npy"),
                    "--cache", str(cache), "--build", str(M),
                    "--output-prefix", str(prefix)],
                   check=True, stdout=subprocess.DEVNULL)
    # 2. AG shares
    subprocess.run([sys.executable, str(ROOT / "scripts" / "prepare_ag_shares.py"),
                    "--input", str(prefix) + "_ag.txt",
                    "--output-dir", str(DATA)],
                   check=True, stdout=subprocess.DEVNULL)
    # 3. rect shares (with new point_to_group)
    subprocess.run([sys.executable, str(ROOT / "scripts" / "prepare_rect_shares.py"),
                    "--input", str(rect_txt),
                    "--point-to-group", str(prefix) + "_point_to_group.json",
                    "--output-dir", str(DATA)],
                   check=True, stdout=subprocess.DEVNULL)


def run_mpc(dataset, k, run_id):
    out_dir = CACHE_DIR / "mpc" / dataset
    out_dir.mkdir(parents=True, exist_ok=True)
    PORT[0] += 4
    base = PORT[0]
    args = ["--data_dir", str(DATA), "--dataset", dataset, "--vn_dir", str(DATA),
            "--k", str(k), "--scmpgroupsize", GSIZE]
    o = [out_dir / f"run_{run_id}_p{p}.txt" for p in range(3)]
    procs = []
    cmds = [
        [str(BIN), "--party", "0", "--p0_port_p1", str(base), "--p0_port_p2", str(base + 1)] + args,
        [str(BIN), "--party", "1", "--p0_ip", "127.0.0.1", "--p0_port_p1", str(base),
         "--p1_port_p2", str(base + 2)] + args,
        [str(BIN), "--party", "2", "--p0_ip", "127.0.0.1", "--p0_port_p2", str(base + 1),
         "--p1_ip", "127.0.0.1", "--p1_port_p2", str(base + 2)] + args,
    ]
    delays = [0, 1, 2]
    for cmd, d, of in zip(cmds, delays, o):
        if d:
            time.sleep(d)
        procs.append((subprocess.Popen(["timeout", str(RUN_TIMEOUT)] + cmd,
                                       stdout=open(of, "w"), stderr=subprocess.STDOUT), of))
    for p, _ in procs:
        p.wait()
    b0 = parse_breakdown(o[0])
    b2 = parse_breakdown(o[2])
    if not b0 or not b2:
        return None
    off = max(b0["offline_wall_ms"], b2["offline_wall_ms"])
    on = max(b0["online_wall_ms"], b2["online_wall_ms"])
    return off + on, off, on, b0.get("n_groups"), b0.get("vnmax"), b0.get("cmax")


def main():
    scales = [int(x) for x in sys.argv[1:]] or list(CANDIDATES.keys())
    results = {}
    out_json = CACHE_DIR / "measure_results.json"
    if out_json.exists():
        results = json.loads(out_json.read_text())
    for n in scales:
        results.setdefault(str(n), {})
        for M in CANDIDATES[n]:
            key = str(M)
            if key in results[str(n)] and results[str(n)][key].get("total_med"):
                print(f"skip n={n} M={M} (cached)")
                continue
            print(f"=== n={n} M={M}: building shares ===", flush=True)
            build_shares(n, M)
            dataset = f"syn_{n}_gm{M}_rects"
            totals, ons, offs = [], [], []
            meta = {}
            for r in range(NRUNS):
                subprocess.run(["pkill", "-9", "-f", "test_rect_knn_e2e_network"],
                               stderr=subprocess.DEVNULL)
                time.sleep(1)
                res = run_mpc(dataset, K_SELECT, r)
                if res is None:
                    print(f"  run {r}: FAILED")
                    continue
                tot, off, on, ng, vn, cm = res
                totals.append(tot); ons.append(on); offs.append(off)
                meta = {"n_groups": ng, "vnmax": vn, "cmax": cm}
                print(f"  run {r}: total={tot:.1f}ms off={off:.1f} on={on:.1f} "
                      f"groups={ng} cmax={cm}", flush=True)
            if not totals:
                results[str(n)][key] = {"failed": True}
            else:
                results[str(n)][key] = {
                    "total_med": statistics.median(totals),
                    "online_med": statistics.median(ons),
                    "offline_med": statistics.median(offs),
                    **meta,
                }
            out_json.write_text(json.dumps(results, indent=2))
            # bound disk: drop this candidate's share files + MPC outputs
            for f in DATA.glob(f"syn_{n}_gm{M}_rects*"):
                f.unlink()
            mpc_out = CACHE_DIR / "mpc" / dataset
            if mpc_out.exists():
                shutil.rmtree(mpc_out, ignore_errors=True)
        # pick best
        best = min((m for m in results[str(n)].items() if "total_med" in m[1]),
                   key=lambda kv: kv[1]["total_med"], default=None)
        if best:
            print(f"*** scale {n}: best M={best[0]} "
                  f"total={best[1]['total_med']:.1f}ms groups={best[1].get('n_groups')} ***",
                  flush=True)
    out_json.write_text(json.dumps(results, indent=2))
    print("\n=== SUMMARY ===")
    chosen = {}
    lines = ["# SYN max_group_size selection (min total e2e at k=%d, median of %d runs)\n" % (K_SELECT, NRUNS)]
    for n in scales:
        rows = sorted(((int(k), v) for k, v in results[str(n)].items() if "total_med" in v))
        print(f"\nscale {n}:")
        lines.append(f"\n## scale {n}")
        lines.append(f"{'M':>5} {'total_ms':>10} {'online_ms':>10} {'offline_ms':>10} {'groups':>8} {'cmax':>6}")
        for M, v in rows:
            print(f"  M={M:>3} total={v['total_med']:>9.1f} on={v['online_med']:>9.1f} "
                  f"off={v['offline_med']:>9.1f} groups={v.get('n_groups')} cmax={v.get('cmax')}")
            lines.append(f"{M:>5} {v['total_med']:>10.1f} {v['online_med']:>10.1f} "
                         f"{v['offline_med']:>10.1f} {str(v.get('n_groups')):>8} {str(v.get('cmax')):>6}")
        if rows:
            bestM = min(rows, key=lambda kv: kv[1]["total_med"])
            chosen[str(n)] = bestM[0]
            print(f"  -> BEST M={bestM[0]}")
            lines.append(f"-> BEST M={bestM[0]}")
    sel_dir = ROOT / "results"
    sel_dir.mkdir(exist_ok=True)
    (sel_dir / "syn_groupsize_selection.txt").write_text("\n".join(lines) + "\n")
    (CACHE_DIR / "chosen.json").write_text(json.dumps(chosen, indent=2))
    print("\nChosen per scale:", chosen)


if __name__ == "__main__":
    main()
