#!/usr/bin/env python3
"""Parse MPC experiment logs and verify correctness against brute force."""
import argparse
import json
import numpy as np
import re
from pathlib import Path


def extract_breakdowns(text):
    """Return list of JSON objects found after ===BREAKDOWN=== markers."""
    blocks = re.findall(r'===BREAKDOWN===\s*(\{.*?\})\s*(?======|$)', text, re.DOTALL)
    parsed = []
    for b in blocks:
        try:
            parsed.append(json.loads(b))
        except Exception:
            continue
    return parsed


def parse_log(log_path):
    text = Path(log_path).read_text()
    info = {}
    # dataset/k
    m = re.search(r'"dataset":"([^"]+)"', text)
    if m:
        info['dataset'] = m.group(1)
    m = re.search(r'"k":(\d+)', text)
    if m:
        info['k'] = int(m.group(1))
    else:
        m = re.search(r'Loaded: R=(\d+), M=(\d+), n_groups=(\d+)', text)
        if m:
            info['R'] = int(m.group(1))
            info['M'] = int(m.group(2))
            info['n_groups'] = int(m.group(3))
        m = re.search(r'"k":(\d+)', text)
        if m:
            info['k'] = int(m.group(1))
        info['dataset'] = 'unknown'

    # query
    m = re.search(r'Query: qx=(\d+) qy=(\d+)', text)
    if m:
        info['query'] = (int(m.group(1)), int(m.group(2)))
    else:
        info['query'] = None

    # top-k results
    results = []
    for line in text.splitlines():
        m = re.match(r'\s*k=(\d+)\s+dis=(\d+)\s+idx=(\d+)', line)
        if m:
            results.append((int(m.group(1)), int(m.group(2)), int(m.group(3))))
    info['results'] = results

    # performance summary (from P2 aggregated summary)
    m = re.search(r'Offline e2e[:\s]+([\d.]+) ms', text)
    if m:
        info['offline_ms'] = float(m.group(1))
    m = re.search(r'Online\s+e2e[:\s]+([\d.]+) ms', text)
    if m:
        info['online_ms'] = float(m.group(1))
    m = re.search(r'Total\s+e2e[:\s]+([\d.]+) ms', text)
    if m:
        info['total_ms'] = float(m.group(1))

    # Extract per-party breakdown JSONs.
    bds = extract_breakdowns(text)
    if bds:
        # First breakdown (P0) has online per-module timing/bytes and wall times.
        p0 = bds[0]
        info.update({
            'R': p0.get('R'),
            'M': p0.get('M'),
            'n_groups': p0.get('n_groups'),
            'vnmax': p0.get('vnmax'),
            'cmax': p0.get('cmax'),
            'offline_wall_ms': p0.get('offline_wall_ms'),
            'online_wall_ms': p0.get('online_wall_ms'),
        })
        # Last breakdown (P2) has offline generation timing/bytes.
        p2 = bds[-1]
        info['p2_offline_ms'] = p2.get('offline_ms')
        info['p2_offline_bytes'] = p2.get('offline_bytes')
        info['p0_online_ms'] = p0.get('online_ms')
        info['p0_online_bytes'] = p0.get('online_bytes')

    return info


def brute_force_topk(points, q, k):
    q = np.array(q, dtype=np.float64)
    diffs = points.astype(np.float64) - q
    dists = np.einsum('ij,ij->i', diffs, diffs)
    if k == 1:
        idx = int(np.argmin(dists))
        return [(idx + 1, int(dists[idx]))]
    part = np.argpartition(dists, k - 1)[:k]
    order = np.argsort(dists[part])
    return [(int(p + 1), int(dists[p])) for p in part[order]]


def verify(info, points_dir):
    q = info['query']
    if q is None or not info['results']:
        return None, None
    # map dataset name to npy file
    dataset = info['dataset']
    # e.g. osmny_4096_rects -> osmny_4096_31bit.npy
    # threshold variants: osmny_1m_t300_rects -> osmny_1m_31bit.npy
    stem = dataset.replace('_rects', '')
    stem = re.sub(r'_t\d+$', '', stem)
    candidates = [
        f"{stem}_31bit.npy",
        f"{stem.replace('_1m', '_1048576')}_31bit.npy",
    ]
    # additional mapping for 1m
    points_path = None
    for c in candidates:
        p = Path(points_dir) / c
        if p.exists():
            points_path = p
            break
    if points_path is None:
        # try numeric suffix from the cleaned stem
        m = re.search(r'(\d+)', stem)
        if m:
            for suffix in [m.group(1), str(int(m.group(1)))]:
                p = Path(points_dir) / f"osmny_{suffix}_31bit.npy"
                if p.exists():
                    points_path = p
                    break
    if points_path is None:
        return None, f"points file not found for {dataset}"

    points = np.load(points_path).astype(np.float64)
    k = len(info['results'])
    bf = brute_force_topk(points, q, k)
    mpc = [(idx, dis) for _, dis, idx in info['results']]
    match = all(a[0] == b[0] for a, b in zip(mpc, bf))
    first_mismatch = None
    for i, (a, b) in enumerate(zip(mpc, bf)):
        if a[0] != b[0]:
            first_mismatch = (i, a[0], b[0])
            break
    return match, first_mismatch


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--logs', required=True, help='Directory with MPC logs')
    parser.add_argument('--points-dir', default='NN/data')
    args = parser.parse_args()

    logs = sorted(Path(args.logs).glob('*_k*.log'))
    rows = []
    for log in logs:
        info = parse_log(log)
        match, mismatch = verify(info, args.points_dir)
        row = {
            'log': log.name,
            'dataset': info.get('dataset'),
            'k': info.get('k'),
            'R': info.get('R'),
            'M': info.get('M'),
            'n_groups': info.get('n_groups'),
            'vnmax': info.get('vnmax'),
            'cmax': info.get('cmax'),
            'query': info.get('query'),
            'offline_ms': info.get('offline_ms'),
            'online_ms': info.get('online_ms'),
            'total_ms': info.get('total_ms'),
            'offline_wall_ms': info.get('offline_wall_ms'),
            'online_wall_ms': info.get('online_wall_ms'),
            'match': match,
            'first_mismatch': mismatch,
        }
        # offline generation module details from P2 breakdown
        p2_off = info.get('p2_offline_ms') or {}
        p2_bytes = info.get('p2_offline_bytes') or {}
        for key in ['rect_cmp', 'gamma', 'dummy', 'scmp', 'knn_prep', 'p2_send_all']:
            row[f'off_{key}_ms'] = p2_off.get(key)
            row[f'off_{key}_bytes'] = p2_bytes.get(key)
        row['offline_total_bytes'] = sum(v for v in (p2_bytes or {}).values() if isinstance(v, int))
        # online module details from P0 breakdown
        p0_on = info.get('p0_online_ms') or {}
        p0_bytes = info.get('p0_online_bytes') or {}
        for key in ['query_distribution', 'rect_locate', 'dpf_extract', 'pidis', 'dummy_check',
                    'layer1', 'layer2', 'result_reconstruct',
                    'knn_extract', 'knn_pidis', 'knn_dedup', 'knn_rank']:
            row[f'on_{key}_ms'] = p0_on.get(key)
        # Sum online bytes, excluding per_round keys (their totals are already included)
        online_total = 0
        for key, v in (p0_bytes or {}).items():
            if isinstance(v, int) and not key.endswith('_per_round'):
                online_total += v
        row['online_total_bytes'] = online_total
        for key, v in (p0_bytes or {}).items():
            if isinstance(v, int) and not key.endswith('_per_round'):
                row[f'on_{key}_bytes'] = v
        row['total_bytes'] = row['offline_total_bytes'] + online_total
        rows.append(row)

    print(f"{'Dataset':<25} {'k':<4} {'Offline(ms)':<13} {'Online(ms)':<12} {'Total(ms)':<12} Match")
    for r in rows:
        match_str = 'YES' if r['match'] else ('NO ' + str(r['first_mismatch']) if r['first_mismatch'] else '?')
        print(f"{r['dataset']:<25} {r['k']:<4} {r['offline_ms']:<13.2f} {r['online_ms']:<12.2f} {r['total_ms']:<12.2f} {match_str}")

    out = Path(args.logs) / 'summary.json'
    with open(out, 'w') as f:
        json.dump(rows, f, indent=2)
    print(f"\nSaved summary to {out}")


if __name__ == '__main__':
    main()
