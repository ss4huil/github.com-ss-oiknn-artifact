#!/usr/bin/env python3
"""Aggregate multi-seed MPC run logs into a Gowalla-style summary.txt.

Usage:
    python3 scripts/summarize_multi_runs.py --logs results/mpc_osmny_multi/k1 --out results/mpc_osmny_multi/k1/summary.txt
"""
import argparse
import json
import re
import statistics
from pathlib import Path


def extract_breakdowns(text):
    return [json.loads(m) for m in re.findall(r'===BREAKDOWN===\s*(\{.*?\})\s*(?======|$)', text, re.DOTALL)]


def parse_run(log_dir, dataset, k, run_id):
    base = f"{dataset}_k{k}_run_{run_id}"
    p0_text = (Path(log_dir) / f"{base}_p0.txt").read_text()
    p1_text = (Path(log_dir) / f"{base}_p1.txt").read_text()
    p2_text = (Path(log_dir) / f"{base}_p2.txt").read_text()

    p0_bds = extract_breakdowns(p0_text)
    p1_bds = extract_breakdowns(p1_text)
    p2_bds = extract_breakdowns(p2_text)
    if not (p0_bds and p1_bds and p2_bds):
        return None

    p0 = p0_bds[0]
    p2 = p2_bds[-1]
    p1 = p1_bds[0]

    def summary_ms(text, label):
        # label may contain spaces; the log can have multiple spaces between words
        pat_label = r'\s+'.join(re.escape(part) for part in label.split())
        m = re.search(rf'{pat_label}\s*[:\s]+([\d.]+) ms', text)
        return float(m.group(1)) if m else None

    record = {
        'dataset': dataset,
        'k': k,
        'run': run_id,
        'R': p0['R'], 'M': p0['M'], 'n_groups': p0['n_groups'],
        'vnmax': p0['vnmax'], 'cmax': p0['cmax'],
        'offline_e2e_ms': summary_ms(p2_text, 'Offline e2e'),
        'online_e2e_ms': summary_ms(p2_text, 'Online e2e'),
        'total_e2e_ms': summary_ms(p2_text, 'Total e2e'),
        'offline_ms': p2.get('offline_ms', {}),
        'offline_bytes': p2.get('offline_bytes', {}),
        'online_ms': p0.get('online_ms', {}),
        'online_bytes': p0.get('online_bytes', {}),
        'p0_recv_prep_ms': p0.get('offline_ms', {}).get('p0_recv_prep'),
        'p1_recv_prep_ms': p1.get('offline_ms', {}).get('p1_recv_prep'),
    }
    return record


def mean_std(values):
    vals = [v for v in values if v is not None]
    if not vals:
        return None, None
    if len(vals) == 1:
        return vals[0], 0.0
    return statistics.mean(vals), statistics.stdev(vals)


def fmt_ms(mean, std):
    if mean is None:
        return '-'
    if std is None or std == 0:
        return f"{mean:.3f}"
    return f"{mean:.3f} ± {std:.3f}"


def fmt_bytes(b):
    if b is None:
        return '-'
    if b >= 1024*1024*1024:
        return f"{b/1024**3:.2f} GB"
    if b >= 1024*1024:
        return f"{b/1024**2:.2f} MB"
    if b >= 1024:
        return f"{b/1024:.2f} KB"
    return f"{b} B"


def aggregate(runs):
    if not runs:
        return {}
    agg = {'R': runs[0]['R'], 'M': runs[0]['M'], 'n_groups': runs[0]['n_groups'],
           'vnmax': runs[0]['vnmax'], 'cmax': runs[0]['cmax']}

    for key in ['offline_e2e_ms', 'online_e2e_ms', 'total_e2e_ms', 'p0_recv_prep_ms', 'p1_recv_prep_ms']:
        agg[key] = mean_std([r[key] for r in runs])

    # offline modules
    for mkey in ['rect_cmp', 'gamma', 'dummy', 'scmp', 'knn_prep', 'p2_send_all']:
        agg[f'off_{mkey}_ms'] = mean_std([r['offline_ms'].get(mkey) for r in runs])
        # bytes are deterministic
        bvals = [r['offline_bytes'].get(mkey) for r in runs]
        agg[f'off_{mkey}_bytes'] = bvals[0] if bvals else None

    # online base modules
    for mkey in ['query_distribution', 'rect_locate', 'dpf_extract', 'pidis', 'dummy_check', 'layer1', 'layer2', 'result_reconstruct']:
        agg[f'on_{mkey}_ms'] = mean_std([r['online_ms'].get(mkey) for r in runs])
        agg[f'on_{mkey}_bytes'] = runs[0]['online_bytes'].get(mkey)

    # online knn totals
    for mkey in ['knn_extract', 'knn_pidis', 'knn_dedup', 'knn_rank']:
        agg[f'on_{mkey}_ms'] = mean_std([r['online_ms'].get(mkey) for r in runs])
        agg[f'on_{mkey}_bytes'] = runs[0]['online_bytes'].get(mkey + '_total')

    # total online bytes (excluding per-round double count)
    online_total = 0
    for key, v in runs[0]['online_bytes'].items():
        if isinstance(v, int) and not key.endswith('_per_round'):
            online_total += v
    agg['online_total_bytes'] = online_total

    offline_total = sum(v for v in runs[0]['offline_bytes'].values() if isinstance(v, int))
    agg['offline_total_bytes'] = offline_total
    return agg


def write_summary(log_dir, out_path):
    log_dir = Path(log_dir)
    # discover datasets
    datasets = sorted(set(re.match(r'(.+)_k\d+_run_\d+_p0\.txt', f.name).group(1)
                          for f in log_dir.glob('*_p0.txt')))
    ks = sorted(set(int(re.search(r'_k(\d+)_run_', f.name).group(1)) for f in log_dir.glob('*_p0.txt')))

    lines = []
    lines.append(f"=== OSMNY Multi-Seed 10-Run Summary ({log_dir.name}) ===\n")
    for k in ks:
        lines.append(f"\n# k = {k}\n")
        for dataset in datasets:
            runs = []
            for run_id in range(10):
                r = parse_run(log_dir, dataset, k, run_id)
                if r:
                    runs.append(r)
            if not runs:
                continue
            agg = aggregate(runs)
            lines.append(f"\n## Dataset: {dataset} (R={agg['R']}, M={agg['M']}, n_groups={agg['n_groups']}, vnmax={agg['vnmax']}, cmax={agg['cmax']})\n")

            lines.append("Offline (dealer P2 key generation + distribution)\n")
            lines.append(f"{'Module':<18} {'Time (ms)':<25} {'Comm. volume':<15}\n")
            lines.append("-" * 60 + "\n")
            for key in ['rect_cmp', 'gamma', 'dummy', 'scmp', 'knn_prep', 'p2_send_all']:
                t = fmt_ms(*agg[f'off_{key}_ms'])
                b = fmt_bytes(agg[f'off_{key}_bytes'])
                lines.append(f"{key:<18} {t:<25} {b:<15}\n")
            for key in ['p0_recv_prep', 'p1_recv_prep']:
                t = fmt_ms(*agg[f'{key}_ms'])
                lines.append(f"{key:<18} {t:<25} {'-':<15}\n")
            off_e2e = fmt_ms(*agg['offline_e2e_ms'])
            lines.append(f"{'Offline e2e':<18} {off_e2e:<25} {fmt_bytes(agg['offline_total_bytes']):<15}\n")

            lines.append("\nOnline Phase 0 (find 1NN)\n")
            lines.append(f"{'Module':<18} {'Time (ms)':<25} {'Bytes':<15} {'Rounds':<8}\n")
            lines.append("-" * 70 + "\n")
            rounds = {'query_distribution':1,'rect_locate':3,'dpf_extract':1,'pidis':1,'dummy_check':1,'layer1':2,'layer2':2,'result_reconstruct':1}
            for key in ['query_distribution','rect_locate','dpf_extract','pidis','dummy_check','layer1','layer2','result_reconstruct']:
                t = fmt_ms(*agg[f'on_{key}_ms'])
                b = fmt_bytes(agg[f'on_{key}_bytes'])
                lines.append(f"{key:<18} {t:<25} {b:<15} {rounds[key]:<8}\n")

            knn_rounds = max(0, k - 1)
            lines.append("\nOnline kNN expansion (NN 2..k, totals over all rounds)\n")
            lines.append(f"{'Module':<18} {'Time (ms)':<25} {'Bytes':<15}\n")
            lines.append("-" * 60 + "\n")
            for key in ['knn_extract','knn_pidis','knn_dedup','knn_rank']:
                t = fmt_ms(*agg[f'on_{key}_ms'])
                b = fmt_bytes(agg[f'on_{key}_bytes'])
                lines.append(f"{key:<18} {t:<25} {b:<15}\n")

            lines.append("\nPer-round kNN expansion averages (single NN step)\n")
            lines.append(f"{'Module':<18} {'Time (ms)':<25} {'Bytes':<15}\n")
            lines.append("-" * 60 + "\n")
            for key in ['knn_extract','knn_pidis','knn_dedup','knn_rank']:
                mean, std = agg[f'on_{key}_ms']
                if mean is not None and knn_rounds > 0:
                    per_mean = mean / knn_rounds
                    per_std = std / knn_rounds if std else 0.0
                    t = fmt_ms(per_mean, per_std)
                else:
                    t = '-'
                b_total = agg[f'on_{key}_bytes'] or 0
                b = fmt_bytes(b_total // knn_rounds if knn_rounds > 0 else 0)
                lines.append(f"{key:<18} {t:<25} {b:<15}\n")

            lines.append("\nTotals\n")
            lines.append(f"  Offline total bytes: {fmt_bytes(agg['offline_total_bytes'])}\n")
            lines.append(f"  Online total bytes:  {fmt_bytes(agg['online_total_bytes'])}\n")
            lines.append(f"  Offline e2e time:    {fmt_ms(*agg['offline_e2e_ms'])} ms\n")
            lines.append(f"  Online e2e time:     {fmt_ms(*agg['online_e2e_ms'])} ms\n")
            lines.append(f"  Total e2e time:      {fmt_ms(*agg['total_e2e_ms'])} ms\n")

    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    Path(out_path).write_text(''.join(lines))
    print(f"Wrote summary to {out_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--logs', required=True, help='Directory with per-run logs')
    parser.add_argument('--out', required=True, help='Output summary.txt path')
    args = parser.parse_args()
    write_summary(args.logs, args.out)


if __name__ == '__main__':
    main()
