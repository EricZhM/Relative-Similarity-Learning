"""Summarize fixed-final metrics across explicitly selected seed runs."""
import argparse
from pathlib import Path
import numpy as np
from utils import read_json, write_csv


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('runs', nargs='+', type=Path, help='Run directories for one experimental condition.')
    p.add_argument('--output', type=Path, required=True, help='Directory for two summary CSVs.')
    a = p.parse_args()
    rows, seeds = [], set()
    reference = None
    for run in a.runs:
        config = read_json(run / 'arguments.json')
        condition = {k: v for k, v in config.items() if k not in ('seed', 'data_root')}
        if reference is None:
            reference = condition
        elif condition != reference:
            p.error('Select runs from the same experimental condition.')
        seed = config['seed']
        if seed in seeds:
            p.error('Each seed must occur once.')
        seeds.add(seed)
        result = read_json(run / 'result.json')
        if not read_json(run / 'training_complete.json')['completed'] or result['metrics']['epoch'] != config['epochs']:
            p.error(f'Incomplete or nonfinal run: {run}')
        metrics = {k: v for k, v in result['metrics'].items() if isinstance(v, (int, float))}
        metrics.update({f'recall_{i}': v for i, v in enumerate(result['per_class_recall'])})
        metrics.update({f'{k}_recall': v for k, v in result.get('group_recall', {}).items()})
        rows.append(dict(seed=seed, **metrics))
    out = []
    for metric in sorted(set.intersection(*(set(r) for r in rows)) - {'seed', 'epoch', 'step', 'test_count'}):
        values = [r[metric] for r in rows]
        out.append(dict(metric=metric, n=len(values), mean=float(np.mean(values)),
                        sd=float(np.std(values, ddof=1)) if len(values) > 1 else '', seeds=sorted(seeds)))
    write_csv(a.output / 'seed_results.csv', sorted(rows, key=lambda r: r['seed']))
    write_csv(a.output / 'summary_mean_sd.csv', out)


if __name__ == '__main__':
    main()
