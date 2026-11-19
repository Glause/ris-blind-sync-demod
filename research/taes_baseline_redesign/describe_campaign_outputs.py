"""Descriptive tables from saved rows only; no parameter or inferential changes."""
import argparse
import csv
import json
from collections import defaultdict, Counter
from pathlib import Path
import numpy as np
from .campaign_support import write


def save_csv(path, rows):
    fields = sorted({k for r in rows for k in r})
    with path.open('x') as f:
        w = csv.DictWriter(f, fieldnames=fields); w.writeheader(); w.writerows(rows)


def main():
    p = argparse.ArgumentParser(); p.add_argument('--folder', required=True)
    root = Path(p.parse_args().folder); out = root/'analysis'
    seeds = defaultdict(list); components = defaultdict(list); controls = []; cnn_changes = defaultdict(Counter)
    for file in sorted((root/'base').glob('*.json')):
        d = json.loads(file.read_text()); phase, snr, seed = d['phase'], d['snr'], d['seed']
        prop = next(r for r in d['rows'] if r['method'] == 'Proposed')
        for r in d['rows']:
            for cohort in ['pooled', snr]:
                if r['method'] == 'Proposed':
                    for name, seconds in r['timing_components'].items(): components[(phase, r['method'], cohort, name)].append(seconds)
                if r['method'].startswith('CNN:'):
                    for name in ['feature_seconds', 'inference_seconds', 'redemod_seconds']: components[(phase, r['method'], cohort, name)].append(r[name])
                    changes = cnn_changes[(phase, r['method'], cohort)]
                    changes['n'] += 1
                    changes['fixes_hit'] += int(not prop['hit'] and r['hit'])
                    changes['harms_hit'] += int(prop['hit'] and not r['hit'])
                    changes['accuracy_better'] += int(r['accuracy'] > prop['accuracy'])
                    changes['accuracy_worse'] += int(r['accuracy'] < prop['accuracy'])
        independent = json.loads((root/'independent'/file.name).read_text())
        for r in independent['rows']:
            if r['method'] in ['GA', 'AM-DP']:
                for cohort in ['pooled', snr]: seeds[(phase, r['method'], r['budget'], r['optimizer_seed'], cohort)].append(r)
            if 'fixed window' in r['method']:
                row = {k: v for k, v in r.items() if not isinstance(v, dict)}
                row.update(phase=phase, snr=snr, seed=seed, **r['work'])
                if r['method'] == 'Trust-constr fixed window':
                    trace = independent['traces']['Trust_'+r['budget']]; stages = trace['stages']
                    row.update(preparation_seconds=trace['preparation_seconds'], successful_stages=sum(s['success'] for s in stages),
                               failed_stages=sum(not s['success'] for s in stages), cg_iterations=sum(s['cg_iterations'] for s in stages),
                               first_start_violation=stages[0]['trajectory'][0]['violation'] if stages and stages[0]['trajectory'] else None,
                               max_stage_terminal_violation=max((s['violation'] for s in stages), default=None))
                controls.append(row)
    rows = []
    for (phase, method, budget, opt, snr), rs in seeds.items():
        rows.append(dict(phase=phase, method=method, budget=budget, optimizer_seed=opt, SNR=snr,
                         n=len(rs), hit_percent=float(np.mean([r['hit'] for r in rs])*100),
                         accuracy=float(np.mean([r['accuracy'] for r in rs])),
                         runtime_ms=float(np.mean([r['seconds'] for r in rs])*1000),
                         feasible=sum(r['feasible_output'] for r in rs), status_counts=json.dumps(dict(Counter(r['status'] for r in rs)))))
    save_csv(out/'optimizer_seed_results.csv', rows)
    times = []
    for (phase, method, snr, name), values in components.items():
        times.append(dict(phase=phase, method=method, SNR=snr, component=name, n=len(values),
                          mean_ms=float(np.mean(values)*1000), P50_ms=float(np.median(values)*1000), P95_ms=float(np.quantile(values, .95)*1000)))
    save_csv(out/'runtime_components.csv', times); save_csv(out/'fixed_window_solver_records.csv', controls)
    write(out/'cnn_harm_success.json', [dict(phase=key[0], method=key[1], SNR=key[2], **v) for key, v in cnn_changes.items()])
    lock = json.loads((root/'locked_config.json').read_text())
    write(out/'checkpoint_training_cost.json', dict(
        training_wall_time='unavailable in historical logs; no retraining',
        records=[dict(family=c['family'], training_seed=c['training_seed'], path=c['path'],
                      sha256=c['sha256'], historical_training=c['training']) for c in lock['checkpoints']]))


if __name__ == '__main__': main()
