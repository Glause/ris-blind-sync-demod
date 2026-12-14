"""Rebuild the paper's paired plots and tables after validating the full protocol."""
from collections import defaultdict
import json
import numpy as np
import matplotlib.pyplot as plt
from analyze_clock import load, interval, summary
from campaign_clock import HERE, FIRST, SWEEP, PAIRED, PERIODS, LOW
from paper_figures import style, performance, controls, representative, read


def aggregate(rows,metric):
    clusters = defaultdict(list)
    for row in rows:
        clusters[row['seed']].append(row[metric])
    return interval([np.mean(clusters[k]) for k in sorted(clusters)])


def fixed_reference(row):
    return dict(results=dict(potts=row['results']['Potts'],
                             clock=row['results']['Clock'],
                             aligned=dict(hit=row['aligned']==row['truth']),
                             renewal=dict(hit=row['renewal']==row['truth'])))


if __name__=='__main__':
    blocks = load()
    assert json.loads((HERE/'summary.json').read_text()) == summary(blocks)
    main = blocks['main']
    asynchronous = blocks['async']
    fixed = [fixed_reference(r) for r in main if r['seed']<FIRST+PAIRED and r['snr'] in LOW]
    groups = [fixed,blocks['irregular']]
    groups.extend([[r for r in asynchronous if r['group']==d] for d in PERIODS])
    with plt.rc_context(style.experiment_style(None)):
        performance(main,interval=aggregate,draws=10000)
        controls(main,main+blocks['rate'],asynchronous,groups,range(FIRST,FIRST+SWEEP))
        representative(next(r for r in read('paper_data') if r['seed']==3000000))
