"""Frozen paired timing evaluation. Run from the repository root."""
import hashlib
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from paper_data import run, SNRS, LABELS
from controls import evaluate_control
from prepare import record
from methods import duration_scores
from pilot import noise_var, shortlist
from windows import solve

HERE = Path(__file__).parent
FIRST = 8410000
ASYNC = 8420000
SEEDS = 200
PAIRED = 64
SWEEP = 32
PERIODS = (13,20,31)
LOW = SNRS[:3]


def tasks():
    for seed in range(FIRST,FIRST+SEEDS):
        for snr in SNRS:
            yield 'main',seed,snr,4
    for seed in range(ASYNC,ASYNC+PAIRED):
        for period in PERIODS:
            for snr in LOW:
                yield 'async',seed,snr,period
    for seed in range(FIRST,FIRST+PAIRED):
        for snr in LOW:
            yield 'irregular',seed,snr,4
    for seed in range(FIRST,FIRST+SWEEP):
        for fs in (2,6,8):
            for snr in LOW:
                yield 'rate',seed,snr,fs


def worker(task):
    block,seed,snr,setting = task
    if block in ('main','rate'):
        result = run((seed,snr,setting))
    elif block=='async':
        result = evaluate_control((setting,seed,snr))
    else:
        c = record('irregular',seed,snr)
        x,y = c['x'],c['y']
        starts = shortlist(y,x,1)
        z = y[starts[:,None]+np.arange(len(x))]*x.conj()/np.sqrt(noise_var(y))
        states,values,_ = solve(z,sys.argv[1])
        scores,_ = duration_scores(z,states,values)
        scores['potts'] = values
        result = dict(seed=seed,snr=snr,truth=c['k0'],covered=c['k0'] in starts,
                      results={name:dict(k=int(starts[v.argmax()]),hit=bool(starts[v.argmax()]==c['k0']))
                               for name,v in scores.items()})
    return dict(task=task,**result)


def fingerprint():
    paths = ['reports/three_way_pilot/'+name+'.py' for name in ('paper_data','controls','prepare','methods')]
    paths += ['reports/pulse_peak_scan/windows.py','reports/delay_profile_pilot/profile.cpp',
              'reports/delay_profile_pilot/evidence.py','reports/fusion_pilot/pilot.py',
              'sandbox/dev/adaptive.py','sandbox/dev/common.py','src/ris_blind_sync/simulation.py',
              'src/ris_blind_sync/config.py','src/ris_blind_sync/measurements/io.py',
              'src/ris_blind_sync/measurements/wideband.py','reports/clock_confirmation/campaign_clock.py']
    paths += [str(p) for p in sorted(Path('src/ris_blind_sync/solver').glob('*.py'))]
    return {p:hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in paths}


if __name__ == '__main__':
    plan = dict(primary='Clock minus Potts exact-delay hit, equal weight over 7 SNRs per main seed',
                uncertainty='Paired percentile bootstrap, 10000 whole-seed resamples, RNG 20261214, 95% pointwise',
                secondary='MAE, rotated accuracy, compression, subgroup comparisons and sensitivity',
                exclusions='None. All SNRs and all generated records retained.',
                settings='P=64, periods 8..48, 8 phases, tolerance 1e-6, random-phase gain',
                methods=LABELS,source_sha256=fingerprint(),tasks=list(tasks()))
    lock = HERE/'protocol.json'
    content = json.dumps(plan,indent=1)+'\n'
    if not lock.exists():
        with lock.open('x') as f:
            f.write(content)
    if lock.read_text()!=content:
        raise RuntimeError('Protocol or implementation mismatch')
    output = HERE/'records.jsonl'
    done = set()
    if output.exists():
        for row in map(json.loads,output.read_text().splitlines()):
            key = tuple(row['task'])
            if key in done:
                raise ValueError(key)
            done.add(key)
    todo = [t for t in tasks() if t not in done]
    with ProcessPoolExecutor(int(sys.argv[2])) as pool, output.open('a') as stream:
        for i,result in enumerate(pool.map(worker,todo),len(done)+1):
            print(json.dumps(result,allow_nan=False),file=stream,flush=True)
            if i%100==0:
                print(i,flush=True)
