"""Rebuild the exploratory fixed-clock manuscript data and panels from the repo root.

export PYTHONPATH=.:src:sandbox/dev:reports/fusion_pilot:reports/pulse_peak_scan:reports/three_way_pilot:reports/delay_profile_pilot:research/potts_confirmation:reports/taes_manuscript_consolidation
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
g++ -O3 -std=c++17 reports/delay_profile_pilot/profile.cpp -o /tmp/ris_all_profiles
python reports/three_way_pilot/paper_data.py /tmp/ris_all_profiles
python reports/three_way_pilot/paper_figures.py
"""
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import sys

import numpy as np
from adaptive import gen_fs
from evidence import evidence
from methods import duration_scores
from pilot import (Q, TAES_FINAL_PRESET, acc, noise_var, pulse_compress, solve_joint,
                   shortlist, case)
from ris_blind_sync.solver.potts import fourth_power_init
from windows import solve

ROOT = Path(__file__).parent
SNRS = (-6,-4,-2,0,2,4,6)
LABELS = ('Clock','Potts','Markov','EXPP-I','STCI','MF')


def run(task):
    seed,snr,fs = task
    c = case(seed,snr,True) if fs == 4 else gen_fs(seed,snr,fs_factor=fs)
    x,y,t,m = c['x'],c['y'],int(c['k0']),c['m_true']
    starts = shortlist(y,x,1)
    z = y[starts[:,None]+np.arange(len(x))]*x.conj()/np.sqrt(noise_var(y))
    states,values,_ = solve(z,sys.argv[1])
    scores,period = duration_scores(z,states,values)
    winner = int(scores['clock'].argmax())
    row = dict(seed=seed,snr=snr,fs=fs,truth=t,covered=t in starts,
               period=int(period[winner]),clock=int(starts[winner]))
    if fs != 4:
        return row

    best = int(values.argmax())
    amplitude = abs(np.mean(z[best]*Q[states[best]].conj()))
    n = len(x)-1
    p = np.clip(np.count_nonzero(np.diff(states[best]))/n,.5/n,.75)
    markov = int(evidence(z,amplitude,p,8).argmax())
    estimates = [(int(starts[j]),Q[states[j]]) for j in (winner,best,markov)]
    expp = solve_joint(y,x,**TAES_FINAL_PRESET)
    estimates.append((int(expp['k_est']),expp['m_est_hard']))
    bare = pulse_compress(y,x)
    for k in (int(starts[0]),int(bare.argmax())):
        window = y[k:k+len(x)]*x.conj()
        estimates.append((k,Q[fourth_power_init(window[None])[0]]))
    reference = pulse_compress(y,x*m)[t]
    row['results'] = {}
    for label,(k,path) in zip(LABELS,estimates):
        curve = pulse_compress(y,x*path)
        row['results'][label] = dict(k=k,hit=k==t,mae=abs(k-t),acc=float(acc(path,m)),
                                     db=float(20*np.log10(curve[t]/reference)),peak=int(curve.argmax()))
    row.update(bare=dict(peak=int(bare.argmax()),db=float(20*np.log10(bare[t]/reference))),
               aligned=int(starts[scores['aligned'].argmax()]),
               renewal=int(starts[scores['renewal'].argmax()]))
    if seed == 3000000:
        row['states'] = [np.rint(np.angle(path)*2/np.pi).astype(int).tolist() for k,path in estimates]
    if snr < 0:
        for size in (4,16):
            trial,_ = duration_scores(z[:size],states[:size],values[:size])
            row[f'P{size}'] = int(starts[trial['clock'].argmax()])
    return row


if __name__ == '__main__':
    tasks = [(s,d,4) for s in range(6721000,6721016) for d in SNRS]
    tasks += [(s,d,f) for s in range(6721000,6721008) for d in SNRS[:3] for f in (2,6,8)]
    tasks.append((3000000,-4,4))
    with ProcessPoolExecutor(6) as pool:
        rows = list(pool.map(run,tasks))
    by_key = {(r['seed'],r['snr'],r['fs']):r for r in rows}
    for ref in map(json.loads,(ROOT/'results.jsonl').read_text().splitlines()):
        if ref['group']=='fixed':
            row = by_key[ref['seed'],ref['snr'],4]
            assert row['clock']==ref['results']['clock']['k']
            assert row['results']['Potts']['k']==ref['results']['potts']['k']
    (ROOT/'paper_data.jsonl').write_text(''.join(json.dumps(r,allow_nan=False)+'\n' for r in rows))
