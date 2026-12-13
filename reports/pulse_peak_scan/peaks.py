"""All template / all valid lag compression, plus an unpenalized QPSK control."""
from itertools import product
import json
from pathlib import Path
import sys

import numpy as np
from windows import TASKS, CACHE, inputs, solve
from pilot import Q, score, noise_var, build_sliding_matrix, pulse_compress

OUT = Path(__file__).parent


def pure_ls(z):
    # Sweep the projection angle over one QPSK quadrant. Each phasor rotates once.
    initial = np.floor((np.angle(z)+np.pi/4)/(np.pi/2)).astype(int) % 4
    terms = z*Q[initial].conj()
    order = np.argsort(np.angle(terms), axis=1)
    increments = (1j-1)*np.take_along_axis(terms,order,axis=1)
    sums = terms.sum(axis=1,keepdims=True) + np.cumsum(increments,axis=1)
    # The last prefix is a global rotation of the starting sequence.
    count = abs(sums).argmax(axis=1)+1
    return ((initial-(order.argsort(axis=1)<count[:,None])) % 4).astype(np.int8)


def check():
    rng = np.random.default_rng(6567000)
    for m in range(2,9):
        paths = np.array(list(product(range(4),repeat=m)))
        z = rng.normal(size=(5,m))+1j*rng.normal(size=(5,m))
        z = np.vstack([z,np.ones(m),np.zeros(m),1j**np.arange(m)])
        states, values, hi = solve(z,sys.argv[1])
        ls = pure_ls(z)
        for i, row in enumerate(z):
            exact = -score(row[None],paths).min()
            assert values[i]-1e-8 <= exact <= hi[i]+1e-8
            np.testing.assert_allclose(abs(np.vdot(Q[ls[i]],row)),abs(Q[paths].conj()@row).max(),
                                       atol=1e-9)


def compress(c, states):
    y, x = c['y'], c['x']
    windows = build_sliding_matrix(y,len(x))
    templates = x*Q[states]
    n = len(states)
    peak = np.empty(n)
    lag = np.empty(n,dtype=int)
    own = np.empty(n)
    at_truth = np.empty(n)
    for start in range(0,n,192):
        block = slice(start,min(n,start+192))
        response = np.abs(templates[block].conj() @ windows)
        peak[block] = response.max(axis=1)
        lag[block] = response.argmax(axis=1)
        own[block] = response[:,start:].diagonal()
        at_truth[block] = response[:,c['k0']]
    for k in (0,c['k0'],int(peak.argmax()),n-1):
        reference = pulse_compress(y,templates[k])
        np.testing.assert_allclose([peak[k],own[k]],[reference.max(),reference[k]],atol=1e-8)
    return dict(peak=peak,lag=lag,own=own,at_truth=at_truth)


def analyze(seed,snr):
    c, z = inputs(seed,snr)
    t = c['k0']
    x, y = c['x'], c['y']
    with np.load(CACHE/f'{seed}_{snr}.npz') as cache:
        states, value, upper = (cache[key] for key in ('states','value','hi'))
    np.testing.assert_allclose(-score(z,states),value)
    oracle = pulse_compress(y,x*c['m_true'])
    result = dict(seed=seed,snr=snr,truth=t,oracle=int(oracle.argmax()),
                  oracle_peak=float(oracle.max()),max_gap=float(max(upper-value)))
    arrays = dict(truth=t,oracle=oracle,value=value,upper=upper)
    for label, paths in [('potts',states),('ls',pure_ls(z))]:
        curves = compress(c,paths)
        peak, lag, own = curves['peak'], curves['lag'], curves['own']
        np.testing.assert_allclose(own,abs(np.sum(Q[paths].conj()*z,axis=1))*np.sqrt(noise_var(y)))
        if label=='ls':
            np.testing.assert_allclose(peak.max(),own.max(),atol=1e-8)
        jumps = np.count_nonzero(np.diff(paths,axis=1),axis=1)
        arrays.update({label+'_'+key:v for key,v in curves.items()})
        arrays[label+'_jumps'] = jumps
        arrays[label+'_states'] = paths
        winner = int(peak.argmax())
        best = int(value.argmax())
        result[label] = dict(winner=winner, peak_lag=int(lag[winner]), own_winner=int(own.argmax()),
                             true_peak_lag=int(lag[t]), rank=int(1+np.sum(peak>peak[t]+1e-8)),
                             own_rank=int(1+np.sum(own>own[t]+1e-8)),
                             self_peaks=int(np.sum(lag==np.arange(len(lag)))),
                             true_peak=float(peak[t]),max_peak=float(peak.max()),
                             delta_db=float(20*np.log10(peak[t]/peak.max())),
                             jumps_true=int(jumps[t]), jumps_winner=int(jumps[winner]))
        if label=='potts':
            result['regularized'] = best
            result['separation'] = float(value[best]-np.delete(upper,best).max())
            assert result['separation']>0
    np.savez_compressed(OUT/f'{seed}_{snr}.npz',**arrays)
    return result


if __name__ == '__main__':
    check()
    with (OUT/'results.jsonl').open('w') as out:
        for task in TASKS:
            print(json.dumps(analyze(*task),allow_nan=False),file=out,flush=True)
