"""Paired records and masked fits for the timing pilot."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys

import numpy as np
from pilot import Q, case, noise_var, shortlist
from windows import solve

HERE = Path(__file__).parent
CACHE = Path('/tmp/ris-three-way')
TASKS = [(group, seed, snr) for group in ('dev','fixed','irregular')
         for seed in (range(6550100,6550108) if group == 'dev' else range(6721000,6721016))
         for snr in (-6,-4,-2)]


def record(group, seed, snr):
    c = case(seed,snr,True)
    if group == 'irregular':
        rng = np.random.default_rng(np.random.SeedSequence([seed,33617]))
        offsets = rng.integers(-8,9,size=8)
        lengths = 20+rng.permutation(np.r_[offsets,-offsets])
        truth = np.repeat(c['m_true'][::20],lengths)
        phase = np.random.default_rng(seed+99_999_999).uniform(-np.pi,np.pi)
        gain = 10**(snr/20)*np.exp(1j*phase)
        c['y'][c['k0']:c['k0']+len(truth)] += gain*c['x']*(truth-c['m_true'])
        c['m_true'] = truth
    return c


def cache_path(task):
    return CACHE/('%s_%d_%d.npz' % task)


def predict(y, x, starts, binary, block):
    indices = starts[:,None]+np.arange(len(x))
    raw = y[indices]*x.conj()
    prediction = np.zeros_like(raw)
    for fold in range(4):
        holdout = indices//block % 4 == fold
        sigma = np.sqrt(noise_var(y[np.arange(len(y))//block % 4 != fold]))
        n = (~holdout).sum(axis=1)
        # Zero emission at omitted samples. Scaling gives |sum_train|^2/(n*sigma^2).
        z = np.where(holdout,0,raw)*np.sqrt(len(x)/n[:,None])/sigma
        states, _, _ = solve(z,binary)
        gain = np.sum(np.where(holdout,0,raw)*Q[states].conj(),axis=1)/n
        prediction[holdout] = (gain[:,None]*Q[states])[holdout]
    return np.sum(abs(raw)**2-abs(raw-prediction)**2,axis=1)


def prepare(task):
    c = record(*task)
    x, y = c['x'], c['y']
    starts = shortlist(y,x,1)
    z = y[starts[:,None]+np.arange(len(x))]*x.conj()/np.sqrt(noise_var(y))
    states, values, _ = solve(z,sys.argv[1])
    if task[0]=='dev':
        with np.load(HERE.parent/'pulse_peak_scan'/f'{task[1]}_{task[2]}.npz') as saved:
            np.testing.assert_allclose(saved['value'][starts],values,atol=1e-7)
    cv1 = predict(y,x,starts,sys.argv[1],1)
    cv4 = predict(y,x,starts,sys.argv[1],4)
    np.savez_compressed(cache_path(task),starts=starts,states=states,values=values,cv1=cv1,cv4=cv4)


if __name__ == '__main__':
    CACHE.mkdir(exist_ok=True)
    with ProcessPoolExecutor(8) as pool:
        for i,_ in enumerate(pool.map(prepare,TASKS),1):
            if i%12==0:
                print(i,flush=True)
