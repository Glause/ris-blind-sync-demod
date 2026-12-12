"""Outer-search diagnostics. All fitting uses the same corrected prior as the pilot."""
import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from scipy.signal import resample_poly
from pilot import (OUT, DATA, Q, build_sliding_matrix, case, stci_coarse, fit, noise_var,
                   pulse_compress, read_iq, lfm_template, candidates, refine, acc)


def stress(task):
    seed, amplitude = task
    c = case(seed, 0, True)
    x = c['x']
    m = len(x)
    rng = np.random.default_rng(seed+100000)
    y = (rng.normal(size=12000) + 1j*rng.normal(size=12000))/np.sqrt(2)
    y[:len(c['y'])] = c['y']
    y[9000:9000+m] += amplitude*x*np.exp(.12j*np.arange(m))
    truth = c['k0']
    _, stat = stci_coarse(build_sliding_matrix(y, m), x, return_statistic=True)
    rank = np.argsort(stat)[::-1]
    # Reserve 4 disjoint peak neighborhoods, each with 16 lags.
    peaks = []
    for k in rank:
        if all(abs(k-j) >= m for j in peaks):
            peaks.append(k)
        if len(peaks) == 4:
            break
    diverse = np.concatenate([np.arange(np.clip(k-8, 0, len(stat)-16),
                                        np.clip(k-8, 0, len(stat)-16)+16) for k in peaks])
    sigma = np.sqrt(noise_var(y))
    z = y[truth:truth+m]*x.conj()/sigma
    _, true_cost = fit(z[None])
    results = {}
    for name, starts in [('top64', rank[:64]), ('diverse', diverse)]:
        seeds = candidates(y, x, 1, starts)
        cost, lag, state, trace = min((refine(y, x, 1, seed) for seed in seeds), key=lambda r:r[0])
        cumulative = np.r_[0., np.cumsum(abs(y)/sigma)]
        upper = (cumulative[m:]-cumulative[:-m])**2/m
        results[name] = dict(covered=bool(truth in starts), lag=lag,
                             accuracy=float(acc(Q[state], c['m_true'])), cost=cost,
                             discarded=int(np.sum(upper < -cost-1e-7)), count=len(upper))
    return dict(seed=seed, amplitude=amplitude, truth=truth, true_cost=float(true_cost[0]),
                rank=int(np.flatnonzero(rank == truth)[0]+1), results=results)


def measured_screen(record):
    path = next(next(DATA.rglob('WaveChoice_filewave_20251102_182613-*')).rglob(
        f"EchoData_{record['frame']}.mmap"))
    y, x = read_iq(path), lfm_template()
    m = len(x)
    cs = np.r_[0., np.cumsum(abs(y)**2)]
    energy = int(np.argmax(cs[m:]-cs[:-m]))
    raw = record['raw']
    lags = np.unique(np.r_[np.arange(max(0, min(raw,energy)-256),
                                     min(len(y)-m+1,max(raw,energy)+257),4), raw, energy])
    windows = np.stack([resample_poly(y[k:k+m]*x.conj(),1,60) for k in lags])
    sums = np.pad(np.cumsum(windows,axis=1), ((0,0),(1,0)))
    width = windows.shape[1]//50
    ranked = lags[np.argsort(np.sum(abs(sums[:,width:]-sums[:,:-width])**2,axis=1))[::-1]]
    starts = ranked[:8]
    seed = candidates(y,x,60,starts)[0]
    _, lag, states, trace = refine(y,x,60,seed)
    levels = pulse_compress(y,x)
    y[lag:lag+m] *= Q[np.repeat(states,60)].conj()
    after = pulse_compress(y,x)
    return dict(frame=record['frame'], proxy=record['proxy'], stci=starts.tolist(),
                rank_nearest=int(np.flatnonzero(abs(ranked-record['proxy'])<=.5)[0]+1)
                if np.any(abs(ranked-record['proxy'])<=.5) else None,
                initial=seed[0], lag=lag, trace=trace,
                gain_db=float(20*np.log10(after.max()/levels.max())))


if __name__ == '__main__':
    tasks = [(seed, a) for seed in range(6550200,6550208) for a in (0, .8, 1.5, 3)]
    with ProcessPoolExecutor(4) as pool:
        for name, worker, inputs in [('stress', stress, tasks),
                                     ('screen', measured_screen, list(map(json.loads,(OUT/'measured.jsonl').open())))]:
            with (OUT/f'{name}.jsonl').open('w') as out:
                for row in pool.map(worker, inputs):
                    print(json.dumps(row, allow_nan=False), file=out, flush=True)
