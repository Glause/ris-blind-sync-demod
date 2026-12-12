"""Paired development pilot. Run from the repository root with PYTHONPATH=src:sandbox/dev."""
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.signal import resample_poly
from common import case, acc
from adaptive import rx
from ris_blind_sync.solver.core import build_sliding_matrix, stci_coarse
from ris_blind_sync.solver.candidate_search import TAES_FINAL_PRESET, solve_joint
from ris_blind_sync.solver.potts import Q, n_jumps, data_cost, potts_viterbi
from ris_blind_sync.measurements.io import read_iq, noise_var
from ris_blind_sync.measurements.wideband import lfm_template, pulse_compress, receive

OUT = Path(__file__).parent
DATA = Path('/data/2T-1/实测')


def prior(states):
    n = states.shape[1] - 1
    jumps = n_jumps(states)
    p = np.clip(jumps / n, .5 / n, .75)
    return -(n - jumps)*np.log1p(-p) - jumps*np.log(p/3), np.log(3*(1-p)/p)


def score(z, states):
    return data_cost(z, states) + prior(states)[0]


def update(z, states):
    gain = np.mean(Q[states].conj()*z, axis=1)
    new, _ = potts_viterbi(z, gain, prior(states)[1])
    improvement = score(z, states) - score(z, new)
    assert improvement.min() >= -1e-6
    return np.where((improvement > 1e-9)[:, None], new, states)


def fit(z, states=None):
    if states is None:
        mag = np.sqrt(np.maximum(np.mean(abs(z)**2, axis=1)-1, .001))
        best = np.full(len(z), np.inf)
        states = np.zeros(z.shape, dtype=np.int8)
        for phase in np.arange(4)*np.pi/8:
            trial, _ = potts_viterbi(z, mag*np.exp(1j*phase), 4.)
            values = score(z, trial)
            states[values < best] = trial[values < best]
            best = np.minimum(values, best)
    for _ in range(8):
        new = update(z, states)
        if np.array_equal(states, new):
            break
        states = new
    return states, score(z, states)


def shortlist(y, x, d):
    if d == 1:
        _, stat = stci_coarse(build_sliding_matrix(y, len(x)), x, return_statistic=True)
        return np.argsort(stat)[::-1][:64]
    unit = y / np.maximum(abs(y), np.median(abs(y)))
    return np.argsort(pulse_compress(unit**4, x**4))[::-1][:8]


def candidates(y, x, d, starts):
    sigma = np.sqrt(noise_var(y if d == 1 else resample_poly(y[:30000], 1, d)))

    def windows(lags):
        return np.stack([resample_poly(y[k:k+len(x)]*x.conj(), 1, d)/sigma for k in lags])

    states, values = fit(windows(starts))
    best = np.argmin(values)
    center = starts[best]
    radius = 2 if d == 1 else 3
    near = np.arange(max(0, center-radius), min(len(y)-len(x)+1, center+radius+1))
    near = near[near != center]
    extra, costs = fit(windows(near), np.repeat(states[[best]], len(near), axis=0))
    seen = {}
    for k, state, cost in zip(np.r_[starts, near], np.vstack([states, extra]), np.r_[values, costs]):
        if k not in seen or cost < seen[k][0]:
            seen[k] = cost, state
    return [(int(k), seen[k][1]) for k in sorted(seen, key=lambda k: seen[k][0])[:4]]


def refine(y, x, d, initial):
    """Exact block sufficient statistics for equal-width piecewise-constant estimates."""
    sigma = np.sqrt(noise_var(y if d == 1 else y[:30000]))
    k, state = initial
    assert len(state)*d == len(x)

    def window(lag):
        z = y[lag:lag+len(x)] * x.conj()
        return z.reshape(1, -1, d).sum(axis=2)/(np.sqrt(d)*sigma)

    z = window(k)
    value = float(score(z, state[None])[0])
    trace = [[k, value]]
    for _ in range(8):
        new = update(z, state[None])[0]
        levels = pulse_compress(y, x*Q[np.repeat(new, d)])
        lag = int(levels.argmax())
        if levels[lag] <= levels[k]*(1 + 1e-12):
            lag = k
        z = window(lag)
        value = float(score(z, new[None])[0])
        assert value <= trace[-1][1] + 1e-6
        trace.append([lag, value])
        if k == lag and np.array_equal(new, state):
            break
        k, state = lag, new
    return value, k, state, trace


def evaluate(y, x, d, truth=None, proxy=None, starts=None):
    raw = pulse_compress(y, x)
    rows = {}
    if starts is None:
        t = perf_counter()
        starts = shortlist(y, x, d)
        screen = perf_counter()-t
    else:
        screen = 0.

    def save(name, k, m, seconds):
        corrected = y.copy()
        corrected[k:k+len(x)] *= np.repeat(m, d).conj()
        after = pulse_compress(corrected, x)
        row = dict(k=int(k), peak=int(after.argmax()), seconds=seconds,
                   outside=bool(k not in starts), gain_db=float(20*np.log10(after.max()/raw.max())),
                   old_db=float(20*np.log10(after[raw.argmax()]/raw.max())))
        if truth is not None:
            row.update(error=int(abs(k-truth['k0'])), accuracy=float(acc(m, truth['m_true'])),
                       peak_error=int(abs(after.argmax()-truth['k0'])))
        else:
            row.update(proxy_error=float(k-proxy))
        rows[name] = row

    t = perf_counter()
    if d == 1:
        result = solve_joint(y, x, **TAES_FINAL_PRESET)
        save('A0', result['k_est'], result['m_est_hard'], perf_counter()-t)
        t = perf_counter()
        lag, modulation = rx(y, x)
    else:
        _, _, _, estimates = receive(y, x, [8], d, 'phase-invariant')
        lag = estimates[8]['estimated_lag']
        modulation = Q[estimates[8]['decimated_states']]
    save('A1', lag, modulation, perf_counter()-t)
    t = perf_counter()
    seeds = candidates(y, x, d, starts)
    base = screen + perf_counter()-t
    save('A2', seeds[0][0], Q[seeds[0][1]], base)
    best = np.inf
    traces = []
    total = base
    for i, seed in enumerate(seeds):
        t = perf_counter()
        cost, k, state, trace = refine(y, x, d, seed)
        total += perf_counter()-t
        traces.append(trace)
        if cost < best:
            best, winner, path = cost, k, state
        if i == 0:
            save('A3', winner, Q[path], total)
    save('A4', winner, Q[path], total)
    return dict(rows=rows, traces=traces, starts=starts.tolist(), raw=int(raw.argmax()))


def synthetic(args):
    seed, snr = args
    c = case(seed, snr, True)
    return dict(seed=seed, snr=snr, truth=c['k0'], **evaluate(c['y'], c['x'], 1, c))


def measured(frame):
    filename = f'EchoData_{frame}.mmap'
    group = next(DATA.rglob('WaveChoice_filewave_20251102_182613-*'))
    control = next(DATA.glob('WaveChoice_filewave_20251102_143329-*'))
    x = lfm_template()
    y = read_iq(next(group.rglob(filename)))
    offset = json.loads(Path('archive/measured_results_20261211/envelope_registration.json').read_text())
    proxy = int(pulse_compress(read_iq(next(control.rglob(filename))), x).argmax()) + offset['offset_samples']
    return dict(frame=frame, proxy=proxy, **evaluate(y, x, 60, proxy=proxy))


if __name__ == '__main__':
    mode = sys.argv[1]
    if mode == 'sim':
        worker = synthetic
        tasks = [(seed, snr) for seed in range(6550100, 6550132) for snr in (-6, -4, -2)]
    elif mode == 'measured':
        worker, tasks = measured, range(2, 11)
    else:
        raise ValueError(mode)
    with ProcessPoolExecutor(6 if mode == 'sim' else 3) as pool, (OUT / f'{mode}.jsonl').open('w') as out:
        for record in pool.map(worker, tasks):
            print(json.dumps(record, allow_nan=False), file=out, flush=True)
