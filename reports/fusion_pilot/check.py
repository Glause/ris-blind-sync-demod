"""Exhaustive small-window and saved-record checks for the pilot."""
import json
from itertools import product
from pathlib import Path

import numpy as np
from pilot import OUT, Q, prior, score, update, case, noise_var, fit, potts_viterbi


def read(name, n):
    rows = list(map(json.loads, (OUT/f'{name}.jsonl').open()))
    assert len(rows) == n
    return rows


def small():
    rng = np.random.default_rng(6550300)
    for m in range(2, 9):
        paths = np.array(list(product(range(4), repeat=m)))
        penalty, _ = prior(paths)
        jumps = np.sum(paths[:,1:] != paths[:,:-1], axis=1)
        p = np.clip(jumps/(m-1), .5/(m-1), .75)
        np.testing.assert_allclose(penalty, -np.log((1-p)**(m-1-jumps)*(p/3)**jumps))
        for _ in range(4):
            z = rng.normal(size=(1,m))+1j*rng.normal(size=(1,m))
            g = np.array([.7+.3j])
            beta = rng.uniform(0, 4)
            _, value = potts_viterbi(z,g,beta)
            direct = np.sum(abs(z-g[0]*Q[paths])**2,axis=1)+beta*jumps
            np.testing.assert_allclose(value[0],direct.min())
            costs = score(z, paths)
            assert costs.min() >= -(abs(z).sum()**2/m)-1e-9
            initial = paths[rng.integers(len(paths),size=1)]
            assert score(z,update(z,initial))[0] <= score(z,initial)[0]+1e-9


def audit():
    sim, measured = read('sim',96), read('measured',9)
    assert len({(r['seed'],r['snr']) for r in sim}) == 96
    assert [r['frame'] for r in measured] == list(range(2,11))
    for r in sim+measured:
        for t in r['traces']:
            assert max(np.diff([v for _,v in t])) <= 1e-6
        assert r['rows']['A3']['k'] == r['traces'][0][-1][0]
        assert r['rows']['A4']['k'] == min(r['traces'],key=lambda t:t[-1][1])[-1][0]
    archive = Path('archive/measured_results_20261211/phase_invariant_candidate_budgets.jsonl')
    old = {r['frame']:r for r in map(json.loads,archive.open()) if r['budget']==8}
    for r in measured:
        row = old[f"EchoData_{r['frame']}.mmap"]
        assert row['estimated_lag'] == r['rows']['A1']['k']
        np.testing.assert_allclose(row['after_peak_vs_raw_peak_db'], r['rows']['A1']['gain_db'])
    screen = read('screen',9)
    print('STCI ranks, lags, mean gain', [r['rank_nearest'] for r in screen],
          [r['lag'] for r in screen], np.mean([r['gain_db'] for r in screen]))
    for snr in (-6,-4,-2):
        misses = [r for r in sim if r['snr']==snr and r['rows']['A4']['error']]
        favored = 0
        for r in misses:
            c = case(r['seed'],snr,True)
            k = c['k0']
            z = c['y'][k:k+len(c['x'])]*c['x'].conj()/np.sqrt(noise_var(c['y']))
            _, cost = fit(z[None])
            favored += int(min(t[-1][1] for t in r['traces']) < cost[0]-1e-7)
        print('SNR, misses, lower cost than true-window fit',snr,len(misses),favored)
    for amplitude in (0,.8,1.5,3):
        rows = [r for r in read('stress',32) if r['amplitude']==amplitude]
        excluded = 0
        for r in rows:
            c = case(r['seed'],0,True)
            x = c['x']
            rng = np.random.default_rng(r['seed']+100000)
            y = (rng.normal(size=12000)+1j*rng.normal(size=12000))/np.sqrt(2)
            y[:len(c['y'])] = c['y']
            y[9000:9000+len(x)] += amplitude*x*np.exp(.12j*np.arange(len(x)))
            k = r['truth']
            upper = abs(y[k:k+len(x)]).sum()**2/(len(x)*noise_var(y))
            excluded += int(upper < -r['results']['diverse']['cost']-1e-6)
        print('amplitude, true lag provably suboptimal',amplitude,excluded)


if __name__ == '__main__':
    small()
    audit()
