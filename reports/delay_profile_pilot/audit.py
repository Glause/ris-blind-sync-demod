"""Check the numerical profile against enumeration and the previous pilot."""
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path
import json
import subprocess
import sys
from time import perf_counter

import numpy as np
from pilot import case, noise_var, score, fit, OUT

HERE = Path(__file__).parent
TOL = 1e-5


def profiles(windows, cutoff=-1e20):
    lines = []
    for z in windows:
        values = ' '.join(f'{v.real} {v.imag}' for v in z)
        lines.append(f'{len(z)} {cutoff} {TOL} {values}')
    result = subprocess.run([sys.argv[1]], input='\n'.join(lines)+'\n',
                            capture_output=True, text=True, check=True)
    return np.asarray([line.split() for line in result.stdout.splitlines()], float)


def validate():
    rng = np.random.default_rng(6590200)
    for m in range(2,9):
        paths = np.array(list(product(range(4), repeat=m)))
        windows = [np.zeros(m,complex),np.ones(m,complex),1j**np.arange(m)]
        windows.extend(rng.normal(size=m)+1j*rng.normal(size=m) for _ in range(5))
        for z, (lo,hi,_) in zip(windows,profiles(windows),strict=True):
            exact = -score(z[None], paths).min()
            assert lo-1e-9 <= exact <= hi+1e-9 and hi-lo <= TOL
    print('56 exhaustive comparisons passed', flush=True)


def audit(task):
    r, full = task
    c = case(r['seed'], r['snr'], True)
    x, y = c['x'], c['y']
    m = len(x)
    y = y/np.sqrt(noise_var(y))
    k = r['rows']['A4']['k']
    true = c['k0']
    assert true == r['truth']
    def window(lag):
        return y[lag:lag+m]*x.conj()

    start = perf_counter()
    bounds = profiles([window(true),window(k)])
    low, high = bounds[:,:2].T
    approx = -min(t[-1][1] for t in r['traces'])
    _, true_cost = fit(window(true)[None])
    assert max(high-low) <= TOL
    assert high[0]+1e-8 >= -true_cost[0] and high[1]+1e-8 >= approx
    row = dict(seed=r['seed'],snr=r['snr'],truth=true,chosen=k,approx=approx,
               true_fit=float(-true_cost[0]),true_bounds=bounds[0].tolist(),
               chosen_bounds=bounds[1].tolist())
    if full:
        # Initial incumbent is a feasible score, independent of supplied truth.
        cutoff = max(approx,low[1])-1e-8
        all_bounds = np.vstack([profiles([window(i) for i in range(j,min(j+128,len(y)-m+1))],cutoff)
                                for j in range(0,len(y)-m+1,128)])
        winner = int(all_bounds[:,0].argmax())
        rivals = np.delete(all_bounds[:,1],winner)
        row.update(winner=winner, gap=float(all_bounds[winner,0]-rivals.max()),
                   top64=winner in r['starts'], upper=float(all_bounds[:,1].max()),
                   lower=float(all_bounds[winner,0]), calls=int(all_bounds[:,2].sum()),
                   count=len(all_bounds), survivors=int(np.sum(all_bounds[:,1]>=cutoff)))
    row['seconds'] = perf_counter()-start
    return row


if __name__ == '__main__':
    validate()
    records = list(map(json.loads,(OUT/'sim.jsonl').read_text().splitlines()))
    full = sys.argv[2] == 'full'
    if full:
        records = records[:3]
    with ProcessPoolExecutor(3) as pool:
        results = list(pool.map(audit,[(r,full) for r in records]))
    path = HERE / ('full.jsonl' if full else 'paired.jsonl')
    path.write_text(''.join(json.dumps(row)+'\n' for row in results))
