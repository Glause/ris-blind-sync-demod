"""Numerical A2 optimum for every valid delay, without a cross-window cutoff."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import subprocess
import sys

import numpy as np
from pilot import case, noise_var, build_sliding_matrix, score
from ris_blind_sync.solver.potts import potts_viterbi

TASKS = [(seed, snr) for seed in range(6550100, 6550108) for snr in (-6, -4, -2)]
CACHE = Path('/tmp/ris-peak-cache')


def solve(z, binary):
    lines = [f'{len(row)} -1e20 1e-6 ' + ' '.join(f'{v.real} {v.imag}' for v in row) for row in z]
    output = subprocess.run([binary, '--parameters'], input='\n'.join(lines)+'\n',
                            text=True, check=True, capture_output=True)
    lo, hi, _, a, b, beta = np.loadtxt(output.stdout.splitlines(), ndmin=2).T
    states, _ = potts_viterbi(z, a+1j*b, beta)
    value = -score(z,states)
    assert len(lo) == len(z) and np.all(hi-lo <= 1.00001e-6)
    assert np.all(value >= lo-1e-8) and np.all(value <= hi+1e-8)
    return states, value, hi


def inputs(seed, snr):
    c = case(seed,snr,True)
    y, x = c['y'], c['x']
    z = build_sliding_matrix(y,len(x)).T*x.conj()/np.sqrt(noise_var(y))
    return c, z


def run(task):
    _, z = inputs(*task)
    states, value, hi = solve(z,sys.argv[1])
    np.savez_compressed(CACHE/f'{task[0]}_{task[1]}.npz', states=states, value=value, hi=hi)
    return task, float(np.max(hi-value))


if __name__ == '__main__':
    CACHE.mkdir(exist_ok=True)
    with ProcessPoolExecutor(8) as pool:
        for result in pool.map(run,TASKS):
            print(result,flush=True)
