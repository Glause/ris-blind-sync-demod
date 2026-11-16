"""Algebraic correctness checks only, independent of all TAES record archives.

This verifies a proposed generic baseline subproblem; no receiver is replaced,
no physical records are generated, and no benchmark performance is measured.
"""
from itertools import product
import json
from pathlib import Path
import numpy as np

Q = np.array([1, 1j, -1, -1j], dtype=np.complex128)


def objective(z, x, g, m, alpha):
    return .5*np.sum(abs(z-g*x*m)**2) + .5*alpha*np.sum(abs(np.diff(m))**2)


def fixed_gain_dp(z, x, g, alpha):
    """Exact four-state chain minimization for fixed window and fixed gain."""
    emission = .5*abs(z[:, None]-g*x[:, None]*Q[None, :])**2
    transition = .5*alpha*abs(Q[:, None]-Q[None, :])**2
    previous = emission[0].copy()
    back = np.zeros((len(z), 4), dtype=np.int8)
    for i in range(1, len(z)):
        cost = previous[:, None] + transition
        back[i] = np.argmin(cost, axis=0)
        previous = emission[i] + np.min(cost, axis=0)
    indices = np.zeros(len(z), dtype=np.int8)
    indices[-1] = np.argmin(previous)
    for i in range(len(z)-1, 0, -1):
        indices[i-1] = back[i, indices[i]]
    return Q[indices], float(previous.min())


def main():
    rng = np.random.default_rng(20261116)
    tested = 0
    maximum_gap = 0.
    for length in range(1, 8):
        sequences = Q[np.array(list(product(range(4), repeat=length)))]
        for alpha in [0., .5, 6.]:
            for gain in [0j, .7+.4j, -1j]:
                z = rng.normal(size=length)+1j*rng.normal(size=length)
                x = (.5+rng.random(length))*np.exp(1j*rng.normal(size=length))
                m, value = fixed_gain_dp(z, x, gain, alpha)
                brute = .5*np.sum(abs(z-gain*x*sequences)**2, axis=1)
                brute += .5*alpha*np.sum(abs(np.diff(sequences, axis=1))**2, axis=1)
                gap = max(abs(value-float(brute.min())), abs(value-float(objective(z,x,gain,m,alpha))))
                assert gap < 1e-10, (length, alpha, gain, gap)
                maximum_gap = max(maximum_gap, gap)
                tested += 1

    # Exact gain updates and exact conditional DP updates must not increase J.
    length = 64
    z = rng.normal(size=length)+1j*rng.normal(size=length)
    x = np.exp(1j*rng.normal(size=length))
    m = Q[rng.integers(0, 4, size=length)]
    g = .7+.4j
    trajectory = [float(objective(z,x,g,m,6.))]
    for _ in range(12):
        t = x*m
        g = np.vdot(t,z)/np.vdot(t,t).real
        trajectory.append(float(objective(z,x,g,m,6.)))
        m, _ = fixed_gain_dp(z,x,g,6.)
        trajectory.append(float(objective(z,x,g,m,6.)))
    assert np.max(np.diff(trajectory)) < 1e-10

    # For the joint profiled problem only, global QPSK rotation is a symmetry.
    length = 6
    z = rng.normal(size=length)+1j*rng.normal(size=length)
    x = np.exp(1j*rng.normal(size=length))
    sequences = Q[np.array(list(product(range(4), repeat=length)))]
    correlation = np.sum(np.conj(x*sequences)*z, axis=1)
    values = .5*np.vdot(z,z).real - abs(correlation)**2/(2*length)
    values += 3*np.sum(abs(np.diff(sequences,axis=1))**2,axis=1)
    symmetry_gap = abs(float(values.min())-float(values[sequences[:,0]==1].min()))
    assert symmetry_gap < 1e-10
    result = dict(scope="algebraic toy correctness, not a TAES benchmark",
                  fixed_gain_cases=tested, max_DP_vs_exhaustive_objective_gap=maximum_gap,
                  tested_lengths=list(range(1,8)), tested_alpha=[0.,.5,6.],
                  AM_objective_nonincreasing=True, AM_objective_trajectory=trajectory,
                  profiled_QPSK_symmetry_gap=symmetry_gap,
                  fixed_gain_optimality_does_not_imply_joint_global_optimality=True,
                  original_simulation_data_or_default_solver_modified=False)
    Path(__file__).with_name('dp_correctness.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))


if __name__ == '__main__':
    main()
