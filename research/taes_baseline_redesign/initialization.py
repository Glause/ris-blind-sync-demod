"""Shared, observation-only seeds. Never imports or calls Proposed."""
import numpy as np
from .objective import Q, quantize


def coarse_energy_delay(problem):
    energy = np.r_[0., np.cumsum(abs(problem.y)**2)]
    return int(np.argmax(energy[problem.M:]-energy[:-problem.M]))


def observed_sequence(problem, k):
    z = np.conj(problem.x)*problem.window(k)
    scale = float(np.max(abs(z)))
    phase = np.angle(np.sum((z/scale)**4))/4 if scale > 0 else 0.
    return quantize(z*np.exp(-1j*phase))


def window_starts(problem, k, count, rng):
    if not isinstance(count, int) or count < 1: raise ValueError('Positive initialization count required')
    yield observed_sequence(problem,k), 'observation_fourth_power_slicer'
    for i in range(1,count):
        yield Q[rng.integers(0,4,size=problem.M)], f'random_qpsk_start_{i}'
