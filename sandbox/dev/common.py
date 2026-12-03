"""Shared helpers for development experiments (dev seeds only, never the locked test)."""
import sys, os
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', 'src'))
from ris_blind_sync.config import SimulationConfig
from ris_blind_sync.simulation import generate_synthetic_case
from ris_blind_sync.solver.core import (best_phase_acc, build_sliding_matrix, hard_quantize,
                                        ls_expp_i, m_sign_init, stci_coarse)
from ris_blind_sync.solver.candidate_search import solve_joint, TAES_FINAL_PRESET

Q = np.array([1, 1j, -1, -1j])
DEV_SEED0 = 5_550_000


def case(seed, snr, random_phase=False, fmod=1e6):
    c = generate_synthetic_case(SimulationConfig(seed=seed, snr_db=snr, f_modulation=fmod))
    if random_phase:
        rng = np.random.default_rng(seed + 99_999_999)
        phi = rng.uniform(-np.pi, np.pi)
        nz = _noise(seed, c['N'], fmod)
        c['y'] = (c['y'] - nz) * np.exp(1j * phi) + nz
    c['k0'] = c['n_delay_true_1based'] - 1
    return c


def _noise(seed, N, fmod=1e6):
    c = generate_synthetic_case(SimulationConfig(seed=seed, snr_db=-300, f_modulation=fmod))
    return c['y']


def J_full(y, x, k, m, alpha=6.0):
    M = len(x)
    t = x * m
    yk = y[k:k + M]
    c = np.vdot(t, yk)
    return 0.5 * np.vdot(y, y).real - 0.5 * abs(c) ** 2 / np.vdot(t, t).real \
        + 0.5 * alpha * np.sum(abs(np.diff(m)) ** 2)


def acc(m_hat, m_true):
    return best_phase_acc(m_hat, m_true)[0]
