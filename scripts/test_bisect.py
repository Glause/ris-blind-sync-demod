#!/usr/bin/env python3
"""
Quick test for git bisect: test single seed and return exit code based on performance.
Exit 0 if good (accuracy > 90%), exit 1 if bad (accuracy < 85%).
"""
import sys
sys.path.insert(0, 'src')

import numpy as np
from ris_blind_sync.config import SimulationConfig
from ris_blind_sync.simulation import generate_synthetic_case
from ris_blind_sync.solver.candidate_search import solve_joint, TAES_FINAL_PRESET
from ris_blind_sync.solver.core import best_phase_acc

def apply_random_phase_rotation(y, seed, snr_db):
    """Apply random phase rotation to signal only."""
    rng = np.random.default_rng(seed + 99_999_999)
    phi = rng.uniform(-np.pi, np.pi)
    noise = generate_synthetic_case(SimulationConfig(seed=seed, snr_db=-300))['y']
    return (y - noise) * np.exp(1j * phi) + noise

# Test configuration
seed = 1001000
snr_db = -2

try:
    cfg = SimulationConfig(seed=seed, snr_db=snr_db)
    case = generate_synthetic_case(cfg)

    # Apply random phase rotation
    y = apply_random_phase_rotation(case['y'], seed, snr_db)

    # Solve
    result = solve_joint(y, case['x'], **TAES_FINAL_PRESET, verbose=False)
    acc, _ = best_phase_acc(result['m_est_hard'], case['m_true'])

    print(f"Seed {seed}: accuracy = {acc:.1f}%")

    # Exit code based on performance
    # Good: accuracy >= 90% (old result was 96.9%)
    # Bad: accuracy < 85%
    if acc >= 90:
        print("Status: GOOD (accuracy >= 90%)")
        sys.exit(0)
    elif acc < 85:
        print("Status: BAD (accuracy < 85%)")
        sys.exit(1)
    else:
        print("Status: UNKNOWN (85% <= accuracy < 90%)")
        sys.exit(125)  # git bisect skip

except Exception as e:
    print(f"Error: {e}")
    sys.exit(1)
