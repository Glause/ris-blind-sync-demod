"""
Regenerate locked test set using alpha_tv=4.3 (matching beta=4.3 from metadata).
"""
import sys
sys.path.insert(0, 'src')

import json
import time
from pathlib import Path
import numpy as np
from ris_blind_sync.config import SimulationConfig
from ris_blind_sync.simulation import generate_synthetic_case
from ris_blind_sync.solver.candidate_search import solve_joint
from ris_blind_sync.solver.core import best_phase_acc

def apply_random_phase_rotation(y, x, seed, snr_db):
    """Apply random phase rotation to signal only (not noise)."""
    rng = np.random.default_rng(seed + 99_999_999)
    phi = rng.uniform(-np.pi, np.pi)
    noise = generate_synthetic_case(SimulationConfig(seed=seed, snr_db=-300))['y']
    y_rotated = (y - noise) * np.exp(1j * phi) + noise
    return y_rotated

def run_single_case(seed, snr_db, gain_mode):
    """Run single test case with alpha_tv=4.3."""
    cfg = SimulationConfig(seed=seed, snr_db=snr_db)
    case = generate_synthetic_case(cfg)

    if gain_mode == 'positive_real':
        y = case['y']
    elif gain_mode == 'random_phase':
        y = apply_random_phase_rotation(case['y'], case['x'], seed, snr_db)
    else:
        raise ValueError(f"Unknown gain_mode: {gain_mode}")

    # Solve with alpha_tv=4.3
    t0 = time.perf_counter()
    result = solve_joint(y, case['x'], alpha_tv=4.3, verbose=False)
    t1 = time.perf_counter()

    acc, _ = best_phase_acc(result['m_est_hard'], case['m_true'])

    k0_0based = case['n_delay_true_1based'] - 1
    k_est = result['k_est']
    hit = (k_est == k0_0based)
    mae = abs(k_est - k0_0based)

    return {
        'seed': seed,
        'hit': hit,
        'mae': mae,
        'acc': acc / 100.0,
        'time_ms': (t1 - t0) * 1000,
    }

def run_campaign(snr_db, gain_mode, seed_start=1001000, n_samples=200):
    """Run full campaign with alpha_tv=4.3."""
    print(f"\n{'='*60}")
    print(f"Running campaign: SNR={snr_db} dB, gain_mode={gain_mode}")
    print(f"Configuration: alpha_tv=4.3 (beta=4.3 from metadata)")
    print(f"{'='*60}\n")

    records = []
    for i, seed in enumerate(range(seed_start, seed_start + n_samples)):
        rec = run_single_case(seed, snr_db, gain_mode)
        records.append(rec)

        if (i + 1) % 10 == 0:
            hit_rate = np.mean([r['hit'] for r in records])
            acc_mean = np.mean([r['acc'] for r in records])
            mae_mean = np.mean([r['mae'] for r in records])
            print(f"[{i+1:3d}/{n_samples}] "
                  f"hit={hit_rate*100:5.1f}%, "
                  f"acc={acc_mean*100:5.1f}%, "
                  f"mae={mae_mean:.2f}")

    hit_rate = np.mean([r['hit'] for r in records])
    acc_mean = np.mean([r['acc'] for r in records])
    mae_mean = np.mean([r['mae'] for r in records])
    time_mean = np.mean([r['time_ms'] for r in records])

    summary = {
        'gain_condition': gain_mode,
        'snr_db': snr_db,
        'beta': 4.3,
        'n_samples': n_samples,
        'hit_rate': hit_rate,
        'acc_mean': acc_mean,
        'mae_mean': mae_mean,
        'time_ms_mean': time_mean,
        'config': 'alpha_tv=4.3 (matches locked test metadata)',
    }

    print(f"\n{'='*60}")
    print(f"Final results:")
    print(f"  Hit rate: {hit_rate*100:.1f}%")
    print(f"  Accuracy: {acc_mean*100:.1f}%")
    print(f"  MAE: {mae_mean:.2f} samples")
    print(f"  Time: {time_mean:.1f} ms/sample")
    print(f"{'='*60}\n")

    return {'summary': summary, 'records': records}

def main():
    snr_db = -2
    output_dir = Path('results/layer2_locked_v4_alpha43')
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n{'='*60}")
    print(f"Regenerating locked test set with alpha_tv=4.3")
    print(f"Output directory: {output_dir}")
    print(f"{'='*60}")

    all_summaries = []

    for gain_mode in ['positive_real', 'random_phase']:
        result = run_campaign(snr_db, gain_mode)
        all_summaries.append(result['summary'])

        output_file = output_dir / f'layer2_{gain_mode}_snr{snr_db:+03d}.json'
        with open(output_file, 'w') as f:
            json.dump(result, f, indent=2)
        print(f"Saved: {output_file}")

    summary_file = output_dir / 'layer2_campaign_summary.json'
    with open(summary_file, 'w') as f:
        json.dump(all_summaries, f, indent=2)
    print(f"\nSaved summary: {summary_file}")

    print(f"\n{'='*60}")
    print("Campaign complete!")
    print(f"{'='*60}\n")

if __name__ == '__main__':
    main()
