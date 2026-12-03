"""Full-scale layer2 validation on dev seeds."""
import os, sys, time, numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'sandbox', 'dev'))
from common import *
from layer2 import layer2_rx, M

NS = int(os.environ.get('NS', '50'))
HOLDS = [(2e6, 10), (1e6, 20), (0.5e6, 40)]
SNRS = [-6, -4, -2, 0]
BETAS = [2.5, 3.0, 4.3, 6.0, 8.0]

print("=" * 100)
print(f"Layer-2 (Potts Viterbi) Full Validation | NS={NS} records per cell")
print("=" * 100)

for fmod, hold in HOLDS:
    print(f"\n--- Holding time {hold} samples (f_mod={fmod/1e6:.1f} MHz) ---")
    for snr in SNRS:
        print(f"  SNR {snr:+.0f} dB:", end=" ")
        results = {}
        for beta in BETAS:
            stats = []
            for s in range(NS):
                c = case(DEV_SEED0 + 10000 + s, snr, True, fmod)
                y, x, k0 = c['y'], c['x'], c['k0']
                t = time.perf_counter()
                k, m = layer2_rx(y, x, beta=beta, P=64, n_phase=4, rounds=4, H=2)
                dt = time.perf_counter() - t
                hit = (k == k0)
                mae = abs(k - k0)
                acc_val = acc(m, c['m_true'])
                stats.append((hit, mae, acc_val, dt))
            a = np.array(stats, float)
            results[beta] = {
                'hit': a[:, 0].mean(),
                'mae': a[:, 1].mean(),
                'acc': a[:, 2].mean(),
                'time': a[:, 3].mean() * 1e3,
            }
        # Find best beta by accuracy
        best_beta = max(results.keys(), key=lambda b: results[b]['acc'])
        r = results[best_beta]
        print(f"best β={best_beta:.1f}: hit {100*r['hit']:5.1f}% MAE {r['mae']:5.2f} acc {r['acc']:5.1f}% t {r['time']:4.0f}ms |", end="")
        # Show full range
        betas_sorted = sorted(results.keys())
        for b in betas_sorted:
            print(f" β={b:.1f} {100*results[b]['hit']:4.0f}% {results[b]['acc']:5.1f}%", end="")
        print()

print("\n" + "=" * 100)
print("Summary: β sensitivity (accuracy at each SNR and hold)")
print("=" * 100)
for fmod, hold in HOLDS:
    for snr in SNRS:
        stats_by_beta = {}
        for s in range(NS // 2):  # Quick re-sample to avoid re-running all
            c = case(DEV_SEED0 + 20000 + s, snr, True, fmod)
            y, x, k0 = c['y'], c['x'], c['k0']
            for beta in [3.0, 4.3, 6.0]:
                k, m = layer2_rx(y, x, beta=beta, P=64, n_phase=4, rounds=4)
                a = acc(m, c['m_true']) if k == k0 else 0
                stats_by_beta.setdefault(beta, []).append(a)
        print(f"hold {hold} snr {snr:+.0f}: ", end="")
        for b in [3.0, 4.3, 6.0]:
            if b in stats_by_beta:
                print(f"β={b:.1f} {np.mean(stats_by_beta[b]):5.1f}%", end=" | ")
        print()
