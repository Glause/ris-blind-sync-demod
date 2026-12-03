"""Fast pipeline: STCI pre-screen -> phase-grid marginal-likelihood screen -> EM -> MPM."""
import os, time, numpy as np
from common import *
from recv import noise_var
import hmm
M = 320


def fast_rx(y, x, p=0.75 / 20, P=64, T=8, em=4, n_phase=4):
    Y = build_sliding_matrix(y, M)
    _, st = stci_coarse(Y, x, return_statistic=True)
    pre = np.argsort(st)[::-1][:P]
    Z = Y[:, pre].T * np.conj(x)[None, :] / np.sqrt(noise_var(y))
    ll, g = hmm.screen_phase_grid(Z, p, n_phase)
    top = np.argsort(ll)[::-1][:T]
    g2, ll2, post = hmm.em_gain(Z[top], g[top], p, em)
    b = int(np.argmax(ll2))
    return int(pre[top[b]]), Q[np.argmax(post[b], 1)]


if __name__ == '__main__':
    NS = int(os.environ.get('NS', '40'))
    for snr in [float(v) for v in os.environ.get('SNRS', '-6,-4,-2,0').split(',')]:
        out = {}
        for s in range(NS):
            c = case(DEV_SEED0 + 1000 + s, snr, True)
            y, x, k0 = c['y'], c['x'], c['k0']
            t = time.perf_counter(); k, m = fast_rx(y, x); dt = time.perf_counter() - t
            out.setdefault('fast-HMM', []).append((k == k0, abs(k - k0), acc(m, c['m_true']), dt))
            if os.environ.get('PAPER'):
                t = time.perf_counter(); r = solve_joint(y, x, **TAES_FINAL_PRESET); dt = time.perf_counter() - t
                out.setdefault('paper', []).append((r['k_est'] == k0, abs(r['k_est'] - k0), acc(r['m_est_hard'], c['m_true']), dt))
        print(f'snr {snr:+.0f}: ' + ' | '.join(
            f'{n} hit {100*np.mean([v[0] for v in V]):5.1f} MAE {np.mean([v[1] for v in V]):5.2f} acc {np.mean([v[2] for v in V]):5.1f} t {1e3*np.mean([v[3] for v in V]):.0f}ms'
            for n, V in out.items()), flush=True)
