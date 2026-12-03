"""Variant C: keep the paper's search + EXPP inner solver, swap only the ranking statistic.
Also: recall of k0 in STCI top-n (for a cheap pre-screen)."""
import os, time, numpy as np
from common import *
from recv import noise_var
import hmm
M = 320; NS = int(os.environ.get('NS', '40')); P = 0.75 / 20


def variant_c(y, x, A=3, H=8, K=8, out_mode='expp'):
    s2 = noise_var(y)
    Y = build_sliding_matrix(y, M); L = Y.shape[1]
    k = stci_coarse(Y, x); m = m_sign_init(Y[:, k], x)
    for _ in range(A):
        v = Y.conj().T @ (x * m)
        gate = np.abs(np.arange(L) - k) <= M // 2
        kr = int(np.argmax(np.where(gate, np.abs(v) ** 2, -np.inf)))
        cand = np.arange(max(0, kr - H), min(L - 1, kr + H) + 1)
        sel = cand[np.argsort(np.abs(v[cand]) ** 2)[::-1][:K]]
        Z = (Y[:, sel].T * np.conj(x)[None, :]) / np.sqrt(s2)
        G = np.empty(len(sel), complex); MS = []
        for b, kk in enumerate(sel):
            me, g = ls_expp_i(Y[:, kk], x, m_sign_init(Y[:, kk], x), 6., 2, 60)
            G[b] = g / np.sqrt(s2); MS.append(me)
        g2, ll, post = hmm.em_gain(Z, G, P, 2)
        b = int(np.argmax(ll))
        k = int(sel[b])
        m = MS[b] if out_mode == 'expp' else Q[np.argmax(post[b], 1)]
    return k, hard_quantize(m) if out_mode == 'expp' else m


if __name__ == '__main__':
    for snr in (-6, -4, -2):
        out = {}; rec = {64: 0, 128: 0, 256: 0}
        for s in range(NS):
            c = case(DEV_SEED0 + 500 + s, snr, True)
            y, x, k0 = c['y'], c['x'], c['k0']
            for mode in ('expp', 'mpm'):
                t = time.perf_counter(); k, m = variant_c(y, x, out_mode=mode)
                out.setdefault(mode, []).append((k == k0, acc(m, c['m_true']), time.perf_counter() - t))
            _, st = stci_coarse(build_sliding_matrix(y, M), x, return_statistic=True)
            r = int((st > st[k0]).sum())
            for n in rec: rec[n] += r < n
        print(f'snr {snr}: ' + ' | '.join(f'C[{n}] hit {100*np.mean([v[0] for v in V]):5.1f} acc {np.mean([v[1] for v in V]):5.1f} t {1e3*np.mean([v[2] for v in V]):.0f}ms' for n, V in out.items()),
              '| STCI recall', {n: f'{100*v/NS:.0f}%' for n, v in rec.items()}, flush=True)
