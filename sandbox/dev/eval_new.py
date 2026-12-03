import os, time, numpy as np
from common import *
from potts import *

M = 320
NS = int(os.environ.get('NS', '30'))
BETA = float(os.environ.get('BETA', '5'))
SNRS = [float(v) for v in os.environ.get('SNRS', '-4,-2,0').split(',')]


def noise_var(y):
    return np.median(np.abs(y) ** 2) / np.log(2)


def full_scan_potts(y, x, beta, rounds=3):
    s2 = noise_var(y)
    W = build_sliding_matrix(y, M).T * np.conj(x)[None, :] / np.sqrt(s2)  # (L, M)
    s = fourth_power_init(W)
    s, g = am_potts(W, s, beta, rounds)
    cost = profiled_cost(W, s, beta)
    k = int(np.argmin(cost))
    return k, Q[s[k]], cost


def proposed_potts(y, x, beta, A=3, H=8, K=8):
    """Same candidate-search framework; inner = EXPP warm start -> exact Potts AM polish."""
    s2 = noise_var(y)
    Y = build_sliding_matrix(y, M)
    L = Y.shape[1]
    k = stci_coarse(Y, x)
    m = m_sign_init(Y[:, k], x)
    for _ in range(A):
        v = Y.conj().T @ (x * m)
        gate = np.abs(np.arange(L) - k) <= M // 2
        kr = int(np.argmax(np.where(gate, np.abs(v) ** 2, -np.inf)))
        cand = np.arange(max(0, kr - H), min(L - 1, kr + H) + 1)
        sel = cand[np.argsort(np.abs(v[cand]) ** 2)[::-1][:K]]
        Z = (Y[:, sel].T * np.conj(x)[None, :]) / np.sqrt(s2)
        S0 = np.empty(Z.shape, np.int8)
        for b, kk in enumerate(sel):
            me, _ = ls_expp_i(Y[:, kk], x, m_sign_init(Y[:, kk], x), 6., 2, 60)
            S0[b] = np.argmin(np.abs(hard_quantize(me)[:, None] - Q[None, :]), axis=1)
        S, g = am_potts(Z, S0, beta)
        cost = profiled_cost(Z, S, beta)
        b = int(np.argmin(cost))
        k, m = int(sel[b]), Q[S[b]]
    return k, m


out = {}
for snr in SNRS:
    for s in range(NS):
        c = case(DEV_SEED0 + s, snr, random_phase=True)
        y, x, m0, k0 = c['y'], c['x'], c['m_true'], c['k0']
        t = time.perf_counter(); r = solve_joint(y, x, **TAES_FINAL_PRESET); t0 = time.perf_counter() - t
        t = time.perf_counter(); k1, m1 = proposed_potts(y, x, BETA); t1 = time.perf_counter() - t
        t = time.perf_counter(); k2, m2, _ = full_scan_potts(y, x, BETA); t2 = time.perf_counter() - t
        for name, kk, mm, tt in (('paper', r['k_est'], r['m_est_hard'], t0),
                                 ('search+PottsDP', k1, m1, t1), ('fullscan PottsDP', k2, m2, t2)):
            out.setdefault((snr, name), []).append((kk == k0, abs(kk - k0), acc(mm, m0), tt))
    for name in ('paper', 'search+PottsDP', 'fullscan PottsDP'):
        a = np.array(out[(snr, name)], float)
        print(f'SNR {snr:+.0f} {name:18s} hit {100*a[:,0].mean():5.1f} MAE {a[:,1].mean():6.2f} acc {a[:,2].mean():6.2f} t {a[:,3].mean()*1e3:7.1f} ms', flush=True)
