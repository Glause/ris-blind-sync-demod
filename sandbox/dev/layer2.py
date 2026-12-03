"""Layer-2 receiver: same joint optimization model, Potts (jump-count) regularizer.

    J_beta(k, m) = ||y||^2/s2 - |m^H X^H y_k|^2 / (M s2) + beta * #jumps(m)

Pipeline: STCI pre-screen (top P windows) -> per window, gain-phase grid
initialization + block-coordinate descent (exact LS gain <-> exact Potts Viterbi)
-> rank by J_beta -> local +-H re-check around the winner -> hard output.
"""
import os, time, numpy as np
from common import *
from recv import noise_var
from potts import potts_viterbi, n_jumps, profiled_cost

M = 320


def bcd(Z, S, beta, rounds):
    """Exact LS gain <-> exact Viterbi. Returns states, cost; cost is nonincreasing per round."""
    Mz = Z.shape[1]
    for _ in range(rounds):
        g = np.sum(np.conj(Q[S]) * Z, axis=1) / Mz
        S_new, _ = potts_viterbi(Z, g, beta)
        if np.array_equal(S_new, S):
            break
        S = S_new
    return S, profiled_cost(Z, S, beta)


def init_states(Z, beta, n_phase):
    """Gain-phase grid: for each phase hypothesis run one Viterbi pass with moment magnitude."""
    mag = np.sqrt(np.maximum(np.mean(np.abs(Z) ** 2, axis=1) - 1.0, 1e-3))
    bestS, bestc = None, np.full(Z.shape[0], np.inf)
    for t in range(n_phase):
        g = mag * np.exp(1j * (np.pi / 2) * (t / n_phase))
        S, _ = potts_viterbi(Z, g, beta)
        c = profiled_cost(Z, S, beta)
        if bestS is None:
            bestS = S.copy()
        upd = c < bestc
        bestS[upd] = S[upd]; bestc[upd] = c[upd]
    return bestS


def init_expp(Y, x, idx, s2):
    S = np.empty((len(idx), M), np.int8)
    for b, k in enumerate(idx):
        me, _ = ls_expp_i(Y[:, k], x, m_sign_init(Y[:, k], x), 6., 2, 60)
        S[b] = np.argmin(np.abs(hard_quantize(me)[:, None] - Q[None, :]), axis=1)
    return S


def layer2_rx(y, x, beta=4.3, P=64, n_phase=4, rounds=4, H=2, init='grid'):
    s2 = noise_var(y)
    Y = build_sliding_matrix(y, M)
    L = Y.shape[1]
    _, st = stci_coarse(Y, x, return_statistic=True)
    pre = np.argsort(st)[::-1][:P]
    # local +-H around each pre-screened window is already covered when P is large;
    # final re-check below handles the winner's neighbours explicitly
    Z = Y[:, pre].T * np.conj(x)[None, :] / np.sqrt(s2)
    S0 = init_states(Z, beta, n_phase) if init == 'grid' else init_expp(Y, x, pre, s2)
    S, c = bcd(Z, S0, beta, rounds)
    b = int(np.argmin(c)); k, s_best, c_best = int(pre[b]), S[b], c[b]
    # local re-check: neighbours of the winner, warm-started from the winner's sequence
    nb = np.array([j for j in range(k - H, k + H + 1) if 0 <= j < L and j != k], int)
    if len(nb):
        Zn = Y[:, nb].T * np.conj(x)[None, :] / np.sqrt(s2)
        Sn, cn = bcd(Zn, np.repeat(s_best[None], len(nb), 0), beta, rounds)
        j = int(np.argmin(cn))
        if cn[j] < c_best:
            k, s_best = int(nb[j]), Sn[j]
    return k, Q[s_best]


if __name__ == '__main__':
    NS = int(os.environ.get('NS', '40'))
    configs = eval(os.environ.get('CFG', "[dict(beta=4.3)]"))
    holds = eval(os.environ.get('HOLDS', "[(1e6,20)]"))
    snrs = [float(v) for v in os.environ.get('SNRS', '-6,-4,-2,0').split(',')]
    for fmod, hold in holds:
        for snr in snrs:
            out = {}
            for s in range(NS):
                c = case(DEV_SEED0 + 2000 + s, snr, True, fmod)
                y, x, k0 = c['y'], c['x'], c['k0']
                for cfg in configs:
                    t = time.perf_counter(); k, m = layer2_rx(y, x, **cfg); dt = time.perf_counter() - t
                    out.setdefault(str(cfg), []).append((k == k0, abs(k - k0), acc(m, c['m_true']), dt))
                if os.environ.get('PAPER'):
                    t = time.perf_counter(); r = solve_joint(y, x, **TAES_FINAL_PRESET); dt = time.perf_counter() - t
                    out.setdefault('paper', []).append((r['k_est'] == k0, abs(r['k_est'] - k0), acc(r['m_est_hard'], c['m_true']), dt))
            for n, V in out.items():
                a = np.array(V, float)
                print(f'hold {hold} snr {snr:+.0f} {n:40s} hit {100*a[:,0].mean():5.1f} MAE {a[:,1].mean():5.2f} acc {a[:,2].mean():5.1f} t {1e3*a[:,3].mean():4.0f}ms', flush=True)
