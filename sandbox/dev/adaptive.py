"""Parameter-free Potts receiver: profiled Markov prior (MDL) + MM-Viterbi.

R(J) = (M-1)*H(min(J/(M-1), 3/4)) + J*ln3   [nats]
MM: beta_t = ln(3(1-q_t)/q_t) >= 0, exact Viterbi inner step, monotone F.
No T_hold input; per-sample p estimated from data -> sampling-rate invariant.
"""
import os, time, numpy as np
from common import *
from recv import noise_var
from potts import potts_viterbi, n_jumps

LN3 = np.log(3.0)


def R_profiled(J, M):
    q = np.minimum(np.asarray(J, float) / (M - 1), 0.75)
    H = -(q * np.log(np.maximum(q, 1e-12)) + (1 - q) * np.log(np.maximum(1 - q, 1e-12)))
    return (M - 1) * H + np.asarray(J, float) * LN3


def beta_of_q(q, M):
    q = np.clip(q, 0.5 / (M - 1), 0.75)
    return np.log(3.0 * (1 - q) / q)


def data_cost(Z, S):
    c = np.sum(np.conj(Q[S]) * Z, axis=1)
    return -np.abs(c) ** 2 / Z.shape[1]


def mm_bcd(Z, S, rounds=8, fixed_beta=None):
    """LS gain <-> exact Viterbi; beta from tangent of concave R (or fixed)."""
    Mz = Z.shape[1]
    for _ in range(rounds):
        g = np.sum(np.conj(Q[S]) * Z, axis=1) / Mz
        if fixed_beta is None:
            beta = beta_of_q(n_jumps(S) / (Mz - 1), Mz)
        else:
            beta = fixed_beta
        S_new, _ = potts_viterbi(Z, g, beta)
        if np.array_equal(S_new, S):
            break
        S = S_new
    J = n_jumps(S)
    cost = data_cost(Z, S) + (beta_of_q(J / (Mz - 1), Mz) * 0 + (fixed_beta * J if fixed_beta is not None else R_profiled(J, Mz)))
    return S, cost


def init_grid(Z, beta0, n_phase=4):
    mag = np.sqrt(np.maximum(np.mean(np.abs(Z) ** 2, axis=1) - 1.0, 1e-3))
    bestS, bestc = None, np.full(Z.shape[0], np.inf)
    for t in range(n_phase):
        g = mag * np.exp(1j * (np.pi / 2) * (t / n_phase))
        S, _ = potts_viterbi(Z, g, beta0)
        c = data_cost(Z, S) + R_profiled(n_jumps(S), Z.shape[1])
        if bestS is None:
            bestS = S.copy()
        upd = c < bestc
        bestS[upd] = S[upd]; bestc[upd] = c[upd]
    return bestS


def rx(y, x, adaptive=True, beta=4.3, P=64, n_phase=4, rounds=8, H=2):
    M = len(x)
    s2 = noise_var(y)
    Y = build_sliding_matrix(y, M)
    L = Y.shape[1]
    _, st = stci_coarse(Y, x, return_statistic=True)
    pre = np.argsort(st)[::-1][:P]
    Z = Y[:, pre].T * np.conj(x)[None, :] / np.sqrt(s2)
    fb = None if adaptive else beta
    S0 = init_grid(Z, beta if not adaptive else 4.0, n_phase)
    S, c = mm_bcd(Z, S0, rounds, fixed_beta=fb)
    b = int(np.argmin(c)); k, s_best, c_best = int(pre[b]), S[b], c[b]
    nb = np.array([j for j in range(k - H, k + H + 1) if 0 <= j < L and j != k], int)
    if len(nb):
        Zn = Y[:, nb].T * np.conj(x)[None, :] / np.sqrt(s2)
        Sn, cn = mm_bcd(Zn, np.repeat(s_best[None], len(nb), 0), rounds, fixed_beta=fb)
        j = int(np.argmin(cn))
        if cn[j] < c_best:
            k, s_best = int(nb[j]), Sn[j]
    return k, Q[s_best]


def gen_fs(seed, snr, fs_factor=4, hold_us=0.5, random_phase=True):
    """Same physical process, arbitrary sampling rate. B=10MHz, tp=8us, prt=80us."""
    rng = np.random.default_rng(seed)
    B, tp, prt, c = 10e6, 8e-6, 80e-6, 3e8
    fs = fs_factor * B; Ts = 1 / fs
    M = int(round(tp * fs)); N = int(round(prt * fs))
    t = np.arange(M) * Ts
    x = np.exp(1j * np.pi * (B / tp) * t ** 2)
    R = (rng.random() + 5) * 1e3
    k0 = int(round(2 * R / c / Ts))
    D = max(1, int(round(hold_us * 1e-6 * fs)))
    m = np.repeat(np.exp(1j * rng.integers(0, 4, size=(M + D - 1) // D) * np.pi / 2), D)[:M]
    clean = np.zeros(N, complex)
    clean[k0:k0 + M] = x * m
    g = 10 ** (snr / 20)
    noise = (rng.normal(size=N) + 1j * rng.normal(size=N)) / np.sqrt(2)
    if random_phase:
        phi = np.random.default_rng(seed + 99_999_999).uniform(-np.pi, np.pi)
        clean *= np.exp(1j * phi)
    return dict(y=g * clean + noise, x=x, m_true=m, k0=k0, M=M)


if __name__ == '__main__':
    NS = int(os.environ.get('NS', '30'))
    SNRS = [float(v) for v in os.environ.get('SNRS', '-6,-4,-2').split(',')]
    print('=== fs = 4B (M=320), hold in samples; receiver gets NO hold info ===', flush=True)
    for fmod, hold in ((2e6, 10), (1e6, 20), (0.5e6, 40)):
        for snr in SNRS:
            out = {}
            for s in range(NS):
                cse = case(DEV_SEED0 + 7000 + s, snr, True, fmod)
                y, x, k0 = cse['y'], cse['x'], cse['k0']
                for name, fn in (
                    ('A(EXPP)', lambda: (lambda r: (r['k_est'], r['m_est_hard']))(solve_joint(y, x, **TAES_FINAL_PRESET))),
                    ('B-fix4.3', lambda: rx(y, x, adaptive=False, beta=4.3)),
                    ('B-adapt', lambda: rx(y, x, adaptive=True)),
                ):
                    t = time.perf_counter(); k, m = fn(); dt = time.perf_counter() - t
                    out.setdefault(name, []).append((k == k0, acc(m, cse['m_true']), dt))
            row = ' | '.join(f'{n}: hit {100*np.mean([v[0] for v in V]):5.1f} acc {np.mean([v[1] for v in V]):5.1f} t{1e3*np.mean([v[2] for v in V]):4.0f}ms' for n, V in out.items())
            print(f'hold {hold:2d} snr {snr:+.0f}: {row}', flush=True)
    print('=== fs = 8B (M=640), physical hold 0.5us -> 40 samples; same receivers ===', flush=True)
    for snr in SNRS:
        out = {}
        for s in range(NS):
            cse = gen_fs(DEV_SEED0 + 8000 + s, snr, fs_factor=8, hold_us=0.5)
            y, x, k0 = cse['y'], cse['x'], cse['k0']
            for name, fn in (
                ('A(EXPP)', lambda: (lambda r: (r['k_est'], r['m_est_hard']))(solve_joint(y, x, **TAES_FINAL_PRESET))),
                ('B-fix4.3', lambda: rx(y, x, adaptive=False, beta=4.3)),
                ('B-fix5.1', lambda: rx(y, x, adaptive=False, beta=5.1)),
                ('B-adapt', lambda: rx(y, x, adaptive=True)),
            ):
                t = time.perf_counter(); k, m = fn(); dt = time.perf_counter() - t
                out.setdefault(name, []).append((k == k0, acc(m, cse['m_true']), dt))
        row = ' | '.join(f'{n}: hit {100*np.mean([v[0] for v in V]):5.1f} acc {np.mean([v[1] for v in V]):5.1f} t{1e3*np.mean([v[2] for v in V]):4.0f}ms' for n, V in out.items())
        print(f'fs8B snr {snr:+.0f}: {row}', flush=True)
