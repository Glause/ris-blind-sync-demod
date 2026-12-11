"""Batched exact Potts-prior Viterbi for QPSK state sequences.

Per-window discrete objective (noise-normalized, sigma^2 = 1):
    E(g, m) = || z - g m ||^2 + beta * #{i : m[i] != m[i-1]},   z = y_k * conj(x)
For fixed g the minimizer over Q^M is exact via a 4-state Viterbi whose
min over predecessors is O(4): min(prev[s], min(prev) + beta).
"""
import numpy as np

Q = np.array([1, 1j, -1, -1j])


def potts_viterbi(z, g, beta):
    """z: (B, M) dechirped windows, g: (B,) gains. Returns state indices (B, M) and cost (B,)."""
    B, M = z.shape
    # emission up to a per-sample constant: |z|^2 + |g|^2 - 2 Re(conj(g q) z)
    em = -2.0 * np.real(np.conj(g)[:, None, None] * np.conj(Q)[None, None, :] * z[:, :, None])
    prev = em[:, 0].copy()
    stay = np.zeros((B, M, 4), dtype=bool)
    best_prev = np.zeros((B, M), dtype=np.int8)
    rows = np.arange(B)
    for i in range(1, M):
        j = np.argmin(prev, axis=1)
        jump = prev[rows, j] + beta
        st = prev <= jump[:, None]
        stay[:, i] = st
        best_prev[:, i] = j
        prev = em[:, i] + np.where(st, prev, jump[:, None])
    s = np.empty((B, M), dtype=np.int8)
    s[:, -1] = np.argmin(prev, axis=1)
    cost = prev[rows, s[:, -1]]
    for i in range(M - 1, 0, -1):
        cur = s[:, i]
        s[:, i - 1] = np.where(stay[rows, i, cur], cur, best_prev[:, i])
    const = np.sum(np.abs(z) ** 2, axis=1) + M * np.abs(g) ** 2
    return s, cost + const


def n_jumps(s):
    return np.count_nonzero(np.diff(s, axis=-1), axis=-1)


def fourth_power_init(z):
    """Batched fourth-power phase removal + slicer onto Q (nearest axis point)."""
    phi = np.angle(np.sum(z ** 4, axis=1)) / 4.0
    u = z * np.exp(-1j * phi)[:, None] * np.exp(1j * np.pi / 4)  # QPSK-on-axes -> rotate cloud
    # nearest axis point of z*e^{-j phi}: argmax Re(conj(q) w)
    w = z * np.exp(-1j * phi)[:, None]
    s = np.argmax(np.real(np.conj(Q)[None, None, :] * w[:, :, None]), axis=2).astype(np.int8)
    return s


def am_potts(z, s, beta, rounds=4):
    """Block-coordinate descent: exact LS gain <-> exact Potts DP. Monotone, finite."""
    M = z.shape[1]
    for _ in range(rounds):
        g = np.sum(np.conj(Q[s]) * z, axis=1) / M
        s_new, _ = potts_viterbi(z, g, beta)
        if np.array_equal(s_new, s):
            break
        s = s_new
    g = np.sum(np.conj(Q[s]) * z, axis=1) / M
    return s, g


def profiled_cost(z, s, beta):
    """min_g E(g, m) = ||z||^2 - |m^H z|^2 / M + beta * jumps  (window part of full-record J)."""
    M = z.shape[1]
    c = np.sum(np.conj(Q[s]) * z, axis=1)
    return -np.abs(c) ** 2 / M + beta * n_jumps(s)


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
