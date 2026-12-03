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
