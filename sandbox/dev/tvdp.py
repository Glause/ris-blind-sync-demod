"""Quadratic-variation prior baseline: exact 4-state DP, full 4x4 transition matrix."""
import numpy as np
from common import *
from recv import noise_var

TR = 0.5 * np.abs(Q[:, None] - Q[None, :]) ** 2


def tv_viterbi(z, g, alpha):
    B, M = z.shape
    em = -2.0 * np.real(np.conj(g)[:, None, None] * np.conj(Q)[None, None, :] * z[:, :, None])
    tr = alpha * TR
    prev = em[:, 0].copy()
    back = np.zeros((B, M, 4), np.int8)
    for i in range(1, M):
        c = prev[:, :, None] + tr[None, :, :]
        back[:, i] = np.argmin(c, axis=1)
        prev = em[:, i] + c.min(axis=1)
    s = np.empty((B, M), np.int8)
    s[:, -1] = np.argmin(prev, axis=1)
    rows = np.arange(B)
    for i in range(M - 1, 0, -1):
        s[:, i - 1] = back[rows, i, s[:, i]]
    const = np.sum(np.abs(z) ** 2, axis=1) + M * np.abs(g) ** 2
    return s, prev[rows, s[:, -1]] + const


def tv_cost(z, s, alpha):
    c = np.sum(np.conj(Q[s]) * z, axis=1)
    d = np.abs(Q[s[:, 1:]] - Q[s[:, :-1]]) ** 2
    return -np.abs(c) ** 2 / z.shape[1] + 0.5 * alpha * d.sum(axis=1)


def tv_bcd(Z, S, alpha, rounds=8):
    Mz = Z.shape[1]
    for _ in range(rounds):
        g = np.sum(np.conj(Q[S]) * Z, axis=1) / Mz
        Sn, _ = tv_viterbi(Z, g, alpha)
        if np.array_equal(Sn, S):
            break
        S = Sn
    return S, tv_cost(Z, S, alpha)


def tv_rx(y, x, alpha=6.0, P=64, H=2, rounds=8, n_phase=4):
    M = len(x); s2 = noise_var(y)
    Y = build_sliding_matrix(y, M); L = Y.shape[1]
    _, st = stci_coarse(Y, x, return_statistic=True)
    pre = np.argsort(st)[::-1][:P]
    Z = Y[:, pre].T * np.conj(x)[None, :] / np.sqrt(s2)
    mag = np.sqrt(np.maximum(np.mean(np.abs(Z) ** 2, axis=1) - 1.0, 1e-3))
    bestS, bestc = None, np.full(len(pre), np.inf)
    for t in range(n_phase):
        g = mag * np.exp(1j * (np.pi / 2) * t / n_phase)
        S, _ = tv_viterbi(Z, g, alpha)
        c = tv_cost(Z, S, alpha)
        if bestS is None:
            bestS = S.copy()
        u = c < bestc; bestS[u] = S[u]; bestc[u] = c[u]
    S, c = tv_bcd(Z, bestS, alpha, rounds)
    b = int(np.argmin(c)); k = int(pre[b]); sb = S[b]; cb = c[b]
    nb = np.array([j for j in range(k - H, k + H + 1) if 0 <= j < L and j != k], int)
    if len(nb):
        Zn = Y[:, nb].T * np.conj(x)[None, :] / np.sqrt(s2)
        Sn, cn = tv_bcd(Zn, np.repeat(sb[None], len(nb), 0), alpha, rounds)
        j = int(np.argmin(cn))
        if cn[j] < cb:
            k = int(nb[j]); sb = Sn[j]
    return k, Q[sb]
