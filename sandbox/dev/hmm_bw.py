"""Marginal-likelihood receiver with Baum-Welch adaptation of (gain, switch rate)."""
import numpy as np
from common import *
from recv import noise_var
import hmm


def fb_xi(z, g, p):
    """Forward-backward with expected-jump accumulation. Returns ll, post, E[J]."""
    B, M = z.shape
    le = hmm._logemit(z, g)
    stay, move = 1.0 - p, p / 3.0
    A = np.full((4, 4), move); np.fill_diagonal(A, stay)
    a = np.empty((B, M, 4)); ll = np.zeros(B); mxs = np.empty((B, M))
    cur = np.full((B, 4), 0.25)
    for i in range(M):
        if i > 0:
            cur = (stay - move) * cur + move * cur.sum(1, keepdims=True)
        mx = le[:, i].max(1); mxs[:, i] = mx
        cur = cur * np.exp(le[:, i] - mx[:, None])
        s = cur.sum(1); cur = cur / s[:, None]
        ll += mx + np.log(s); a[:, i] = cur
    b = np.ones((B, 4)); post = np.empty_like(a); post[:, -1] = a[:, -1]
    EJ = np.zeros(B)
    for i in range(M - 1, 0, -1):
        e = np.exp(le[:, i] - mxs[:, i, None])
        xi = a[:, i - 1, :, None] * (e * b)[:, None, :] * A[None, :, :]
        xi /= xi.sum((1, 2), keepdims=True)
        EJ += 1.0 - np.einsum('bss->b', xi)
        w = b * e
        b = (stay - move) * w + move * w.sum(1, keepdims=True)
        b /= b.sum(1, keepdims=True)
        pr = a[:, i - 1] * b
        post[:, i - 1] = pr / pr.sum(1, keepdims=True)
    return ll, post, EJ


def bw_em_single(z, g, p, iters=6):
    """Per-window Baum-Welch: scalar p, monotone marginal likelihood."""
    M = z.shape[1]
    for _ in range(iters):
        ll, post, EJ = fb_xi(z, g, p)
        mbar = post @ Q
        g = np.sum(np.conj(mbar) * z, axis=1) / M
        p = float(np.clip(EJ[0] / (M - 1), 0.5 / (M - 1), 0.75))
    ll, post, EJ = fb_xi(z, g, p)
    return g, p, ll, post


def hmm_rx(y, x, adaptive=True, p0=0.05, P=64, T=8, em=6, n_phase=4):
    M = len(x)
    Y = build_sliding_matrix(y, M)
    _, st = stci_coarse(Y, x, return_statistic=True)
    pre = np.argsort(st)[::-1][:P]
    Z = Y[:, pre].T * np.conj(x)[None, :] / np.sqrt(noise_var(y))
    ll, g = hmm.screen_phase_grid(Z, p0, n_phase)
    top = np.argsort(ll)[::-1][:T]
    best_ll, best_post = -np.inf, None
    for b in top:
        zb = Z[b:b + 1]
        if adaptive:
            _, _, llb, postb = bw_em_single(zb, g[b:b + 1], p0, em)
        else:
            _, llb, postb = hmm.em_gain(zb, g[b:b + 1], p0, em)
        if llb[0] > best_ll:
            best_ll, best_post = llb[0], postb[0]
            k = int(pre[b])
    return k, Q[np.argmax(best_post, 1)]
