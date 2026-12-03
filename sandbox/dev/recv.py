import os, time, numpy as np
from common import *
from potts import *

M = 320
NS = int(os.environ.get('NS', '30'))
BETA = float(os.environ.get('BETA', '5'))
SNRS = [float(v) for v in os.environ.get('SNRS', '-4,-2').split(',')]


def noise_var(y):
    return np.median(np.abs(y) ** 2) / np.log(2)


def screen(y, x, beta, T=32):
    s2 = noise_var(y)
    W = build_sliding_matrix(y, M).T * np.conj(x)[None, :] / np.sqrt(s2)
    s = fourth_power_init(W)
    g = np.sum(np.conj(Q[s]) * W, axis=1) / M
    s, _ = potts_viterbi(W, g, beta)                 # one exact DP pass at every delay
    cost = profiled_cost(W, s, beta)
    top = np.argsort(cost)[:T]
    return W, s, cost, top


def v_screen_polish(y, x, beta, T=32):
    W, s, cost, top = screen(y, x, beta, T)
    S, _ = am_potts(W[top], s[top], beta, 4)
    c = profiled_cost(W[top], S, beta)
    b = int(np.argmin(c))
    return int(top[b]), Q[S[b]], W, (top, S, c)


def v_screen_expp(y, x, beta, T=32, H=2):
    """screen -> polish -> local +-H neighbourhood of winner refit by EXPP warm start + Potts AM."""
    k, m, W, _ = v_screen_polish(y, x, beta, T)
    L = W.shape[0]
    cand = np.arange(max(0, k - H), min(L - 1, k + H) + 1)
    S0 = np.empty((len(cand), M), np.int8)
    for b, kk in enumerate(cand):
        yk = y[kk:kk + M]
        me, _ = ls_expp_i(yk, x, m_sign_init(yk, x), 6., 2, 60)
        S0[b] = np.argmin(np.abs(hard_quantize(me)[:, None] - Q[None, :]), axis=1)
    S, _ = am_potts(W[cand], S0, beta, 4)
    c = profiled_cost(W[cand], S, beta)
    # also keep polish winner as a hypothesis
    b = int(np.argmin(c))
    return int(cand[b]), Q[S[b]]


