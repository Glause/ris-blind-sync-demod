"""Aligned-window study: which per-window inner solver/prior recovers m best?"""
import os, numpy as np
from common import *

M = 320
NS = int(os.environ.get('NS', '40'))


def viterbi_cost(z, g, tr):
    em = abs(z[:, None] - g * Q[None, :]) ** 2          # true -loglik units (sigma^2=1)
    back = np.zeros((M, 4), int); prev = em[0].copy()
    for i in range(1, M):
        c = prev[:, None] + tr
        back[i] = np.argmin(c, 0); prev = em[i] + c.min(0)
    s = np.empty(M, int); s[-1] = np.argmin(prev)
    for i in range(M - 1, 0, -1): s[i - 1] = back[i, s[i]]
    return Q[s]


def potts(beta):
    return beta * (1 - np.eye(4))


def quad(alpha):  # paper prior alpha/2 |dq|^2 in 0.5-units -> x2 in full units
    return alpha * abs(Q[:, None] - Q[None, :]) ** 2


res = {}
for snr in (-4, -2, 0):
    acc_d = {}
    for s in range(NS):
        c = case(DEV_SEED0 + s, snr)
        y, x, m0, k0 = c['y'], c['x'], c['m_true'], c['k0']
        yk = y[k0:k0 + M]; z = yk * np.conj(x); g0 = 10 ** (snr / 20)
        for a in (2., 6., 12.):
            me, g = ls_expp_i(yk, x, m_sign_init(yk, x), a, 2, 60)
            acc_d.setdefault(f'EXPP a={a}', []).append(acc(hard_quantize(me), m0))
        # exact MAP with oracle gain under different priors
        for b in (2., 4., 6., 8.):
            acc_d.setdefault(f'DP potts b={b} (g0)', []).append(acc(viterbi_cost(z, g0, potts(b)), m0))
        for a in (1., 2., 6.):
            acc_d.setdefault(f'DP quad a={a} (g0)', []).append(acc(viterbi_cost(z, g0, quad(a)), m0))
        # blind gain: EXPP gain estimate then Potts DP, 3 AM rounds
        me, g = ls_expp_i(yk, x, m_sign_init(yk, x), 6., 2, 60)
        m = hard_quantize(me)
        for _ in range(4):
            g = np.vdot(m, z) / M
            m = viterbi_cost(z, g, potts(6.))
        acc_d.setdefault('EXPP->AM Potts b=6', []).append(acc(m, m0))
    print(f'SNR {snr}')
    for k, v in acc_d.items():
        print(f'   {k:24s} {np.mean(v):6.2f}')
