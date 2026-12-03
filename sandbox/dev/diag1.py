import time, numpy as np
from common import *


def viterbi(z, g, alpha):
    """Exact fixed-gain DP on dechirped samples z (|x|=1)."""
    em = 0.5 * abs(z[:, None] - g * Q[None, :]) ** 2
    tr = 0.5 * alpha * abs(Q[:, None] - Q[None, :]) ** 2
    M = len(z); back = np.zeros((M, 4), int); prev = em[0].copy()
    for i in range(1, M):
        c = prev[:, None] + tr
        back[i] = np.argmin(c, 0); prev = em[i] + c.min(0)
    s = np.empty(M, int); s[-1] = np.argmin(prev)
    for i in range(M - 1, 0, -1): s[i - 1] = back[i, s[i]]
    return Q[s]


def am_dp(z, m, alpha, it=8):
    for _ in range(it):
        g = np.vdot(m, z) / M_
        m2 = viterbi(z, g, alpha)
        if np.array_equal(m2, m): break
        m = m2
    return m


M_ = 320
rows = []
for snr in (-4, -2, 0):
    for s in range(int(__import__("os").environ.get("NS","20"))):
        c = case(DEV_SEED0 + s, snr)
        y, x, m0, k0 = c['y'], c['x'], c['m_true'], c['k0']
        z = y[k0:k0 + M_] * np.conj(x)
        g0 = 10 ** (snr / 20)
        # aligned
        me, _ = ls_expp_i(y[k0:k0 + M_], x, m_sign_init(y[k0:k0 + M_], x), 6., 2, 60)
        a_expp = acc(hard_quantize(me), m0)
        a_dp_true_g = acc(viterbi(z, g0, 6.), m0)
        a_amdp = acc(am_dp(z, hard_quantize(me), 6.), m0)
        r = solve_joint(y, x, **TAES_FINAL_PRESET)
        kh, mh = r['k_est'], r['m_est_hard']
        rows.append(dict(snr=snr, a_expp=a_expp, a_dpg=a_dp_true_g, a_amdp=a_amdp,
                         hit=kh == k0, err=kh - k0, acc=acc(mh, m0),
                         J0=J_full(y, x, k0, m0), Jfit0=J_full(y, x, k0, hard_quantize(me)),
                         Jhat=J_full(y, x, kh, mh)))
import collections
for snr in (-4, -2, 0):
    R = [r for r in rows if r['snr'] == snr]
    f = lambda k: np.mean([r[k] for r in R])
    miss = [r for r in R if not r['hit']]
    print(f"SNR {snr}: hit {f('hit'):.2f} acc {f('acc'):.1f} | aligned EXPP {f('a_expp'):.1f} DP(true g) {f('a_dpg'):.1f} AM-DP {f('a_amdp'):.1f}")
    if miss:
        print("  misses", len(miss), "errs", [r['err'] for r in miss])
        print("  J(k0,m0)<Jhat:", sum(r['J0'] < r['Jhat'] for r in miss),
              " J(k0,EXPPfit)<Jhat:", sum(r['Jfit0'] < r['Jhat'] for r in miss))
