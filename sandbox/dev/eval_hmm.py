import os, time, numpy as np
from common import *
from recv import v_screen_polish, noise_var
import hmm

M = 320
NS = int(os.environ.get('NS', '30'))
HOLD_PRIOR = float(os.environ.get('HP', '20'))
P = 0.75 / HOLD_PRIOR


def hmm_receiver(y, x, p=P, T=16, em=4):
    s2 = noise_var(y)
    W = build_sliding_matrix(y, M).T * np.conj(x)[None, :] / np.sqrt(s2)
    g = hmm.init_gain(W)
    ll, _ = hmm.forward_backward(W, g, p, need_post=False)
    top = np.argsort(ll)[::-1][:T]
    g2, ll2, post = hmm.em_gain(W[top], g[top], p, em)
    b = int(np.argmax(ll2))
    m = Q[np.argmax(post[b], axis=1)]
    return int(top[b]), m


if __name__ == '__main__':
    for fmod, hold in [(float(f), h) for f, h in ((2e6, 10), (1e6, 20), (0.5e6, 40))]:
        for snr in (-6, -4, -2):
            r = {}
            for s in range(NS):
                c = case(DEV_SEED0 + 500 + s, snr, True, fmod)
                y, x = c['y'], c['x']
                t = time.perf_counter(); k, m = hmm_receiver(y, x); t1 = time.perf_counter() - t
                r.setdefault('HMM-ML/MPM', []).append((k == c['k0'], acc(m, c['m_true']), t1))
                if os.environ.get('PAPER'):
                    t = time.perf_counter(); rr = solve_joint(y, x, **TAES_FINAL_PRESET); t1 = time.perf_counter() - t
                    r.setdefault('paper', []).append((rr['k_est'] == c['k0'], acc(rr['m_est_hard'], c['m_true']), t1))
            line = ' | '.join(f'{n}: hit {100*np.mean([v[0] for v in V]):5.1f} acc {np.mean([v[1] for v in V]):5.1f} t {1e3*np.mean([v[2] for v in V]):4.0f}ms'
                              for n, V in r.items())
            print(f'hold {hold} snr {snr}: {line}', flush=True)
