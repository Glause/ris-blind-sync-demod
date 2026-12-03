"""Exact marginal likelihood of a window under a 4-state symmetric Markov switching prior.

Model (noise-normalized, sigma^2 = 1):  z_i = g m_i + n_i,  n_i ~ CN(0,1),
m_1 ~ U(Q), P(m_i = m_{i-1}) = 1 - p, P(m_i = q') = p/3 otherwise.
Statistic (window part of the full-record log-likelihood, constant -||y||^2 dropped):
    Lambda(k, g) = log sum_m P(m) exp(2 Re(g^* m^H z_k) - M |g|^2).
All recursions are O(4M) per window and batched over windows.
"""
import numpy as np

Q = np.array([1, 1j, -1, -1j])


def _logemit(z, g):
    # (B, M, 4): 2 Re(conj(g q) z_i) - |g|^2
    return 2.0 * np.real(np.conj(g)[:, None, None] * np.conj(Q)[None, None, :] * z[:, :, None]) \
        - (np.abs(g) ** 2)[:, None, None]


def forward_backward(z, g, p, need_post=True):
    B, M = z.shape
    le = _logemit(z, g)
    stay, move = 1.0 - p, p / 3.0
    a = np.empty((B, M, 4))
    loglik = np.zeros(B)
    cur = np.full((B, 4), 0.25)
    for i in range(M):
        if i > 0:
            cur = (stay - move) * cur + move * cur.sum(1, keepdims=True)
        mx = le[:, i].max(1)
        cur = cur * np.exp(le[:, i] - mx[:, None])
        s = cur.sum(1)
        cur = cur / s[:, None]
        loglik += mx + np.log(s)
        a[:, i] = cur
    if not need_post:
        return loglik, None
    post = np.empty_like(a)
    b = np.ones((B, 4))
    post[:, -1] = a[:, -1]
    for i in range(M - 1, 0, -1):
        w = b * np.exp(le[:, i] - le[:, i].max(1, keepdims=True))
        b = (stay - move) * w + move * w.sum(1, keepdims=True)
        b /= b.sum(1, keepdims=True)
        pr = a[:, i - 1] * b
        post[:, i - 1] = pr / pr.sum(1, keepdims=True)
    return loglik, post


def em_gain(z, g, p, iters=4):
    """EM on the complex gain: g <- sum_i z_i E[m_i^*] / M. Monotone in the marginal likelihood."""
    M = z.shape[1]
    for _ in range(iters):
        ll, post = forward_backward(z, g, p)
        mbar = post @ Q  # posterior mean E[m_i]
        g = np.sum(np.conj(mbar) * z, axis=1) / M
    ll, post = forward_backward(z, g, p)
    return g, ll, post


def init_gain(z):
    """Fourth-power phase + moment magnitude, batched."""
    phi = np.angle(np.sum(z ** 4, axis=1)) / 4.0
    mag = np.sqrt(np.maximum(np.mean(np.abs(z) ** 2, axis=1) - 1.0, 1e-3))
    return mag * np.exp(1j * phi)


def screen_phase_grid(z, p, n_phase=4):
    """Screening statistic robust to the unknown gain phase: max over a phase grid in [0, pi/2)."""
    mag = np.sqrt(np.maximum(np.mean(np.abs(z) ** 2, axis=1) - 1.0, 1e-3))
    best = np.full(z.shape[0], -np.inf); bestg = np.zeros(z.shape[0], complex)
    for t in range(n_phase):
        g = mag * np.exp(1j * (np.pi / 2) * t / n_phase)
        ll, _ = forward_backward(z, g, p, need_post=False)
        upd = ll > best
        best[upd] = ll[upd]; bestg[upd] = g[upd]
    return best, bestg
