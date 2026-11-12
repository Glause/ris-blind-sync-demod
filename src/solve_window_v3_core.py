"""solve_window_v3_core.py  -- Part 1: math core

All hot functions are O(M) per call (no matrix builds, no eigvals).
Designed to be fast enough for real-time sweep over ~16 candidates.
"""
from __future__ import annotations

import numpy as np
from numpy.lib.stride_tricks import as_strided
from typing import Tuple


# ---------------------------------------------------------------------------
# Basics
# ---------------------------------------------------------------------------

def build_sliding_matrix(y: np.ndarray, M: int) -> np.ndarray:
    """[M x L] sliding window matrix via stride tricks (zero-copy view then copy)."""
    y_c = np.ascontiguousarray(y, dtype=np.complex128)
    L = len(y_c) - M + 1
    return as_strided(y_c, shape=(M, L),
                      strides=(y_c.strides[0], y_c.strides[0])).copy()


def proj_simplex(v: np.ndarray) -> np.ndarray:
    """Project onto probability simplex {x>=0, sum=1}."""
    u = np.sort(v)[::-1]
    cssv = np.cumsum(u)
    rho = np.where(u > (cssv - 1) / (np.arange(len(v)) + 1))[0][-1]
    return np.maximum(v - (cssv[rho] - 1) / (rho + 1), 0.0)


def hard_quantize(m: np.ndarray) -> np.ndarray:
    """Hard decision to {1, j, -1, -j}."""
    out = np.zeros_like(m, dtype=np.complex128)
    rd = np.abs(np.real(m)) >= np.abs(np.imag(m))
    sr = np.sign(np.real(m[rd]));  sr[sr == 0] = 1
    si = np.sign(np.imag(m[~rd])); si[si == 0] = 1
    out[rd]  = sr.astype(np.complex128)
    out[~rd] = 1j * si.astype(np.complex128)
    return out


def best_phase_acc(m_hat: np.ndarray, m_true: np.ndarray) -> Tuple[float, np.ndarray]:
    """Best global phase over {1,j,-1,-j} + accuracy %."""
    best_acc, best_m = 0.0, m_hat
    for ph in [1, 1j, -1, -1j]:
        t = m_hat * ph
        acc = float(np.mean(np.abs(t - m_true) < 1e-3) * 100)
        if acc > best_acc:
            best_acc, best_m = acc, t
    return best_acc, best_m


def m_sign_init(y_win: np.ndarray, x: np.ndarray) -> np.ndarray:
    """Phase-rotation sign initialisation of m."""
    s = y_win * np.conj(x)
    phi = np.angle(np.sum(s ** 4)) / 4
    s_rot = s * np.exp(-1j * phi)
    m0 = np.sign(np.real(s_rot)) + 1j * np.sign(np.imag(s_rot))
    m0[(np.real(m0) == 0) & (np.imag(m0) == 0)] = 1 + 1j
    return m0.astype(np.complex128)


# ---------------------------------------------------------------------------
# Coarse localization: STCI (vectorized)
# ---------------------------------------------------------------------------

def stci_coarse(Y: np.ndarray, x: np.ndarray) -> int:
    return stci_topk(Y, x, k=1)[0]


def stci_topk(Y: np.ndarray, x: np.ndarray, k: int = 3) -> list:
    """Return top-k STCI peaks (for low-SNR multi-start)."""
    M, L = Y.shape
    win = max(1, int(np.fix(M / 50)))
    Z = (Y * np.conj(x)[:, None]).T        # [L, M]
    cs = np.cumsum(Z, axis=1)
    if win > 1:
        Zmov = cs[:, win - 1:] - np.concatenate(
            [np.zeros((L, 1), dtype=cs.dtype), cs[:, :-win]], axis=1)
    else:
        Zmov = cs
    J = np.sum(np.abs(Zmov) ** 2, axis=1).real
    # non-maximum suppression: peaks separated by >= M//2
    order = np.argsort(J)[::-1]
    picked: list = []
    for c in order:
        if all(abs(int(c) - p) >= M // 2 for p in picked):
            picked.append(int(c))
        if len(picked) >= k:
            break
    return picked


# ---------------------------------------------------------------------------
# EXPP-1D window localization (FISTA on simplex)
# ---------------------------------------------------------------------------

def expp_1d(
    Y: np.ndarray, x: np.ndarray, m: np.ndarray,
    k_center: int, gate_half: int, n_iter: int = 30,
) -> Tuple[np.ndarray, int]:
    """
    Solve w* = argmax_{w in simplex, gate} |v^T w|^2.
    Reduced default n_iter=30 (was 60) -- sufficient for localization.
    """
    M, L = Y.shape
    v = Y.conj().T @ (x * m)       # [L] complex
    v = v.copy()
    v[np.abs(np.arange(L) - k_center) > gate_half] = 0

    v_n2 = float(np.linalg.norm(v) ** 2)
    if v_n2 < 1e-20:
        w = np.zeros(L); w[k_center] = 1.0
        return w, k_center

    lam = 1e-4 * v_n2
    Lf  = 2.0 * v_n2

    w = np.zeros(L); w[k_center] = 1.0
    z = w.copy(); t_fista = 1.0

    for _ in range(n_iter):
        vHz  = np.conj(np.vdot(z, v))
        grad = -2.0 * np.real(v * vHz) - 2.0 * lam * z
        w_next = proj_simplex(z - grad / (Lf + 2.0 * lam + 1e-8))
        t_next = (1.0 + np.sqrt(1.0 + 4.0 * t_fista ** 2)) / 2.0
        z = w_next + (t_fista - 1.0) / t_next * (w_next - w)
        w, t_fista = w_next, t_next
        lam = min(lam * 1.2, 2.0 * v_n2)

    return w, int(np.argmax(w))


# ---------------------------------------------------------------------------
# LS-EXPP-I: recover m from aligned window
# O(M) per inner iteration -- no matrix build, no eigvals
# ---------------------------------------------------------------------------

def _ddm_mv(m: np.ndarray) -> np.ndarray:
    """(D^T D) @ m via tridiagonal O(M) multiply.
    D^T D = tridiag(-1, 2, -1) with zero-boundary corrections:
      first row: [2, -1, 0, ...] -> out[0] = 2*m[0] - m[1]  ... NO.
    Correct formula (first-order diff, zero-padded):
      (D^T D)[i,i]   = 2  for 0 < i < M-1; 1 for i=0,M-1
      (D^T D)[i,i+1] = (D^T D)[i+1,i] = -1
    """
    out = np.empty_like(m)
    # general interior
    out[1:-1] = -m[:-2] + 2.0 * m[1:-1] - m[2:]
    # boundary
    out[0]    = m[0] - m[1]
    out[-1]   = m[-1] - m[-2]
    return out


def ls_expp_i(
    y_win: np.ndarray, x: np.ndarray, m_init: np.ndarray,
    alpha_tv: float, outer_iter: int, inner_iter: int,
) -> Tuple[np.ndarray, complex]:
    """Fast LS-EXPP-I.  O(M) per inner iter -- no dense matrix, no eigvals."""
    absx2 = np.abs(x) ** 2
    Xy    = np.conj(x) * y_win
    m     = m_init.copy().astype(np.complex128)
    k     = np.vdot(m, Xy) / (np.vdot(m, absx2 * m) + 1e-8)
    rho   = np.linspace(-1.0, 5.0, inner_iter)
    Lbase = float(np.max(absx2))
    bnd   = np.sqrt(2.0) / 2.0
    rot_p = np.exp( 1j * np.pi / 4)
    rot_n = np.exp(-1j * np.pi / 4)

    for _ in range(outer_iter):
        ks2  = float(np.abs(k) ** 2)
        Lmax = ks2 * Lbase + alpha_tv * 4.0 + 1e-8
        for ii in range(inner_iter):
            lam  = rho[ii] * Lmax / 2.0 - 1.0
            beta = 1.0 / (Lmax + abs(lam) + 1e-8)
            grad = ks2 * (absx2 * m) - np.conj(k) * Xy + alpha_tv * _ddm_mv(m) - lam * m
            m   -= beta * grad
            mr   = rot_p * m
            m    = rot_n * (np.clip(np.real(mr), -bnd, bnd)
                            + 1j * np.clip(np.imag(mr), -bnd, bnd))
        k = np.vdot(m, Xy) / (np.vdot(m, absx2 * m) + 1e-8)

    return m, k


# ---------------------------------------------------------------------------
# Window scoring (no LS, O(M) -- used for fast pre-screening)
# ---------------------------------------------------------------------------

def score_window_fast(y_win: np.ndarray, x: np.ndarray, m: np.ndarray, w_coh: float = 0.0, w_ncoh: float = 0.0, n_seg: int = 8) -> float:
    """Fast O(M) score: matched-filter + dechirp coherence + segment-noncoherent term.
    s3 splits z into n_seg blocks and sums block energies: robust when m has
    wrong phase flips (low SNR), since short blocks stay ~coherent.
    """
    t = x * m
    s1 = float(np.abs(np.vdot(y_win, t)) ** 2)
    z  = y_win * np.conj(x)
    s2 = float(np.abs(np.sum(z)) ** 2 / (np.sum(np.abs(z) ** 2) + 1e-12))
    s3 = 0.0
    if w_ncoh != 0.0:
        blocks = np.array_split(z, n_seg)
        s3 = float(sum(float(np.abs(np.sum(b)) ** 2) for b in blocks) / (np.sum(np.abs(z) ** 2) + 1e-12))
    return s1 + w_coh * s2 + w_ncoh * s3


def score_window(
    y_win: np.ndarray, x: np.ndarray, m: np.ndarray, k_scalar: complex,
) -> float:
    """Score after LS-EXPP-I (k_scalar available)."""
    return score_window_fast(y_win, x, m)
