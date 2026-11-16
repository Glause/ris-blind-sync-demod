"""Independent cross-checks for the Stage 1 mathematical claims.

Everything here is deliberately written as a *reference* implementation: dense
matrices, explicit convolutions, central finite differences and exhaustive
enumeration.  It exists so the fast solvers can be validated against something
that shares no code path with them, never for production use.

Checks provided
---------------
1. ``b^H A_k^H A_k b = E_x`` for unit-modulus ``b`` and arbitrary block lengths.
2. Batched block correlations ``c_k`` equal the dense ``A_k^H y``.
3. The exact residual split
   ``||y - g P_k X S b||^2 = ||P_k^H y - g X S b||^2 + ||(I - P_k P_k^H) y||^2``
   and the fact that the dropped term depends on ``k`` (so a window-only
   criterion is *not* full-record ML).
4. The soft-window map ``A(u) = sum_k u_k A_k`` reproduces ``A_k`` exactly at
   ``u = e_k`` (PROPOSAL.md section 5.1 sanity check only; no W-m MM here).
5. Global QPSK gauge invariance of the reconstruction, with the gain co-rotated.
6. Wirtinger gradients of the soft-window data term, by central finite
   differences, with the conjugation convention stated explicitly.

Conjugation convention
----------------------
``<u, v> = u^H v``.  For a real-valued ``f(b, b^*)`` the Wirtinger derivative
w.r.t. the conjugate argument satisfies

    grad_{Re b} f = 2 Re( df/db^* ),     grad_{Im b} f = 2 Im( df/db^* ),

and for ``f = ||y - g A b||^2`` with ``r = g A b - y``:

    df/db^* = g^* A^H r = |g|^2 A^H A b - g^* A^H y,
    df/du_k = 2 Re{ r^H g A_k b }      (u real).
"""
from __future__ import annotations

import platform
import sys
from typing import Optional, Sequence

import numpy as np

from .model import (
    GainModel,
    QPSK_ALPHABET,
    block_correlations,
    block_correlations_at,
    embed_window,
    num_legal_windows,
    pulse_design_matrix,
    pulse_energy,
)
from .profile_likelihood import (
    explained_energy,
    out_of_window_energy,
    residual_decomposition,
    residual_direct,
)
from .segmentation import Segmentation, expand_symbols

__all__ = [
    "check_wirtinger_gradient",
    "environment_snapshot",
    "explained_energy_matches_dense",
    "explained_energy_reference",
    "gauge_invariance_check",
    "soft_window_apply",
    "soft_window_design",
    "soft_window_mapping_check",
    "verify_block_correlations",
    "verify_quadratic_form_identity",
    "verify_residual_decomposition",
    "window_only_vs_full_record",
]


# ----------------------------------------------------------------------
# Soft-window map (sanity check only; no W-m optimisation is implemented)
# ----------------------------------------------------------------------
def soft_window_apply(u: np.ndarray, v: np.ndarray, n_len: int) -> np.ndarray:
    """``W(u) v = sum_k u_k P_k v`` for a length-``M`` vector ``v``.

    This is the full (linear) convolution of ``u`` (length ``L``) with ``v``
    (length ``M``), whose length is ``L + M - 1 = N`` exactly.  No dense
    ``N x M`` matrix is formed.
    """
    u = np.asarray(u, dtype=np.complex128).ravel()
    v = np.asarray(v, dtype=np.complex128).ravel()
    out = np.convolve(u, v)
    if out.size != int(n_len):
        raise ValueError(f"convolution length {out.size} != N={n_len}")
    return out


def soft_window_design(u: np.ndarray, x: np.ndarray, seg: Segmentation,
                       n_len: int) -> np.ndarray:
    """Dense ``A(u) = W(u) X S = sum_k u_k A_k`` of shape ``(N, B)``.

    Column ``j`` is ``W(u) (x odot S[:, j])``.  Built by convolution so that no
    ``N x M`` window matrix and no ``L`` stacked design matrices are stored.
    """
    x = np.asarray(x, dtype=np.complex128).ravel()
    u = np.asarray(u, dtype=np.complex128).ravel()
    L = num_legal_windows(int(n_len), seg.M)
    if u.size != L:
        raise ValueError(f"u must have length L={L}")
    matrix = seg.matrix.astype(np.complex128)
    columns = [soft_window_apply(u, x * matrix[:, j], n_len) for j in range(seg.B)]
    return np.column_stack(columns)


def soft_window_mapping_check(x: np.ndarray, seg: Segmentation, n_len: int,
                              ks: Optional[Sequence[int]] = None) -> dict:
    """Verify ``A(e_k) == A_k`` exactly for every (or selected) vertex ``e_k``.

    ``u = e_k`` must reproduce the hard physical window design matrix
    bit-for-bit: convolution with a unit vector copies without arithmetic.
    """
    L = num_legal_windows(int(n_len), seg.M)
    ks = range(L) if ks is None else [int(k) for k in ks]
    worst = 0.0
    exact_hits = 0
    checked = 0
    for k in ks:
        u = np.zeros(L, dtype=np.float64)
        u[k] = 1.0
        a_soft = soft_window_design(u, x, seg, n_len)
        a_hard = pulse_design_matrix(x, seg, n_len, k)
        diff = float(np.max(np.abs(a_soft - a_hard))) if a_soft.size else 0.0
        worst = max(worst, diff)
        exact_hits += int(diff == 0.0)
        checked += 1
    return {
        "n_checked": checked,
        "max_abs_diff": worst,
        "n_bit_exact": exact_hits,
        "all_exact": bool(worst == 0.0),
    }


# ----------------------------------------------------------------------
# Algebraic identities
# ----------------------------------------------------------------------
def verify_quadratic_form_identity(x: np.ndarray, seg: Segmentation, n_len: int,
                                   k: int, n_trials: int = 8,
                                   seed: int = 0) -> dict:
    """Check ``b^H A_k^H A_k b == E_x`` densely for random unit-modulus ``b``.

    Also reports ``A_k^H A_k`` itself, which is diagonal with per-block entries
    ``d_r`` that need not be equal -- only their weighted sum with ``|b_r|^2 = 1``
    is fixed.  Holds for unequal block lengths.
    """
    rng = np.random.default_rng(seed)
    e_x = pulse_energy(x)
    a_k = pulse_design_matrix(x, seg, n_len, k)
    gram = a_k.conj().T @ a_k
    off_diag = float(np.max(np.abs(gram - np.diag(np.diag(gram))))) if seg.B > 1 else 0.0
    worst = 0.0
    for _ in range(int(n_trials)):
        idx = rng.integers(0, QPSK_ALPHABET.size, size=seg.B)
        b = QPSK_ALPHABET[idx]
        value = float(np.real(np.vdot(b, gram @ b)))
        worst = max(worst, abs(value - e_x))
    return {
        "e_x": e_x,
        "gram_diagonal": [float(v) for v in np.diag(gram).real],
        "gram_offdiagonal_max": off_diag,
        "max_quadratic_form_violation": worst,
        "k": int(k),
    }


def verify_block_correlations(y: np.ndarray, x: np.ndarray, seg: Segmentation,
                              ks: Optional[Sequence[int]] = None) -> dict:
    """Compare the batched/sliding ``c_k`` against the dense ``A_k^H y``."""
    y = np.asarray(y, dtype=np.complex128).ravel()
    L = num_legal_windows(y.size, seg.M)
    ks = [0, L // 2, L - 1] if ks is None else [int(k) for k in ks]
    batched = block_correlations(y, x, seg)
    worst_batch = 0.0
    worst_single = 0.0
    for k in ks:
        a_k = pulse_design_matrix(x, seg, y.size, k)
        reference = a_k.conj().T @ y
        worst_batch = max(worst_batch, float(np.max(np.abs(batched[k] - reference))))
        worst_single = max(
            worst_single,
            float(np.max(np.abs(block_correlations_at(y, x, seg, k) - reference))),
        )
    scale = max(1.0, float(np.max(np.abs(batched))) if batched.size else 1.0)
    return {
        "ks": [int(k) for k in ks],
        "max_abs_diff_batched": worst_batch,
        "max_abs_diff_single": worst_single,
        "relative_diff_batched": worst_batch / scale,
        "L": int(L),
        "B": int(seg.B),
    }


def verify_residual_decomposition(y: np.ndarray, x: np.ndarray, seg: Segmentation,
                                  k: int, b: np.ndarray, g: complex) -> dict:
    """Exact split of the full-record residual into in-window and out-of-window parts."""
    return residual_decomposition(y, x, seg, k, b, g)


def window_only_vs_full_record(y: np.ndarray, x: np.ndarray, seg: Segmentation,
                               gain_model: GainModel) -> dict:
    """Show that ranking windows by the extracted-window residual is *not* ML.

    Full-record ML ranks by ``explained(k) = max_b |b^H c_k|^2 / E_x`` (or its
    positive-real counterpart) because ``||y||^2`` is a constant.  The
    window-only criterion instead ranks by
    ``||y[k:k+M]||^2 - explained(k)``, which additionally penalises windows that
    happen to contain more noise energy.  This helper reports both argmax
    positions and the per-``k`` out-of-window energy so the discrepancy is
    measured rather than assumed.
    """
    from .exact_ml import window_explained_energy

    y = np.asarray(y, dtype=np.complex128).ravel()
    explained, ks, _ = window_explained_energy(y, x, seg, gain_model)
    window_energy = np.array(
        [float(np.vdot(y[k:k + seg.M], y[k:k + seg.M]).real) for k in ks])
    full_scores = explained
    window_scores = window_energy - explained
    k_full = int(ks[int(np.argmax(full_scores))])
    k_window = int(ks[int(np.argmin(window_scores))])
    out_of_window = np.array([out_of_window_energy(y, int(k), seg.M) for k in ks])
    return {
        "k_full_record_ml": k_full,
        "k_window_only": k_window,
        "criteria_differ": bool(k_full != k_window),
        "out_of_window_energy_min": float(out_of_window.min()),
        "out_of_window_energy_max": float(out_of_window.max()),
        "out_of_window_energy_spread": float(out_of_window.max() - out_of_window.min()),
        "explained_at_k_full": float(full_scores[int(np.where(ks == k_full)[0][0])]),
        "explained_at_k_window": float(full_scores[int(np.where(ks == k_window)[0][0])]),
        "gain_model": gain_model.value,
    }


# ----------------------------------------------------------------------
# Gauge invariance
# ----------------------------------------------------------------------
def gauge_invariance_check(x: np.ndarray, seg: Segmentation, n_len: int, k: int,
                           b: np.ndarray, g: complex) -> dict:
    """The four-fold QPSK gauge leaves ``g P_k X S b`` unchanged.

    ``b -> q b`` with ``g -> g / q`` for ``q in Q``.  Also checks the canonical
    gauge ``q = conj(b_1)`` that forces ``b_1 = 1`` and reports the co-rotated
    gain ``g * b_1``.
    """
    b = np.asarray(b, dtype=np.complex128).ravel()
    m = expand_symbols(seg, b)
    reference = g * embed_window(x * m, n_len, k)
    worst = 0.0
    for q in QPSK_ALPHABET:
        b_q = q * b
        g_q = g / q
        signal = g_q * embed_window(x * expand_symbols(seg, b_q), n_len, k)
        worst = max(worst, float(np.max(np.abs(signal - reference))) if reference.size else 0.0)
    q_canonical = np.conj(b[0])
    b_gauge = q_canonical * b
    g_gauge = g * b[0]
    signal_gauge = g_gauge * embed_window(x * expand_symbols(seg, b_gauge), n_len, k)
    return {
        "max_abs_diff_over_rotations": worst,
        "canonical_first_symbol": complex(b_gauge[0]),
        "gauge_reconstruction_diff": float(np.max(np.abs(signal_gauge - reference))),
        "gauge_rotation": complex(q_canonical),
    }


# ----------------------------------------------------------------------
# Wirtinger / real gradients by central finite differences
# ----------------------------------------------------------------------
def _data_term(y: np.ndarray, u: np.ndarray, x: np.ndarray, seg: Segmentation,
               n_len: int, b: np.ndarray, g: complex) -> float:
    a_u = soft_window_design(u, x, seg, n_len)
    r = complex(g) * (a_u @ np.asarray(b, dtype=np.complex128)) - np.asarray(y, dtype=np.complex128)
    return float(np.vdot(r, r).real)


def check_wirtinger_gradient(y: np.ndarray, x: np.ndarray, seg: Segmentation,
                             n_len: int, u: np.ndarray, b: np.ndarray, g: complex,
                             *, eps: float = 1e-6, n_directions: int = 4,
                             seed: int = 0) -> dict:
    """Central finite-difference validation of the documented gradients.

    ``f(u, b) = ||y - g A(u) b||^2`` with ``A(u) = sum_k u_k A_k``.

    * real ``u``: ``df/du_k = 2 Re{ r^H g A_k b }``, ``r = g A(u) b - y``;
    * complex ``b``: ``df/db^* = g^* A(u)^H r`` and the real-coordinate
      gradients are ``2 Re(df/db^*)`` and ``2 Im(df/db^*)``.

    Random unit-norm directions keep the test sensitive to every entry.
    """
    rng = np.random.default_rng(seed)
    y = np.asarray(y, dtype=np.complex128).ravel()
    u = np.asarray(u, dtype=np.float64).ravel()
    b = np.asarray(b, dtype=np.complex128).ravel()

    a_u = soft_window_design(u, x, seg, n_len)
    r = complex(g) * (a_u @ b) - y

    grad_u = np.array([2.0 * np.real(np.vdot(r, complex(g) * (pulse_design_matrix(x, seg, n_len, k) @ b)))
                       for k in range(u.size)])
    grad_b_conj = np.conj(g) * (a_u.conj().T @ r)

    worst_u = 0.0
    for _ in range(int(n_directions)):
        d = rng.normal(size=u.size)
        d /= np.linalg.norm(d)
        fd = (_data_term(y, u + eps * d, x, seg, n_len, b, g)
              - _data_term(y, u - eps * d, x, seg, n_len, b, g)) / (2 * eps)
        worst_u = max(worst_u, abs(fd - float(grad_u @ d)))

    worst_b = 0.0
    for _ in range(int(n_directions)):
        d = rng.normal(size=b.size) + 1j * rng.normal(size=b.size)
        d /= np.linalg.norm(d)
        fd = (_data_term(y, u, x, seg, n_len, b + eps * d, g)
              - _data_term(y, u, x, seg, n_len, b - eps * d, g)) / (2 * eps)
        analytic = float(np.real(2.0 * np.vdot(grad_b_conj, d)))
        worst_b = max(worst_b, abs(fd - analytic))

    return {
        "max_fd_violation_u": worst_u,
        "max_fd_violation_b": worst_b,
        "grad_u_norm": float(np.linalg.norm(grad_u)),
        "grad_b_conj_norm": float(np.linalg.norm(grad_b_conj)),
    }


# ----------------------------------------------------------------------
# Provenance
# ----------------------------------------------------------------------
def environment_snapshot(seeds: Optional[Sequence[int]] = None) -> dict:
    """Record the environment and every seed used, for reproducibility."""
    return {
        "python": sys.version.replace("\n", " "),
        "numpy": np.__version__,
        "platform": platform.platform(),
        "machine": platform.machine(),
        "seeds": [int(s) for s in (seeds or [])],
    }


def explained_energy_reference(y: np.ndarray, x: np.ndarray, seg: Segmentation,
                               k: int, b: np.ndarray, gain_model: GainModel) -> float:
    """``explained_energy`` recomputed from the dense ``A_k`` (reference path)."""
    a_k = pulse_design_matrix(x, seg, y.size, k)
    v = a_k @ np.asarray(b, dtype=np.complex128)
    y = np.asarray(y, dtype=np.complex128)
    y_norm2 = float(np.vdot(y, y).real)
    g = (np.vdot(v, y) / np.vdot(v, v)) if gain_model is GainModel.COMPLEX else \
        max(np.vdot(v, y).real, 0.0) / np.vdot(v, v).real
    return y_norm2 - residual_direct(y, v, complex(g))


def explained_energy_matches_dense(y: np.ndarray, x: np.ndarray, seg: Segmentation,
                                   k: int, b: np.ndarray, gain_model: GainModel) -> dict:
    """Compare the block formula for ``explained`` against a dense recomputation."""
    c_k = block_correlations_at(y, x, seg, k)
    fast = explained_energy(b, c_k, pulse_energy(x), gain_model)
    dense = explained_energy_reference(y, x, seg, k, b, gain_model)
    return {
        "fast": float(fast),
        "dense": float(dense),
        "abs_diff": abs(float(fast) - float(dense)),
        "rel_diff": abs(float(fast) - float(dense)) / max(1.0, abs(float(dense))),
        "gain_model": gain_model.value,
    }
