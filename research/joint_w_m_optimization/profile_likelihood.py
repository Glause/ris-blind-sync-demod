"""Gain elimination and the full-record profile likelihood.

Derivation (PROPOSAL.md sections 2.3 and 3.1)
---------------------------------------------
With ``A_k = P_k X S`` the observation is ``y = g A_k b + w``,
``w ~ CN(0, sigma^2 I_N)``.  Dropping constants independent of ``(k, b, g)``,
the negative log-likelihood is

    L(k, b, g) = (1/sigma^2) * || y - g A_k b ||_2^2 .

**Complex gain.**  For fixed ``(k, b)`` the map ``g -> ||y - g A_k b||^2`` is a
strictly convex quadratic in ``(Re g, Im g)`` (whenever ``A_k b != 0``), so the
unique stationary point is the global minimiser:

    g*(k, b) = (A_k b)^H y / ||A_k b||_2^2 = (b^H c_k) / (b^H A_k^H A_k b),
    c_k := A_k^H y = S^H X^H P_k^H y.

Since ``P_k^H P_k = I_M`` for a legal window,

    A_k^H A_k = S^H X^H X S = diag(d_1, ..., d_B),
    d_r = sum_{i in block r} |x_i|^2,

is diagonal because the block supports of ``S`` are disjoint.  With ``|b_r| = 1``

    b^H (A_k^H A_k) b = sum_r d_r |b_r|^2 = sum_r d_r = ||x||_2^2 =: E_x,

which depends on neither ``b`` nor ``k`` **and does not require equal block
lengths**.  Substituting ``g*`` gives the profile likelihood

    ell(k, b) = ||y||^2 - |b^H c_k|^2 / E_x .

**Positive-real gain** (the frozen production generator uses
``g = 10^(SNR_dB/20) > 0``).  Now ``g >= 0`` is a half-line constraint, so

    g*(k, b) = [ Re( (A_k b)^H y ) ]_+ / ||A_k b||^2
             = [ Re(b^H c_k) ]_+ / E_x,
    ell(k, b) = ||y||^2 - [Re(b^H c_k)]_+^2 / E_x,

with ``[t]_+ = max(t, 0)``.  This is a *different* statistical model; results
for the two gain models must never be pooled in one table.

Why the full record is mandatory
--------------------------------
``||y - g P_k X S b||^2 = ||P_k^H y - g X S b||^2 + ||(I - P_k P_k^H) y||^2``.
The second term is the out-of-window noise energy.  It is independent of
``g`` and ``b`` but **depends on k**, so ranking windows by the extracted-window
residual alone is *not* equivalent to full-record ML.  ``window_only_residual``
and ``out_of_window_energy`` exist so this difference can be measured rather
than assumed away.

Conjugation convention: ``<u, v> = u^H v``; ``b^H c_k = sum_r conj(b_r) c_{k,r}``
(``np.vdot(b, c_k)``).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .model import (
    GainModel,
    block_correlations_at,
    block_energies,
    extract_window,
    num_legal_windows,
    pulse_design_matrix,
    pulse_energy,
)
from .segmentation import Segmentation

__all__ = [
    "ProfileTerms",
    "block_quadratic_form",
    "check_profile_consistency",
    "explained_energy",
    "gain_from_blocks",
    "gram_diagonal",
    "gram_matrix",
    "matched_inner_product",
    "min_residual_direct",
    "optimal_gain_direct",
    "out_of_window_energy",
    "profile_nll",
    "profile_residual_from_blocks",
    "residual_decomposition",
    "residual_direct",
    "window_only_residual",
]


# ----------------------------------------------------------------------
# Dense / direct references (slow, used to validate the algebra)
# ----------------------------------------------------------------------
def gram_matrix(x: np.ndarray, seg: Segmentation, n_len: int, k: int) -> np.ndarray:
    """Dense ``A_k^H A_k`` (reference only; costs ``O(N B^2)``).

    Since ``P_k^H P_k = I_M`` this equals ``S^H X^H X S`` and is therefore
    **independent of ``k``**.  It is exactly diagonal because distinct blocks
    have disjoint sample supports; the diagonal entries
    ``d_r = sum_{i in block r} |x_i|^2`` need not be equal when the block
    lengths differ -- only the unit-modulus weighted sum ``b^H (A_k^H A_k) b``
    is fixed, at ``E_x``.
    """
    a_k = pulse_design_matrix(x, seg, n_len, k)
    return a_k.conj().T @ a_k


def gram_diagonal(x: np.ndarray, seg: Segmentation, n_len: int, k: int) -> np.ndarray:
    """Closed-form diagonal of ``A_k^H A_k``, i.e. ``d_r = sum_{i in block r} |x_i|^2``.

    Costs ``O(M)`` and forms no dense matrix.  ``k`` is accepted for call
    symmetry with :func:`gram_matrix` but the result does not depend on it.
    """
    return block_energies(x, seg)


def block_quadratic_form(x: np.ndarray, seg: Segmentation, b: np.ndarray, n_len: int, k: int) -> float:
    """``b^H A_k^H A_k b`` computed densely; must equal ``E_x`` for ``|b_r| = 1``."""
    a_k = pulse_design_matrix(x, seg, n_len, k)
    v = a_k @ np.asarray(b, dtype=np.complex128)
    return float(np.vdot(v, v).real)


def optimal_gain_direct(v: np.ndarray, y: np.ndarray, gain_model: GainModel) -> complex:
    """``argmin_g ||y - g v||^2`` over the gain constraint set, from dense vectors.

    ``v = A_k b``.  COMPLEX: unconstrained LS.  POSITIVE_REAL: projection of the
    unconstrained solution onto ``R_{>=0}`` (the objective is ``(g - Re t)^2``
    up to constants in ``g``, with ``t = v^H y / ||v||^2``).
    """
    v = np.asarray(v, dtype=np.complex128)
    y = np.asarray(y, dtype=np.complex128)
    denom = float(np.vdot(v, v).real)
    if denom <= 0.0:
        return 0j
    inner = complex(np.vdot(v, y))
    if gain_model is GainModel.COMPLEX:
        return inner / denom
    if gain_model is GainModel.POSITIVE_REAL:
        return complex(max(inner.real, 0.0) / denom)
    raise ValueError(f"unknown gain model {gain_model!r}")


def residual_direct(y: np.ndarray, v: np.ndarray, g: complex) -> float:
    """``||y - g v||_2^2`` evaluated directly on the full record."""
    r = np.asarray(y, dtype=np.complex128) - complex(g) * np.asarray(v, dtype=np.complex128)
    return float(np.vdot(r, r).real)


def min_residual_direct(y: np.ndarray, x: np.ndarray, seg: Segmentation, k: int,
                        b: np.ndarray, gain_model: GainModel) -> float:
    """``min_g ||y - g A_k b||^2`` by dense construction -- the ground truth.

    Deliberately independent of the block/profile algebra: it builds ``A_k``
    explicitly, solves for ``g`` from the dense vectors and substitutes back.
    """
    a_k = pulse_design_matrix(x, seg, y.size, k)
    v = a_k @ np.asarray(b, dtype=np.complex128)
    g = optimal_gain_direct(v, y, gain_model)
    return residual_direct(y, v, g)


# ----------------------------------------------------------------------
# Block / profile expressions (fast, used by the solvers)
# ----------------------------------------------------------------------
def gain_from_blocks(b: np.ndarray, c_k: np.ndarray, e_x: float,
                     gain_model: GainModel) -> complex:
    """Closed-form optimal gain from ``b^H c_k`` and ``E_x``.

    Uses ``b^H A_k^H A_k b = E_x`` (proved in the module docstring), which holds
    for any block lengths as soon as ``|b_r| = 1``.
    """
    inner = complex(np.vdot(np.asarray(b, dtype=np.complex128),
                            np.asarray(c_k, dtype=np.complex128)))
    if gain_model is GainModel.COMPLEX:
        return inner / e_x
    if gain_model is GainModel.POSITIVE_REAL:
        return complex(max(inner.real, 0.0) / e_x)
    raise ValueError(f"unknown gain model {gain_model!r}")


def matched_inner_product(b: np.ndarray, c_k: np.ndarray) -> complex:
    """``b^H c_k`` (the sufficient statistic for a fixed window)."""
    return complex(np.vdot(np.asarray(b, dtype=np.complex128),
                           np.asarray(c_k, dtype=np.complex128)))


def explained_energy(b: np.ndarray, c_k: np.ndarray, e_x: float,
                     gain_model: GainModel) -> float:
    """The ``|b^H c_k|^2 / E_x`` (or ``[Re b^H c_k]_+^2 / E_x``) term.

    This is the amount of ``||y||^2`` explained by the fitted model; the
    profile residual is ``||y||^2 - explained_energy``.  Non-negative by
    construction, and monotone in the quantity that the ML search maximises.
    """
    inner = matched_inner_product(b, c_k)
    if gain_model is GainModel.COMPLEX:
        return abs(inner) ** 2 / e_x
    if gain_model is GainModel.POSITIVE_REAL:
        return max(inner.real, 0.0) ** 2 / e_x
    raise ValueError(f"unknown gain model {gain_model!r}")


def profile_residual_from_blocks(y_norm2: float, b: np.ndarray, c_k: np.ndarray,
                                e_x: float, gain_model: GainModel) -> float:
    """``ell(k, b) = ||y||^2 - explained_energy`` from pre-computed blocks."""
    return float(y_norm2) - explained_energy(b, c_k, e_x, gain_model)


def profile_nll(residual: float, sigma: float) -> float:
    """``(1/sigma^2) * residual`` -- negative log-likelihood up to constants."""
    sigma = float(sigma)
    if sigma <= 0:
        raise ValueError("sigma must be positive")
    return float(residual) / (sigma ** 2)


@dataclass(frozen=True)
class ProfileTerms:
    """Container for one ``(k, b)`` evaluation under one gain model.

    ``residual = y_norm2 - explained`` is the full-record profile residual
    ``ell(k, b)``; ``gain`` is the closed-form optimal gain for the same
    ``(k, b)``.
    """

    y_norm2: float
    e_x: float
    inner: complex
    gain: complex
    explained: float
    residual: float
    gain_model: GainModel

    @staticmethod
    def evaluate(y_norm2: float, c_k: np.ndarray, b: np.ndarray, e_x: float,
                 gain_model: GainModel) -> "ProfileTerms":
        inner = matched_inner_product(b, c_k)
        explained = explained_energy(b, c_k, e_x, gain_model)
        return ProfileTerms(
            y_norm2=float(y_norm2),
            e_x=float(e_x),
            inner=inner,
            gain=gain_from_blocks(b, c_k, e_x, gain_model),
            explained=explained,
            residual=float(y_norm2) - explained,
            gain_model=gain_model,
        )


def window_only_residual(y: np.ndarray, k: int, seg: Segmentation, b: np.ndarray,
                         x: np.ndarray, gain_model: GainModel) -> float:
    """``||P_k^H y - g X S b||^2`` minimised over ``g`` (window-only criterion).

    Equals ``||y[k:k+M]||^2 - explained_energy``.  Comparing windows with this
    quantity is *not* full-record ML because the dropped out-of-window term
    depends on ``k``.
    """
    window = extract_window(np.asarray(y, dtype=np.complex128), k, seg.M)
    window_norm2 = float(np.vdot(window, window).real)
    c_k = block_correlations_at(y, x, seg, k)
    return window_norm2 - explained_energy(b, c_k, pulse_energy(x), gain_model)


def out_of_window_energy(y: np.ndarray, k: int, m_len: int) -> float:
    """``||(I - P_k P_k^H) y||^2 = ||y||^2 - ||y[k:k+M]||^2``."""
    y = np.asarray(y, dtype=np.complex128)
    window = extract_window(y, k, m_len)
    return float(np.vdot(y, y).real - np.vdot(window, window).real)


def residual_decomposition(y: np.ndarray, x: np.ndarray, seg: Segmentation, k: int,
                           b: np.ndarray, g: complex) -> dict:
    """Verify the exact split of the full-record residual into in/out-of-window parts.

    Returns the three terms and the absolute violation of

        ||y - g P_k X S b||^2
            = ||P_k^H y - g X S b||^2 + ||(I - P_k P_k^H) y||^2 .
    """
    y = np.asarray(y, dtype=np.complex128)
    a_k = pulse_design_matrix(x, seg, y.size, k)
    v = a_k @ np.asarray(b, dtype=np.complex128)
    full = residual_direct(y, v, g)
    window = extract_window(y, k, seg.M)
    in_window = residual_direct(window, np.asarray(x, dtype=np.complex128) * (seg.matrix @ np.asarray(b, dtype=np.complex128)), g)
    outside = out_of_window_energy(y, k, seg.M)
    return {
        "full_record": full,
        "in_window": in_window,
        "out_of_window": outside,
        "violation": abs(full - (in_window + outside)),
    }


def check_profile_consistency(y: np.ndarray, x: np.ndarray, seg: Segmentation, k: int,
                              b: np.ndarray, gain_model: GainModel) -> dict:
    """Cross-check the three routes to the same profile residual.

    1. dense full-record least squares with an explicit ``A_k``;
    2. the analytic gain update evaluated on the dense vector;
    3. the block/profile formula ``||y||^2 - explained(b^H c_k)``.

    All three must agree to double precision.  Returns the three values, the
    pairwise violations and the two gain estimates.
    """
    y = np.asarray(y, dtype=np.complex128)
    n_len = y.size
    num_legal_windows(n_len, seg.M)  # validates the window range
    a_k = pulse_design_matrix(x, seg, n_len, k)
    v = a_k @ np.asarray(b, dtype=np.complex128)

    dense_residual = residual_direct(y, v, optimal_gain_direct(v, y, gain_model))
    analytic = min_residual_direct(y, x, seg, k, b, gain_model)

    c_k = block_correlations_at(y, x, seg, k)
    e_x = pulse_energy(x)
    y_norm2 = float(np.vdot(y, y).real)
    profile = profile_residual_from_blocks(y_norm2, b, c_k, e_x, gain_model)

    g_dense = optimal_gain_direct(v, y, gain_model)
    g_blocks = gain_from_blocks(b, c_k, e_x, gain_model)

    scale = max(1.0, y_norm2)
    return {
        "dense_residual": dense_residual,
        "analytic_residual": analytic,
        "profile_residual": profile,
        "gain_dense": g_dense,
        "gain_from_blocks": g_blocks,
        "violation_dense_vs_analytic": abs(dense_residual - analytic),
        "violation_analytic_vs_profile": abs(analytic - profile),
        "violation_gain": abs(g_dense - g_blocks),
        "relative_violation_profile": abs(analytic - profile) / scale,
        "e_x": e_x,
        "y_norm2": y_norm2,
        "gain_model": gain_model.value,
        "k": int(k),
        "B": int(seg.B),
    }
