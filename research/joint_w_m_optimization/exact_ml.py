"""Exact full-record profile-ML solver over all legal windows.

Combining ``profile_likelihood.py`` and ``phase_sweep.py``, the joint maximum
likelihood estimate over the integer window start ``k``, the QPSK block sequence
``b`` and the scalar gain ``g`` is obtained *without any iteration*:

    COMPLEX gain
        (k*, b*) = argmax_{k, b in Q^B} |b^H c_k|^2 / E_x,
        c_k = S^H X^H P_k^H y,   E_x = ||x||_2^2,
        g* = (b*^H c_{k*}) / E_x,
        ell(k*, b*) = ||y||^2 - |b*^H c_{k*}|^2 / E_x.

    POSITIVE_REAL gain
        (k*, b*) = argmax_{k, b in Q^B} [Re(b^H c_k)]_+^2 / E_x,
        g* = [Re(b*^H c_{k*})]_+ / E_x,
        ell(k*, b*) = ||y||^2 - [Re(b*^H c_{k*})]_+^2 / E_x.

Because ``E_x`` and ``||y||^2`` do not depend on ``k``, ranking windows by the
profile residual is the same as ranking them by the explained energy
``explained(k) = max_b ...`` above.  The explained energy is what this module
computes for every legal ``k``; the window-only residual
``||y[k:k+M]||^2 - explained(k)`` is a *different* criterion and is not used
here (see PROPOSAL.md section 2.3).

For the complex gain model the inner maximisation over ``b`` is solved exactly
by ``exact_phase_sweep`` in ``O(B log B)``; for the positive-real gain model it
is separable and closed form in ``O(B)``.  The whole sweep therefore costs

    O(L M)   for the block correlations  +  O(L B log B)  for the phase sweeps,

with ``L = N - M + 1``.  No dense ``A_k``, no copied sliding-window matrix and
no dense ``N x M`` window variable is ever formed.

Global optimality claim (and its exact scope)
---------------------------------------------
Scanning **all** legal ``k`` and solving the ``b`` subproblem **exactly** at
each of them yields a global maximiser of the discrete profile likelihood under
the stated model: single pulse, white complex Gaussian noise, one unknown common
scalar gain, i.i.d. uniform QPSK blocks (``alpha = 0``), and known ``x``, ``S``
and block boundaries.  It says nothing about model mismatch, about
``alpha > 0`` priors, or about any iterative heuristic.  When the candidate set
is restricted through ``k_candidates`` the result is the exact optimum *of that
candidate set* and no global claim is made.

Determinism: ties over ``k`` resolve to the smallest ``k``; ties over ``b``
follow ``phase_sweep`` (alphabet order ``1, j, -1, -j``); for the complex model
the reported ``symbols`` are gauge-fixed to ``b_1 = 1`` with the gain
co-rotated, for the positive-real model **no gauge** is applied because
``g >= 0`` pins the phase.
"""
from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Optional, Sequence

import numpy as np

from .model import (
    GainModel,
    block_correlations,
    block_correlations_at,
    num_legal_windows,
    pulse_design_matrix,
    pulse_energy,
)
from .phase_sweep import apply_gauge, exact_phase_sweep, max_positive_real
from .profile_likelihood import optimal_gain_direct, residual_direct
from .segmentation import Segmentation

__all__ = [
    "ExactMLResult",
    "WindowSolution",
    "exhaustive_full_record_ml",
    "exact_ml_full_window",
    "solve_window",
    "window_explained_energy",
]


@dataclass(frozen=True)
class WindowSolution:
    """Exact solution of the discrete modulation subproblem at one window."""

    explained: float
    """``max_b`` of the gain-profiled explained energy at this ``k``."""

    symbols_raw: np.ndarray
    """Optimal ``b`` before any gauge transformation."""

    symbols: np.ndarray
    """Gauge-fixed ``b`` (``b_1 = 1``) for COMPLEX; identical to raw for POSITIVE_REAL."""

    gain: complex
    """Closed-form optimal gain paired with ``symbols_raw``.

    COMPLEX: ``g* = b_raw^H c_k / E_x``.  POSITIVE_REAL:
    ``g* = [Re(b_raw^H c_k)]_+ / E_x`` (a non-negative real number).
    """

    gain_gauged: complex
    """Gain paired with the gauge-fixed ``symbols``.

    COMPLEX: ``g* * b_raw[0]``, so ``gain_gauged * symbols == gain * symbols_raw``
    and the reconstructed signal is identical.  POSITIVE_REAL: equal to ``gain``
    because ``g >= 0`` admits no global QPSK rotation.
    """

    phi: Optional[float]
    """Optimal sweep phase (COMPLEX only, ``None`` for POSITIVE_REAL)."""

    gauge_rotation: complex
    """``q = conj(b_raw[0])`` for COMPLEX, ``1`` for POSITIVE_REAL."""

    inner: complex
    """``b_raw^H c_k``."""


def solve_window(c_k: np.ndarray, e_x: float, gain_model: GainModel) -> WindowSolution:
    """Solve ``max_{b in Q^B}`` of the explained energy for one window.

    ``explained = |b^H c_k|^2 / E_x`` for COMPLEX and
    ``explained = [Re(b^H c_k)]_+^2 / E_x`` for POSITIVE_REAL.
    """
    c_k = np.asarray(c_k, dtype=np.complex128).ravel()
    if gain_model is GainModel.COMPLEX:
        sweep = exact_phase_sweep(c_k)
        explained = sweep.value ** 2 / e_x
        b_raw = sweep.symbols
        b_gauge, _ = apply_gauge(b_raw, None)
        gain = sweep.gain(e_x)
        return WindowSolution(
            explained=float(explained),
            symbols_raw=b_raw,
            symbols=b_gauge,
            gain=gain,
            gain_gauged=gain * complex(b_raw[0]),
            phi=sweep.phi,
            gauge_rotation=complex(np.conj(b_raw[0])),
            inner=sweep.inner,
        )
    if gain_model is GainModel.POSITIVE_REAL:
        res = max_positive_real(c_k)
        explained = res.value ** 2 / e_x
        gain = complex(res.value / e_x)
        # g >= 0 admits no global QPSK rotation: report the raw symbols.
        return WindowSolution(
            explained=float(explained),
            symbols_raw=res.symbols,
            symbols=res.symbols,
            gain=gain,
            gain_gauged=gain,
            phi=None,
            gauge_rotation=complex(1.0),
            inner=complex(np.vdot(res.symbols, c_k)),
        )
    raise ValueError(f"unknown gain model {gain_model!r}")


def window_explained_energy(y: np.ndarray, x: np.ndarray, seg: Segmentation,
                            gain_model: GainModel, *,
                            k_candidates: Optional[Sequence[int]] = None,
                            keep_solutions: bool = False):
    """Explained energy ``max_b ...`` for every legal window start.

    Returns ``(explained, ks, solutions)`` where ``explained`` is a length-``len(ks)``
    float array, ``ks`` the window starts actually evaluated, and ``solutions``
    either ``None`` or the list of :class:`WindowSolution` (kept only on request
    to avoid an ``O(L B)`` allocation).
    """
    y = np.asarray(y, dtype=np.complex128).ravel()
    L = num_legal_windows(y.size, seg.M)
    e_x = pulse_energy(x)
    if e_x <= 0:
        raise ValueError("reference pulse has zero energy")

    if k_candidates is None:
        ks = np.arange(L)
    else:
        ks = np.asarray(list(k_candidates), dtype=np.intp)
        if ks.size and (ks.min() < 0 or ks.max() > L - 1):
            raise ValueError(f"window starts must lie in [0, {L - 1}]")

    explained = np.empty(ks.size, dtype=np.float64)
    solutions: Optional[list[WindowSolution]] = [] if keep_solutions else None

    if ks.size > 0 and ks.size == L and ks[0] == 0 and np.all(np.diff(ks) == 1):
        # Full contiguous scan: one batched correlation pass, O(L M).
        all_c = block_correlations(y, x, seg)
        for i in range(ks.size):
            sol = solve_window(all_c[i], e_x, gain_model)
            explained[i] = sol.explained
            if solutions is not None:
                solutions.append(sol)
    else:
        for i, k in enumerate(ks):
            c_k = block_correlations_at(y, x, seg, int(k))
            sol = solve_window(c_k, e_x, gain_model)
            explained[i] = sol.explained
            if solutions is not None:
                solutions.append(sol)

    return explained, ks, solutions


@dataclass(frozen=True)
class ExactMLResult:
    """Exact full-record profile-ML estimate over the scanned window set."""

    k: int
    symbols: np.ndarray
    symbols_raw: np.ndarray
    gain: complex
    gain_gauged: complex
    gain_model: GainModel
    explained: float
    residual: float
    profile_nll: float
    y_norm2: float
    e_x: float
    phi: Optional[float]
    gauge_rotation: complex
    inner: complex
    window_starts: np.ndarray
    window_explained: np.ndarray
    n_windows_scanned: int
    n_tied_windows: int
    n_blocks: int
    elapsed_s: float

    @property
    def profile_likelihood(self) -> float:
        """``-ell`` (higher is better); ``ell`` is the profile residual."""
        return -self.residual


def exact_ml_full_window(y: np.ndarray, x: np.ndarray, seg: Segmentation,
                         gain_model: GainModel, *, sigma: float = 1.0,
                         k_candidates: Optional[Sequence[int]] = None) -> ExactMLResult:
    """Exact joint ML over ``(k, b, g)`` on the full received record.

    Scans every legal window start unless ``k_candidates`` restricts the set.
    ``sigma`` only rescales the reported ``profile_nll``; it cannot change the
    argmax because the noise is white.
    """
    started = time.perf_counter()
    y = np.asarray(y, dtype=np.complex128).ravel()
    e_x = pulse_energy(x)
    y_norm2 = float(np.vdot(y, y).real)

    explained, ks, solutions = window_explained_energy(
        y, x, seg, gain_model, k_candidates=k_candidates, keep_solutions=True)
    if explained.size == 0:
        raise ValueError("no window candidate to evaluate")
    if solutions is None:  # pragma: no cover - keep_solutions=True above
        raise RuntimeError("internal error: window solutions were not retained")

    best_index = int(np.argmax(explained))          # first maximum -> smallest k
    n_tied = int(np.count_nonzero(explained == explained[best_index]))
    best = solutions[best_index]

    residual = y_norm2 - best.explained
    elapsed = time.perf_counter() - started

    return ExactMLResult(
        k=int(ks[best_index]),
        symbols=best.symbols,
        symbols_raw=best.symbols_raw,
        gain=best.gain,
        gain_gauged=best.gain_gauged,
        gain_model=GainModel(gain_model),
        explained=float(best.explained),
        residual=float(residual),
        profile_nll=float(residual) / (float(sigma) ** 2),
        y_norm2=y_norm2,
        e_x=float(e_x),
        phi=best.phi,
        gauge_rotation=best.gauge_rotation,
        inner=best.inner,
        window_starts=ks,
        window_explained=explained,
        n_windows_scanned=int(ks.size),
        n_tied_windows=n_tied,
        n_blocks=int(seg.B),
        elapsed_s=elapsed,
    )


def exhaustive_full_record_ml(y: np.ndarray, x: np.ndarray, seg: Segmentation,
                              gain_model: GainModel, *,
                              k_candidates: Optional[Sequence[int]] = None,
                              ) -> dict:
    """Reference: exhaustive ``(k, b)`` search with dense ``A_k`` and direct LS.

    Completely independent of the block/profile algebra: for every pair it builds
    ``A_k = P_k X S`` densely, forms ``v = A_k b``, minimises ``||y - g v||^2``
    over the gain constraint set from the dense vectors and substitutes back.
    Costs ``O(L 4^B N)`` and exists **only** to validate the fast solvers on
    tiny configurations.  Ties resolve to the smallest residual, then the
    smallest ``k``, then the lexicographically first ``b``.
    """
    import itertools

    from .model import QPSK_ALPHABET

    y = np.asarray(y, dtype=np.complex128).ravel()
    L = num_legal_windows(y.size, seg.M)
    ks = list(range(L)) if k_candidates is None else [int(k) for k in k_candidates]
    y_norm2 = float(np.vdot(y, y).real)

    best = {"residual": np.inf, "k": None, "b": None, "gain": None}
    n_pairs = 0
    for k in ks:
        a_k = pulse_design_matrix(x, seg, y.size, int(k))
        for indices in itertools.product(range(QPSK_ALPHABET.size), repeat=seg.B):
            b = QPSK_ALPHABET[list(indices)]
            v = a_k @ b
            g = optimal_gain_direct(v, y, gain_model)
            residual = residual_direct(y, v, g)
            n_pairs += 1
            if residual < best["residual"]:
                best = {"residual": residual, "k": int(k), "b": b, "gain": g}

    return {
        "k": best["k"],
        "b": best["b"],
        "gain": best["gain"],
        "residual": float(best["residual"]),
        "explained": float(y_norm2 - best["residual"]),
        "y_norm2": y_norm2,
        "gain_model": gain_model.value,
        "n_windows": len(ks),
        "n_pairs_evaluated": n_pairs,
    }
