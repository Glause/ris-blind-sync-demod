"""Stage 3B-R1.3: exact quantities, a true norm interval, and honest tie semantics.

This module fixes three R1.2 defects that are about *what a field claims*, not about
the search:

C -- ``certified_norm2`` had no valid interval under squared-term underflow
    R1.2 used ``sq = y.real**2 + y.imag**2`` then ``err = s * gamma(N+1)``.  That
    relative model assumes every square and every add obeys ``|fl(op)-op| <= eps|op|``,
    which is false when a square underflows: several exactly-positive squares can each
    round down or flush to zero while ``s * gamma`` stays far below the true norm.
    :func:`norm2_interval` replaces it with a genuine two-sided interval built by
    directed rounding of every square, every add and every accumulation step, so it is
    valid in the subnormal range too and needs no ``gamma`` at all.

E -- ``residual`` claimed an error it did not have
    R1.2 reported ``residual = float(y_norm2 - explained)`` and documented its
    uncertainty as ``y_norm2_abs_err`` plus one subtraction rounding.  But
    ``explained = float(explained_exact)`` is itself a rounded image of an exact
    rational, so ``|float(J*) - J*|`` -- up to half an ulp of ``J*`` -- was missing.
    :func:`residual_interval` carries all three contributions.

F -- ``gain_exact`` was a Python ``complex``
    ``complex(g_re, g_im)`` converts two ``Fraction`` values to float64, so a field
    named ``_exact`` held an inexact value.  R1.3 keeps the Fractions and exposes the
    float pair separately as a display field.

H -- ``n_tied`` meant different things on different paths
    Enumeration and the positive-real closed form return the number of *globally
    optimal sequences* for the window.  The rational phase sweep returns the
    coordinate-wise tie multiplicity *at the selected parameter t*, which is a
    different quantity and can be smaller.  R1.3 names them separately:
    ``n_optimal_sequences`` (or ``None`` when not computed) and
    ``n_tied_at_selected_parameter``.  Neither affects the window-level optimality
    proof, which compares exact rationals; both affect how a result table must be read.

The exact inner solvers themselves are R1.2's, imported unchanged: they were verified
against ``4^B`` enumeration on 137 cases with zero mismatches and are not what this
round is fixing.  Re-implementing them would create a second copy to keep in sync for
no gain.
"""
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
import math
from typing import Optional, Sequence

import numpy as np

from ..model import GainModel
from ..stage3b_r1_2.exact_rational import (
    exact_complex_window_optimum,
    exact_correlation_row,
    exact_e_x,
    exact_gain,
    exact_objective,
    exact_positive_real_window_optimum,
    exact_tightness_certificate,
)
from ..stage3b_r1_2.exact_phase_sweep import exact_complex_window_optimum_sweep
from ..stage3b_r1_2.exact_phase_sweep_accel import exact_complex_window_optimum_sweep_accel
from ..stage3b_r1_1.exact_rational import fr
from .interval_sum import (
    add_down_nonneg,
    add_up_nonneg,
    float_down,
    float_down_sat,
    float_up,
    float_up_sat,
    mul_down_nonneg,
    mul_up_nonneg,
    sum_down_nonneg,
    sum_up_nonneg,
)

__all__ = [
    "InnerResult",
    "exact_complex_window_optimum",
    "exact_correlation_row",
    "exact_e_x",
    "exact_gain",
    "exact_objective",
    "exact_positive_real_window_optimum",
    "exact_tightness_certificate",
    "norm2_interval",
    "residual_interval",
    "solve_inner",
]


@dataclass(frozen=True)
class InnerResult:
    """One window's exact inner optimum, with the two tie counts kept apart.

    ``n_optimal_sequences`` is the number of ``b in Q^B`` attaining ``J*_k``.  It is
    ``None`` when the route taken does not compute it -- the rational phase sweep
    reports the multiplicity at its selected parameter instead, and inventing a global
    count from that would be exactly the semantic conflation defect H describes.

    ``n_tied_at_selected_parameter`` is the product of the per-coordinate multiplicities
    at the chosen ``t``.  For enumeration and the positive-real closed form there is no
    parameter, so it is ``None`` and the global count is the meaningful one.
    """

    j_star: Fraction
    symbols: np.ndarray
    method: str
    n_optimal_sequences: Optional[int]
    n_tied_at_selected_parameter: Optional[int]


def solve_inner(c_exact: Sequence, e_x: Fraction, gain_model: GainModel, *,
                max_enum_B: int = 8, allow_sweep: bool = True,
                symbols_hint: Optional[np.ndarray] = None,
                sweep_impl: str = "reference",
                sweep_counters: Optional[dict] = None) -> InnerResult:
    """Exact inner optimum, choosing the cheapest route that is still a proof.

    Order for a complex gain: ``4^B`` enumeration while ``B <= max_enum_B`` (it is the
    structurally independent oracle), then the ``O(B)`` tightness certificate when the
    triangle bound is attained, then the rational phase sweep.  For a positive-real gain
    the ``O(B)`` closed form applies at any ``B`` and is used first.

    ``sweep_impl`` selects the phase-sweep implementation: ``"reference"`` (default, the
    untouched O(B^2) reference) or ``"accelerated"`` (Stage 5B-C, O(B log B), value-identical).
    The chosen route is recorded in ``InnerResult.method``.  ``sweep_counters`` is an optional
    mutable dict aggregated with the accelerated sweep's diagnostic counters (never affects
    the statistic).  Raises ``InnerNotCertified`` if every route is exhausted or disabled.
    """
    if gain_model is GainModel.POSITIVE_REAL:
        o = exact_positive_real_window_optimum(c_exact, e_x)
        return InnerResult(o.j_star, np.asarray(o.symbols, dtype=np.complex128),
                           "closed_form_positive_real", o.n_tied, None)
    if sweep_impl not in ("reference", "accelerated"):
        raise ValueError(f"illegal sweep_impl {sweep_impl!r}; choose reference|accelerated")

    B = len(list(c_exact))
    if B <= max_enum_B:
        o = exact_complex_window_optimum(c_exact, e_x, max_enum_B)
        return InnerResult(o.j_star, np.asarray(o.symbols, dtype=np.complex128),
                           "enumerated_4^B", o.n_tied, None)

    if symbols_hint is not None and exact_tightness_certificate(c_exact, symbols_hint):
        j = exact_objective(symbols_hint, c_exact, e_x, gain_model)
        # Attained triangle bound: every non-zero conj(b_r)c_r is co-directional, so
        # the only freedom is the global QPSK gauge and the zero blocks.  Count it.
        n_zero = sum(1 for p in c_exact if _is_zero_pair(p))
        return InnerResult(j, np.asarray(symbols_hint, dtype=np.complex128),
                           "tightness_certificate", 4 ** n_zero if n_zero else 1, None)

    if allow_sweep:
        if sweep_impl == "accelerated":
            local: dict = {}
            j, syms, n_local, _ = exact_complex_window_optimum_sweep_accel(
                c_exact, e_x, stats=local)
            if sweep_counters is not None:
                for ck, cv in local.items():
                    sweep_counters[ck] = sweep_counters.get(ck, 0) + cv
            return InnerResult(j, np.asarray(syms, dtype=np.complex128),
                               "exact_rational_phase_sweep_accel", None, n_local)
        j, syms, n_local, _ = exact_complex_window_optimum_sweep(c_exact, e_x)
        return InnerResult(j, np.asarray(syms, dtype=np.complex128),
                           "exact_rational_phase_sweep", None, n_local)

    raise InnerNotCertified(
        f"complex gain at B={B}: enumeration limit {max_enum_B} exceeded, triangle "
        "bound not attained, and the rational phase sweep was disabled by the caller")


class InnerNotCertified(RuntimeError):
    """No exact route to this window's inner optimum was available or enabled."""


def _is_zero_pair(p) -> bool:
    if isinstance(p, tuple):
        return p[0] == 0 and p[1] == 0
    z = complex(p)
    return z.real == 0.0 and z.imag == 0.0


# ----------------------------------------------------------------------
# C: a true interval for ||y||^2
# ----------------------------------------------------------------------
def norm2_interval(y: np.ndarray) -> tuple:
    """``(lo, hi)`` with ``lo <= ||y||^2_exact <= hi``, valid under squared underflow.

    Every square, every add and every accumulation step is directed:

        sq_lo_i = add_down(mul_down(|Re|,|Re|), mul_down(|Im|,|Im|))
        sq_hi_i = add_up  (mul_up  (|Re|,|Re|), mul_up  (|Im|,|Im|))
        lo = sum_down(sq_lo),  hi = sum_up(sq_hi)

    ``mul_down`` returns exactly 0 when a factor is 0 and otherwise steps down and
    clamps at 0, so a square that underflows contributes 0 to the lower bound -- which
    is a valid lower bound on a positive quantity -- while ``mul_up`` steps up from the
    flushed zero and therefore exceeds the exact square.  That asymmetry is the whole
    fix: R1.2's single relative ``gamma`` could not express it.

    Cost is ``O(N)`` vectorised passes, not ``O(N)`` rational operations, so it is
    microseconds rather than the 26 ms an exact ``Fraction`` norm cost at ``N = 3200``.

    Overflow returns ``(lo, +inf)`` rather than raising.  ``||y||^2`` enters only the
    *reported* residual, never a pruning decision or the verdict, so refusing the whole
    optimality proof because a reported quantity exceeds binary64 would be over-strict:
    a record with two cancelling ``1e308`` samples has a perfectly well-defined optimum
    and an unrepresentable norm.  The interval ``[lo, inf)`` is honest about that, and
    the caller reports it as such.
    """
    y = np.asarray(y, dtype=np.complex128).ravel()
    if y.size == 0:
        raise ValueError("cannot take the norm of an empty record")
    if not np.all(np.isfinite(y.view(np.float64))):
        raise ValueError("y contains NaN or Inf; no finite norm interval exists")
    re = np.abs(y.real)
    im = np.abs(y.imag)
    with np.errstate(over="ignore", under="ignore"):
        lo_terms = add_down_nonneg(mul_down_nonneg(re, re), mul_down_nonneg(im, im))
        hi_terms = add_up_nonneg(mul_up_nonneg(re, re), mul_up_nonneg(im, im))
        # sum_*_nonneg sums along axis 0, so the N per-sample terms must be a column
        # (N, 1).  Passing the flat (N,) array would be read as ONE term of length N and
        # return the first sample instead of the sum -- a bug this shape comment exists
        # to prevent, caught by the direction assertion in the test-suite.
        lo = float(sum_down_nonneg(lo_terms[:, None])[0])
        hi = float(sum_up_nonneg(hi_terms[:, None])[0])
    return lo, hi


# ----------------------------------------------------------------------
# E: residual and profile likelihood with every error contribution
# ----------------------------------------------------------------------
def residual_interval(y_norm2_lo: float, y_norm2_hi: float,
                      j_star_exact: Fraction) -> dict:
    """Interval for ``residual = ||y||^2 - J*`` and for ``profile_likelihood = -residual``.

    Three contributions, all carried:

    1. the norm interval ``[y_lo, y_hi]`` from :func:`norm2_interval`;
    2. ``J*`` is an **exact rational**, so it contributes no uncertainty of its own --
       but the *reported* float ``explained`` does, and that is tracked separately as
       ``explained_abs_err = |float(J*) - J*|``;
    3. one subtraction rounding, covered by stepping the endpoints outward.

    R1.2 documented only (1) plus (3) and omitted the rounding of ``float(J*)``, which
    is up to half an ulp of ``J*`` -- the same order as the norm error it did carry.
    """
    j_lo = float_down_sat(j_star_exact)
    j_hi = float_up_sat(j_star_exact)
    try:
        j_float = float(j_star_exact)
    except OverflowError:
        j_float = math.inf
    explained_err = (abs(Fraction(j_float) - j_star_exact)
                     if math.isfinite(j_float) else Fraction(0))
    # Shift the norm interval by the EXACT J*, not by its saturated float image.
    # Subtracting two saturated infinities gives NaN, which is not an interval at all;
    # and since J* is known exactly there is no reason to introduce its rounding here.
    # residual = ||y||^2 - J*, so the interval is the norm interval translated by an
    # exact rational, with each endpoint rounded outward once.
    if math.isfinite(y_norm2_lo):
        r_lo = float_down_sat(Fraction(y_norm2_lo) - j_star_exact)
    else:
        r_lo = -math.inf
    if math.isfinite(y_norm2_hi):
        r_hi = float_up_sat(Fraction(y_norm2_hi) - j_star_exact)
    else:
        r_hi = math.inf
    with np.errstate(over="ignore", invalid="ignore"):
        midpoint = (y_norm2_lo + y_norm2_hi) / 2.0
    return {
        "residual_lo": r_lo,
        "residual_hi": r_hi,
        # When either end is unbounded no finite point estimate exists; reporting inf is
        # honest, inventing a midpoint from a finite lower bound is not.
        "residual_float": ((midpoint - j_float)
                           if (np.isfinite(midpoint) and math.isfinite(j_float))
                           else math.inf),
        "profile_likelihood_lo": -r_hi,
        "profile_likelihood_hi": -r_lo,
        "explained_float": j_float,
        # When J* itself is unrepresentable the float image carries no finite error
        # bound; the exact value is still reported losslessly as a string.
        "explained_abs_err": float(explained_err) if math.isfinite(j_float) else math.inf,
        "j_star_lower": j_lo,
        "j_star_upper": j_hi,
        "norm_interval_unbounded": not math.isfinite(y_norm2_hi),
        "objective_unrepresentable": not math.isfinite(j_float),
    }
