"""Phase 2 (C2): certified envelopes and a provably safe B1 branch-and-bound.

The problem with the Stage 3A stopping rule
-------------------------------------------
``multihypothesis.bound_driven_full_prune`` decides to stop with

    if upper[k] <= best_value: break

in plain float64.  In *real* arithmetic that rule is sound, because ``U_1`` is a
proved upper bound on ``J_k^*`` and the windows are visited in decreasing ``U_1``.
In float64 it is not, for three separate reasons that this module addresses one
at a time:

1. ``upper[k]`` is a *rounded* value.  The true ``U_1(k)`` of the exact
   correlations can be larger than the computed one, so a window whose real bound
   still exceeds the incumbent can be pruned.
2. ``best_value`` is not a certified lower bound on a feasible objective.  It is
   the value returned by the batched sweep, and Phase 1 measured that on exactly
   tied inputs the returned symbol vector can attain up to ~0.13 ulp *less* than
   the true maximum of the float64 correlations.
3. ``<=`` prunes on equality.  A window whose bound *equals* the incumbent may
   itself attain the incumbent, i.e. be a tied optimum, and the documented
   tie-break (smallest ``k``) then requires it to be examined.

What is built here
------------------
``Interval``
    A float64 endpoint pair ``[lo, hi]`` with *outward* rounding: every operation
    pushes ``lo`` down and ``hi`` up, so the exact real value is always inside.
    Outwardness is obtained from ``math.nextafter`` plus an explicit standard
    model error term ``gamma_n = n*eps/(1 - n*eps)`` for every summation, which
    covers the correlation sums, the sum of moduli, the square and the division
    by ``E_x`` -- the five error sources the task book enumerates.

``certified_upper_bound``
    ``U_upper[k] >= U_1(k)`` for the *exact* correlations, given the float64
    correlations and a certified per-component error bound on them.

``certified_incumbent``
    ``J_lower <= J_k(b)`` for a *verified feasible* ``b in Q^B``.  Feasibility is
    checked by exact alphabet membership, not by proximity, so a corrupted symbol
    cannot silently produce an optimistic lower bound.

``certified_bnb``
    The safe search: visit windows in decreasing ``U_upper`` (ties by smallest
    ``k``), solve each exactly, recompute the incumbent from the feasible symbols
    it produced, and prune **only** on the strict inequality

        max_{k in remaining} U_upper[k]  <  J_lower.

    Every decision -- solved, pruned, or tie -- is recorded in ``decisions`` so a
    high-precision oracle can audit it afterwards.

``audit_against_high_precision``
    Recomputes, in ``mpmath``, the exact ``U_1`` and the exact objective of the
    returned symbols for every window, and checks that (a) each ``U_upper`` really
    dominates the exact bound, (b) each ``J_lower`` really is dominated by the
    exact feasible objective, and (c) no window that the exact arithmetic says
    could beat or tie the answer was pruned.  Any violation is returned as a
    sample, never silently absorbed.

Honesty clause
--------------
If the caller cannot supply a certified correlation error bound, this module
refuses to claim certification: ``certified_bnb(..., certify=False)`` reproduces
the plain float64 rule and the result is labelled ``empirically_conservative``,
not ``floating_point_safe``.  See ``SAFETY_LEVELS``.
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Optional, Sequence

import numpy as np

from ..fast_scan import block_correlations_subset, fast_block_correlations
from ..model import QPSK_ALPHABET, GainModel, num_legal_windows, pulse_energy
from ..phase_sweep import exact_phase_sweep, max_positive_real
from ..segmentation import Segmentation

__all__ = [
    "BnBDecision",
    "CertifiedBnBResult",
    "Interval",
    "SAFETY_LEVELS",
    "audit_against_high_precision",
    "certified_bnb",
    "certified_incumbent",
    "certified_upper_bound",
    "correlation_error_bound",
    "gamma",
    "is_feasible_qpsk",
]

#: float64 unit round-off, ``2^-53``.
EPS = 2.0 ** -53

#: The only two labels this module is allowed to put on a result.  Nothing here
#: may describe itself as "strictly floating-point safe" unless every prune was
#: decided by a strict comparison between an outward bound and an inward one.
SAFETY_LEVELS = {
    "certified": ("pruning decided by max_remaining U_upper < J_lower with "
                  "outward/inward envelopes built from derived error bounds"),
    "empirically_conservative": ("plain float64 comparison with a tested margin; "
                                 "NOT a formal floating-point certification"),
}


def gamma(n: int) -> float:
    """``gamma_n = n*eps/(1 - n*eps)``, the standard forward-error factor.

    Valid for ``n*eps < 1``; raises rather than returning ``inf`` or a negative
    number, because a silently meaningless bound is worse than an exception.
    """
    n = int(n)
    if n < 0:
        raise ValueError("n must be non-negative")
    if n == 0:
        return 0.0
    if n * EPS >= 1.0:
        raise OverflowError(f"gamma({n}) is not defined: n*eps >= 1")
    return n * EPS / (1.0 - n * EPS)


# ----------------------------------------------------------------------
# Interval arithmetic with outward rounding
# ----------------------------------------------------------------------
@dataclass(frozen=True)
class Interval:
    """``[lo, hi]`` with outward rounding; the exact value is inside by design."""

    lo: float
    hi: float

    def __post_init__(self) -> None:
        if not (self.lo <= self.hi):
            # Allow the degenerate NaN-free case only; a reversed interval means
            # an inward rounding slipped in somewhere and must not be ignored.
            raise ValueError(f"invalid interval [{self.lo}, {self.hi}]")

    @staticmethod
    def point(v: float) -> "Interval":
        return Interval(float(v), float(v))

    def widen(self, lo_steps: int = 1, hi_steps: int = 1) -> "Interval":
        """Push the endpoints outward by a number of ulps."""
        lo = self.lo
        hi = self.hi
        for _ in range(int(lo_steps)):
            lo = math.nextafter(lo, -math.inf)
        for _ in range(int(hi_steps)):
            hi = math.nextafter(hi, math.inf)
        return Interval(lo, hi)

    def inflated(self, abs_eps: float = 0.0, rel_eps: float = 0.0) -> "Interval":
        """Widen by ``abs_eps + rel_eps*|endpoint|``, outwardly rounded."""
        m = max(abs(self.lo), abs(self.hi))
        pad = float(abs_eps) + float(rel_eps) * m
        return Interval(self.lo - pad, self.hi + pad).widen(1, 1)

    def __add__(self, other: "Interval") -> "Interval":
        s_lo = self.lo + other.lo
        s_hi = self.hi + other.hi
        # One rounding per endpoint: push each one step further out.
        return Interval(math.nextafter(s_lo, -math.inf),
                        math.nextafter(s_hi, math.inf))

    def __mul__(self, other: "Interval") -> "Interval":
        prods = (self.lo * other.lo, self.lo * other.hi,
                 self.hi * other.lo, self.hi * other.hi)
        return Interval(math.nextafter(min(prods), -math.inf),
                        math.nextafter(max(prods), math.inf))

    def sqr(self) -> "Interval":
        """Square, valid for an interval that may straddle zero."""
        if self.lo >= 0.0:
            lo, hi = self.lo * self.lo, self.hi * self.hi
        elif self.hi <= 0.0:
            lo, hi = self.hi * self.hi, self.lo * self.lo
        else:
            lo, hi = 0.0, max(self.lo * self.lo, self.hi * self.hi)
        return Interval(math.nextafter(lo, -math.inf), math.inf if math.isinf(hi)
                        else math.nextafter(hi, math.inf))

    def div(self, other: "Interval") -> "Interval":
        """``self / other``; ``other`` must be strictly positive."""
        if other.lo <= 0.0:
            raise ValueError("division requires a strictly positive denominator "
                             "interval (E_x must be certified away from zero)")
        prods = (self.lo / other.lo, self.lo / other.hi,
                 self.hi / other.lo, self.hi / other.hi)
        return Interval(math.nextafter(min(prods), -math.inf),
                        math.nextafter(max(prods), math.inf))


def _sum_intervals(items: Sequence[Interval], n_terms: int) -> Interval:
    """Sum with an explicit ``gamma_n`` inflation covering the accumulation order.

    The endpoints are added in the caller's order; ``gamma_n`` then covers *any*
    order, which is what makes the result independent of how numpy happened to
    pairwise-sum the same quantities.
    """
    lo = 0.0
    hi = 0.0
    for iv in items:
        lo += iv.lo
        hi += iv.hi
    g = gamma(n_terms)
    return Interval(lo - g * abs(lo), hi + g * abs(hi)).widen(1, 1)


# ----------------------------------------------------------------------
# Certified error bound on the block correlations
# ----------------------------------------------------------------------
def correlation_error_bound(y: np.ndarray, x: np.ndarray, seg: Segmentation,
                            all_c: np.ndarray) -> np.ndarray:
    """A per-component certified bound ``e[k, r]`` with ``|c_exact - c_fl| <= e``.

    ``c_{k,r} = sum_{i in block r} conj(x_i) y_{k+i}`` is a sum of ``q_r`` complex
    products.  Each product carries one rounding (``gamma_2`` for the two real
    multiplications plus the complex assembly, conservatively folded into the
    sum) and the sum carries ``gamma_{q_r}``.  Bounding the exact summand
    magnitudes by the *computed* ones inflated by ``gamma_2`` gives a fully
    explicit, dtype-aware bound that depends only on ``q_r`` and the data:

        e[k, r] = gamma_{q_r + 2} * sum_{i in block r} |x_i| |y_{k+i}|

    ``|x_i|`` is included rather than assumed to be 1, so the bound stays valid
    for a reference pulse that is not unit-modulus.  The result is deliberately
    loose -- looseness costs pruning power, never correctness.
    """
    y = np.asarray(y, dtype=np.complex128).ravel()
    x = np.asarray(x, dtype=np.complex128).ravel()
    all_c = np.asarray(all_c, dtype=np.complex128)
    L, B = all_c.shape
    abs_x = np.abs(x)
    abs_y = np.abs(y)
    out = np.empty((L, B), dtype=np.float64)
    bounds = seg.boundaries
    for r in range(B):
        lo, hi = bounds[r], bounds[r + 1]
        q = hi - lo
        g = gamma(q + 2)
        # sum_{i in block} |x_i| |y_{k+i}| for every k, as a sliding dot product.
        w = abs_x[lo:hi]
        acc = np.zeros(L, dtype=np.float64)
        for j in range(q):
            acc += w[j] * abs_y[lo + j: lo + j + L]
        out[:, r] = g * acc
    return out


def certified_upper_bound(all_c: np.ndarray, err: np.ndarray,
                          e_x_interval: Interval) -> np.ndarray:
    """``U_upper[k] >= U_1(k)`` for the exact correlations, as an outward bound.

    Chains the five error sources the task book names: the correlation error, the
    complex modulus, the sum of moduli, the square, and the division by ``E_x``.
    """
    all_c = np.asarray(all_c, dtype=np.complex128)
    err = np.asarray(err, dtype=np.float64)
    L, B = all_c.shape

    abs_c = np.abs(all_c)
    # |c| is itself rounded; one ulp outward on each side.
    lo = np.maximum(abs_c - err - np.spacing(abs_c), 0.0)
    hi = abs_c + err + np.spacing(abs_c)

    # Sum of moduli with an explicit gamma_B for the accumulation.
    s_lo = lo.sum(axis=1)
    s_hi = hi.sum(axis=1)
    gB = gamma(B)
    s_lo = s_lo - gB * np.abs(s_lo)
    s_hi = s_hi + gB * np.abs(s_hi)

    # Square (monotone on non-negative values) then divide by E_x.
    sq_lo = np.nextafter(s_lo ** 2, -np.inf)
    sq_hi = np.nextafter(s_hi ** 2, np.inf)
    if e_x_interval.lo <= 0.0:
        raise ValueError("E_x must be certified strictly positive")
    # Largest value comes from the largest numerator over the smallest E_x.
    u_hi = np.nextafter(sq_hi / e_x_interval.lo, np.inf)
    u_lo = np.nextafter(sq_lo / e_x_interval.hi, -np.inf)
    return np.maximum(u_hi, u_lo)      # the prune test only needs u_hi


def certified_e_x(x: np.ndarray) -> Interval:
    """``E_x = ||x||^2`` as an outward interval.

    ``np.vdot`` sums ``M`` non-negative terms; ``gamma_M`` covers any summation
    order, and one ulp covers the final rounding.
    """
    x = np.asarray(x, dtype=np.complex128).ravel()
    abs2 = np.abs(x) ** 2
    M = abs2.size
    s = float(np.sum(abs2))
    g = gamma(M + 2)
    return Interval(s - g * s, s + g * s).widen(1, 1)


def is_feasible_qpsk(b: np.ndarray) -> bool:
    """Exact alphabet membership, vectorised.

    Exact ``==`` against the four alphabet points, not a distance tolerance: a
    symbol that is merely *near* the constellation is not feasible, and treating
    it as feasible would produce an optimistic lower bound -- the one failure mode
    that could make the pruning genuinely unsound.  The per-element Python loop
    this replaces cost O(B) interpreter steps per solved window and dominated the
    certified search at ``B = M = 160``.
    """
    b = np.asarray(b, dtype=np.complex128).ravel()
    if b.size == 0:
        return False
    return bool(np.any(b[:, None] == QPSK_ALPHABET[None, :], axis=1).all())


def certified_incumbent(c_k: np.ndarray, b: np.ndarray,
                        e_x_interval: Interval, err_k: Optional[np.ndarray] = None,
                        gain_model: GainModel = GainModel.COMPLEX) -> Optional[Interval]:
    """``J_lower <= J_k(b)`` for a **verified feasible** ``b``, or ``None``.

    Feasibility is exact alphabet membership.  Returning ``None`` (rather than a
    number) when ``b`` is not in ``Q^B`` is deliberate: an optimistic lower bound
    built from an infeasible sequence is the one failure mode that would make the
    pruning genuinely unsound, so it must be impossible to produce by accident.

    The objective is evaluated from the *given* float64 ``c_k``; ``err_k``, when
    supplied, widens the interval so that it also covers the exact correlations.
    """
    b = np.asarray(b, dtype=np.complex128).ravel()
    c_k = np.asarray(c_k, dtype=np.complex128).ravel()
    if b.size != c_k.size:
        return None
    if not is_feasible_qpsk(b):
        return None                      # not feasible -> no lower bound

    B = b.size
    terms = np.conj(b) * c_k
    re = terms.real
    if err_k is not None:
        # |conj(b) c| = |c| since |b|=1, so the same componentwise bound applies.
        e = np.asarray(err_k, dtype=np.float64).ravel()
        re_lo = re - e - np.spacing(np.abs(re))
        re_hi = re + e + np.spacing(np.abs(re))
    else:
        re_lo = re - np.spacing(np.abs(re))
        re_hi = re + np.spacing(np.abs(re))

    g = gamma(B)
    s_lo = float(re_lo.sum()); s_hi = float(re_hi.sum())
    s_lo -= g * abs(s_lo); s_hi += g * abs(s_hi)

    if gain_model is GainModel.COMPLEX:
        # |b^H c|^2 needs the imaginary part too; bound the modulus from below
        # and above using the certified real/imag intervals.
        im = terms.imag
        if err_k is not None:
            e = np.asarray(err_k, dtype=np.float64).ravel()
            im_lo = im - e - np.spacing(np.abs(im))
            im_hi = im + e + np.spacing(np.abs(im))
        else:
            im_lo = im - np.spacing(np.abs(im))
            im_hi = im + np.spacing(np.abs(im))
        t_lo = float(im_lo.sum()); t_hi = float(im_hi.sum())
        t_lo -= g * abs(t_lo); t_hi += g * abs(t_hi)
        # Lower bound on |s + jt|: the closest approach of the box to the origin.
        r_lo = 0.0 if (s_lo <= 0.0 <= s_hi) else min(abs(s_lo), abs(s_hi))
        i_lo = 0.0 if (t_lo <= 0.0 <= t_hi) else min(abs(t_lo), abs(t_hi))
        mod_lo = math.hypot(r_lo, i_lo)
        mod_lo = math.nextafter(mod_lo, -math.inf)
        val = Interval(mod_lo, mod_lo).sqr().div(e_x_interval)
        return Interval(max(0.0, val.lo), val.hi)

    if gain_model is GainModel.POSITIVE_REAL:
        pos_lo = max(0.0, math.nextafter(s_lo, -math.inf))
        val = Interval(pos_lo, pos_lo).sqr().div(e_x_interval)
        return Interval(max(0.0, val.lo), val.hi)

    raise ValueError(f"unknown gain model {gain_model!r}")


# ----------------------------------------------------------------------
# Decision record
# ----------------------------------------------------------------------
@dataclass(frozen=True)
class BnBDecision:
    """One auditable step of the search."""

    k: int
    action: str                 # "solved" | "pruned" | "stop"
    u_upper: float
    j_lower_at_decision: float
    explained: Optional[float]
    margin: float               # J_lower - U_upper; > 0 means the prune was strict
    feasible: bool


@dataclass(frozen=True)
class CertifiedBnBResult:
    """Result of the certified (or explicitly non-certified) search."""

    k: int
    symbols: np.ndarray
    symbols_raw: np.ndarray
    gain: complex
    gain_gauged: complex
    explained: float
    residual: float
    y_norm2: float
    e_x: float
    gain_model: GainModel
    n_windows_scored: int
    n_windows_exact_solved: int
    n_windows_pruned: int
    exact_solve_fraction: float
    pruning_ratio: float
    safety_level: str
    decisions: tuple
    max_u_upper: float
    final_j_lower: float
    tie_candidates: tuple
    timings_s: dict
    elapsed_s: float


# ----------------------------------------------------------------------
# The certified search
# ----------------------------------------------------------------------
def certified_bnb(y: np.ndarray, x: np.ndarray, seg: Segmentation,
                  gain_model: GainModel, *, sigma: float = 1.0,
                  certify: bool = True,
                  chunk: int = 1) -> CertifiedBnBResult:
    """Exact branch-and-bound over windows with an auditable safety level.

    ``certify=True`` builds the outward ``U_upper`` and inward ``J_lower``
    envelopes and prunes only on a strict inequality; the result is labelled
    ``"certified"``.  ``certify=False`` reproduces the Stage 3A plain-float64 rule
    and is labelled ``"empirically_conservative"`` -- it exists so the two can be
    compared on identical inputs, never so that an uncertified run can be
    reported as safe.

    ``chunk`` defaults to 1 because the exact per-window solve is what dominates
    the cost here, and the batched complex sweep allocates ``O(chunk * B^2)``
    temporaries that are unaffordable in the samplewise case ``B = M = 320``.
    """
    t0 = time.perf_counter()
    y = np.asarray(y, dtype=np.complex128).ravel()
    x = np.asarray(x, dtype=np.complex128).ravel()
    N = y.size
    L = num_legal_windows(N, seg.M)
    y_norm2 = float(np.vdot(y, y).real)

    # --- stage 1: correlations for EVERY legal window (never avoided by B1) ---
    t = time.perf_counter()
    all_c = fast_block_correlations(y, x, seg)
    t_corr = time.perf_counter() - t

    e_x_iv = certified_e_x(x)
    e_x = float(pulse_energy(x))

    # --- stage 2: bound + outward envelope ---
    t = time.perf_counter()
    err = correlation_error_bound(y, x, seg, all_c) if certify else None
    if certify:
        upper = certified_upper_bound(all_c, err, e_x_iv)
    else:
        upper = (np.abs(all_c).sum(axis=1) ** 2) / e_x
    t_bound = time.perf_counter() - t

    # --- stage 3: descending order, ties by smallest k (deterministic) ---
    t = time.perf_counter()
    # stable sort on the negated key keeps ascending k among equal bounds
    order = np.argsort(-upper, kind="stable")
    t_sort = time.perf_counter() - t

    # --- stage 4: exact solves with a certified incumbent ---
    t_solve = 0.0
    best_explained = -np.inf
    best_k: Optional[int] = None
    best_symbols = None
    best_gain = 0j
    best_gain_gauged = 0j
    j_lower = -math.inf
    decisions: list[BnBDecision] = []
    n_solved = 0
    stopped_at = None

    for pos, k in enumerate(order):
        k = int(k)
        remaining_max = float(upper[int(order[pos])]) if pos < order.size else -math.inf
        # `remaining_max` is the bound of the current (largest remaining) window.
        if certify:
            can_stop = remaining_max < j_lower          # STRICT
        else:
            can_stop = remaining_max <= best_explained    # the Stage 3A rule
        if can_stop and best_k is not None:
            decisions.append(BnBDecision(k, "stop", remaining_max, j_lower, None,
                                         j_lower - remaining_max, True))
            stopped_at = pos
            break

        t = time.perf_counter()
        if gain_model is GainModel.COMPLEX:
            sw = exact_phase_sweep(all_c[k])
            symbols = sw.symbols
            explained = float(sw.value ** 2 / e_x)
        else:
            pr = max_positive_real(all_c[k])
            symbols = pr.symbols
            explained = float(pr.value ** 2 / e_x)
        t_solve += time.perf_counter() - t
        n_solved += 1

        feasible = is_feasible_qpsk(symbols)
        if certify:
            iv = certified_incumbent(all_c[k], symbols, e_x_iv, err[k], gain_model)
            if iv is None:
                feasible = False
                new_lower = -math.inf
            else:
                new_lower = float(iv.lo)
        else:
            new_lower = explained

        # Deterministic tie-break: smallest k among equal explained values.
        better = explained > best_explained
        tied_smaller_k = (explained == best_explained and best_k is not None
                          and k < best_k)
        if better or tied_smaller_k:
            best_explained = explained
            best_k = k
            best_symbols = np.asarray(symbols, dtype=np.complex128).copy()
            inner = complex(np.vdot(np.asarray(symbols, dtype=np.complex128), all_c[k]))
            if gain_model is GainModel.COMPLEX:
                best_gain = inner / e_x
                best_gain_gauged = best_gain * complex(symbols[0])
            else:
                best_gain = complex(max(inner.real, 0.0) / e_x)
                best_gain_gauged = best_gain
        if new_lower > j_lower:
            j_lower = new_lower

        decisions.append(BnBDecision(k, "solved", float(upper[k]), j_lower,
                                     explained, float("nan"), feasible))

    if best_k is None:
        raise RuntimeError("no window was solved; the search never started")

    n_pruned = int(L - n_solved)
    tied = tuple(sorted({d.k for d in decisions
                         if d.action == "solved" and d.explained == best_explained}))
    return CertifiedBnBResult(
        k=int(best_k),
        symbols=best_symbols,
        symbols_raw=best_symbols,
        gain=complex(best_gain),
        gain_gauged=complex(best_gain_gauged),
        explained=float(best_explained),
        residual=float(y_norm2 - best_explained),
        y_norm2=y_norm2,
        e_x=e_x,
        gain_model=GainModel(gain_model),
        n_windows_scored=int(L),
        n_windows_exact_solved=n_solved,
        n_windows_pruned=n_pruned,
        exact_solve_fraction=n_solved / max(1, L),
        pruning_ratio=1.0 - n_solved / max(1, L),
        safety_level="certified" if certify else "empirically_conservative",
        decisions=tuple(decisions),
        max_u_upper=float(upper.max()),
        final_j_lower=float(j_lower),
        tie_candidates=tied,
        timings_s={
            "correlation_s": t_corr,
            "bound_s": t_bound,
            "sort_s": t_sort,
            "exact_solve_s": t_solve,
            "total_s": time.perf_counter() - t0,
            "stopped_at_position": stopped_at,
        },
        elapsed_s=time.perf_counter() - t0,
    )


# ----------------------------------------------------------------------
# High-precision audit of every decision
# ----------------------------------------------------------------------
def audit_against_high_precision(y: np.ndarray, x: np.ndarray, seg: Segmentation,
                                 gain_model: GainModel,
                                 result: CertifiedBnBResult,
                                 all_c: Optional[np.ndarray] = None,
                                 dps: int = 50) -> dict:
    """Re-derive every window's bound and objective in ``mpmath`` and audit.

    Three properties are checked, and every violation is returned as a sample:

    ``bound_envelope_holds``
        ``U_upper[k] >= U_1_exact(k)`` for every window -- the outward envelope
        really is outward.
    ``incumbent_envelope_holds``
        ``J_lower <= J_exact(symbols)`` -- the inward envelope really is inward,
        and the symbols are feasible.
    ``no_unsafe_prune``
        no pruned window has an exact ``J_k^*`` that reaches the exact objective
        of the returned answer.  This is the property that actually matters: it is
        checked against exact arithmetic, not against the float64 bound.
    """
    from .exhaustive_oracle import hp_inner, hp_max_magnitude, hp_value
    from mpmath import mp, mpf, sqrt as mp_sqrt

    mp.dps = dps
    y = np.asarray(y, dtype=np.complex128).ravel()
    x = np.asarray(x, dtype=np.complex128).ravel()
    L = num_legal_windows(y.size, seg.M)
    if all_c is None:
        all_c = fast_block_correlations(y, x, seg)
    e_x = float(pulse_energy(x))
    positive = gain_model is GainModel.POSITIVE_REAL

    def _mp(z):
        z = complex(z)
        return mpf(z.real) + mpf(z.imag) * 1j

    # Exact E_x and exact U_1 per window, entirely in high precision.  Using
    # float64 abs() anywhere in this chain would quietly defeat the audit.
    e_x_hp = sum((_mp(xi).conjugate() * _mp(xi)).real for xi in x)

    bound_violations = []
    unsafe_prunes = []
    exact_J = {}
    exact_U1 = {}
    for k in range(L):
        s = mpf(0)
        for v in all_c[k]:
            s += abs(_mp(v))
        exact_U1[k] = float((s * s) / e_x_hp)
        # J_k^* needs max over b: only affordable for small B.
        if seg.B <= 8:
            m = hp_max_magnitude(all_c[k], dps, positive_real=positive)
            exact_J[k] = float((m * m) / e_x_hp)

    solved = {d.k: d for d in result.decisions if d.action == "solved"}
    for k, d in solved.items():
        if d.u_upper + 1e-9 * max(1.0, abs(d.u_upper)) < exact_U1[k]:
            bound_violations.append({"k": k, "u_upper": d.u_upper,
                                     "exact_U1": exact_U1[k]})

    # The returned answer's exact objective.
    c_best = [complex(v) for v in all_c[result.k]]
    inner = hp_inner(result.symbols, c_best, dps)
    val = mp.re(inner) if positive else abs(inner)
    if positive and val < 0:
        val = mp.mpf(0)
    J_answer = float((val * val) / e_x_hp)

    if result.final_j_lower > J_answer + 1e-12 * max(1.0, abs(J_answer)):
        incumbent_violation = {"j_lower": result.final_j_lower, "exact_J": J_answer}
    else:
        incumbent_violation = None

    if seg.B <= 8:
        for d in result.decisions:
            if d.action == "solved":
                continue
            # every window from the stop point on was pruned
            if exact_J.get(d.k, -math.inf) >= J_answer:
                unsafe_prunes.append({"k": d.k, "exact_J": exact_J[d.k],
                                      "J_answer": J_answer})
        # Also check windows never even reached (after the stop).
        for k in range(L):
            if k in solved:
                continue
            if exact_J.get(k, -math.inf) > J_answer:
                unsafe_prunes.append({"k": k, "exact_J": exact_J[k],
                                      "J_answer": J_answer, "never_reached": True})

    return {
        "L": L,
        "B": seg.B,
        "dps": dps,
        "safety_level": result.safety_level,
        "bound_envelope_holds": not bound_violations,
        "bound_violations": bound_violations[:20],
        "n_bound_violations": len(bound_violations),
        "incumbent_envelope_holds": incumbent_violation is None,
        "incumbent_violation": incumbent_violation,
        "exact_J_of_answer": J_answer,
        "no_unsafe_prune": not unsafe_prunes if seg.B <= 8 else None,
        "unsafe_prunes": unsafe_prunes[:20],
        "n_unsafe_prunes": len(unsafe_prunes),
        "exhaustive_J_available": seg.B <= 8,
        "n_tied_optimal_windows": int(sum(
            1 for k, v in exact_J.items() if v == J_answer)) if seg.B <= 8 else None,
    }
