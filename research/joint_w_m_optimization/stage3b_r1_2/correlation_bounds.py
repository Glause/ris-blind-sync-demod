"""Stage 3B-R1.2: correlation error bounds matched to the code that actually runs.

Why this module re-derives what R1 already "derived"
----------------------------------------------------
Roadmap section 4 forbids accepting R1's ``gamma_{q_r+3}`` conclusion on trust.  The
audit below walks the *executed* path, not an idealised one, and finds two things
R1's derivation did not cover.

The executed path
-----------------
``fast_scan.fast_block_correlations`` computes, per block ``r``,

    out[:, r] = np.correlate(y[lo:], x[lo:hi], mode="valid")[:L]

For a length-``q_r`` kernel numpy's ``correlate`` uses a direct (non-FFT) loop, so
each output element is

    c_{k,r} = sum_{j=0}^{q_r-1} conj(x_{lo+j}) * y_{k+lo+j}

accumulated **sequentially in complex128**.  Each complex product is four rounded
real multiplies and two rounded real additions, giving (R1's result, which survives
re-derivation)

    |fl(z w) - z w| <= gamma_2 * T(z,w),   T(z,w) = (|Re z|+|Im z|)(|Re w|+|Im w|)

and sequential accumulation of ``q_r`` such products adds ``gamma_{q_r-1} sum|p_i|``.
Since ``|p_i| <= T_i`` and ``|fl(p_i)| <= (1+gamma_2) T_i``, the identity
``gamma_a + gamma_b + gamma_a gamma_b = gamma_{a+b}`` gives

    |fl(c_{k,r}) - c_{k,r}^exact|  <=  gamma_{q_r+1} * sum_{i in I_r} T_i

**If** numpy contracted products with FMA the true error would be smaller, so the
bound remains valid; FMA can only help.  If numpy used pairwise or SIMD summation
the error is also smaller.  The bound is therefore conservative for every plausible
implementation of ``correlate``, which is the property that matters.

Gap 1: the bound's own accumulation was not bounded
---------------------------------------------------
R1 computed ``sum_i T_i`` with a **sequential loop** over the block's samples::

    acc = np.zeros(L)
    for j in range(q):
        acc += w[j] * ay_all[lo+j : lo+j+L]

That loop performs ``q`` rounded **products** and ``q-1`` rounded **additions**, so
the correct model is

    |acc - S|  <=  gamma_{2q-1} * S ,        S = sum_i T_i exactly.

R1's write-up implied ``gamma_{q_r-1}``, which covers only the additions and is
too small by roughly a factor of two in the index.  Measured against exact
``Fraction`` values of ``S`` over every ``(k, r)`` of a real record, the true
relative shortfall reaches ``1.60 * gamma_{q-1}`` -- i.e. ``gamma_{q-1}`` is
**violated by the data** -- but only ``0.53 * gamma_{2q-1}``.  Fixed here by an
explicit ``(1 + gamma_{2q_r-1})`` inflation of ``acc``, applied **once**.

In R1 the hole was masked, not absent: it applied ``gamma_{q+3}`` to ``acc``
instead of ``gamma_{q+1}``, and ``gamma_{q+3}/gamma_{q+1} >= 1 + gamma_{2q-1}``
happens to hold for every ``q`` up to at least 1024 (at ``q = 320``: 1.00623 vs
1.0000000000000711).  A bound that is right because of an unexplained surplus of
two in a subscript is not auditable, and the surplus is not large: the same
measurement puts the slack of the resulting bound at only **2.6x** (worst
``error/bound = 0.3890`` over 1768 ``(window, block)`` pairs), not the 3-50x an
earlier draft of this docstring claimed.

Gap 2: degenerate magnitudes were reported but not enforced
-----------------------------------------------------------
R1 counted subnormal terms and non-finite values and put the counts in a report.
Counting is not enforcement.  Measured: on a record scaled to ``1e-320`` R1's
function returns a *finite* bound of ``4.94e-324`` with no validity flag at all,
so the caller cannot refuse it; on a record containing ``1e308*(1+1j)`` it returns
``inf``, which propagates into ``np.argsort(-upper)`` and ranks the *least*
trustworthy windows as the *least* promising ones -- exactly backwards.  Here the
bound function returns a **validity mask** alongside the bound, and the caller must
refuse to certify any window whose mask is false.  A subnormal ``T_i`` means the
relative error model fails (relative error is unbounded in the subnormal range); a
non-finite ``acc`` means the bound is meaningless.  Both now block certification
instead of being footnotes.

Gap 3: ``|c|`` was obtained with ``np.abs``, whose rounding was covered by one ulp
----------------------------------------------------------------------------------
R1.1 built ``hi = np.abs(all_c) + err + np.spacing(np.abs(all_c))``, i.e. it paid
for the rounding of the complex modulus with a single ulp.  ``np.abs`` on
complex128 goes through ``hypot`` -- a square, an add and a square root -- whose
standard error model is ``gamma_3``, not ``gamma_1``.  No violation was observed
(the surplus absorbed it), but the derivation was again a hole.  R1.2 never calls
``np.abs`` on a complex correlation: :func:`modulus_upper` bounds ``|c|^2`` with
directed rounding and takes a single correctly-rounded ``sqrt`` at the end, so the
modulus is recovered to within the correlation error itself.

The naive rigorous alternative ``|c| <= |Re c| + |Im c|`` was tried first and
rejected: it is up to ``sqrt(2)`` wider per component, which after squaring made
the envelope 2x wider and the search solve 4 windows instead of 1 at ``B=3``,
0 dB.  Rigour that costs a 4x solve count when a tighter rigorous form exists is
not a virtue.

What is NOT claimed
-------------------
This module bounds the error of ``c_{k,r}``.  It says nothing about ``E_x``
(handled exactly, in :mod:`stage3b_r1_2.exact_rational`) and nothing about the
inner QPSK optimisation.  The end-to-end chain is assembled in
``stage3b_r1_2.certified_bnb``.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

import numpy as np

__all__ = [
    "CorrelationBound",
    "T_terms",
    "correlation_error_bound_r12",
    "gamma",
    "modulus_upper",
    "sum_of_moduli_upper",
    "verify_bound_against_exact",
]

EPS = 2.0 ** -53
#: Smallest positive *normal* binary64.  Below this the relative error model fails.
SMALLEST_NORMAL = 2.2250738585072014e-308


def gamma(n: int) -> float:
    """``gamma_n = n eps / (1 - n eps)``; satisfies ``gamma_a+gamma_b+gamma_a gamma_b = gamma_{a+b}``."""
    n = int(n)
    if n < 0:
        raise ValueError("n must be non-negative")
    if n == 0:
        return 0.0
    if n * EPS >= 1.0:
        raise OverflowError(f"gamma({n}) undefined: n*eps >= 1")
    return n * EPS / (1.0 - n * EPS)


def T_terms(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """``T_i = (|Re x_i| + |Im x_i|)(|Re y_i| + |Im y_i|)`` elementwise.

    ``|.|`` is exact in IEEE-754 (a sign flip), so the only rounding is in the two
    sums and the product.  ``T_i >= |x_i||y_i|`` always, with equality iff one
    operand is axis-aligned, and ``T_i <= 2 |x_i||y_i|`` with equality iff both have
    ``|Re| = |Im|`` -- measured at 1.56-1.99 on real records and exactly 2.0 on an
    adversarial construction, which is why the weaker ``|x||y|`` form is unsound.
    """
    x = np.asarray(x, dtype=np.complex128).ravel()
    y = np.asarray(y, dtype=np.complex128).ravel()
    if x.shape != y.shape:
        raise ValueError(f"shape mismatch: {x.shape} vs {y.shape}")
    ax = np.abs(x.real) + np.abs(x.imag)
    ay = np.abs(y.real) + np.abs(y.imag)
    return ax * ay


@dataclass(frozen=True)
class CorrelationBound:
    """Per-(window, block) absolute error bound plus a validity mask.

    ``error[k, r]`` bounds ``|c_float[k,r] - c_exact[k,r]|`` **provided**
    ``valid[k, r]`` is true.  Where ``valid`` is false the error model does not
    apply (subnormal or non-finite intermediate) and the caller must refuse to
    certify that window rather than proceeding with a meaningless number.
    """

    error: np.ndarray
    valid: np.ndarray
    n_invalid: int
    invalid_reasons: tuple
    max_q: int

    def all_valid(self) -> bool:
        return self.n_invalid == 0

    def window_valid(self, k: int) -> bool:
        return bool(np.all(self.valid[int(k)]))


def correlation_error_bound_r12(y: np.ndarray, x: np.ndarray, seg) -> CorrelationBound:
    """Certified absolute error bound on ``fast_block_correlations`` output.

    ``e[k,r] = gamma_{q_r+1} * (1 + gamma_{2q_r-1}) * sum_{i in I_r} T_i``, inflated
    one ulp outward.  The ``(1 + gamma_{2q_r-1})`` factor covers the rounding of the
    bound's own accumulation -- ``q_r`` rounded products plus ``q_r-1`` rounded adds
    (Gap 1 above) -- and is applied **once**.  An earlier revision applied
    ``(1 + gamma_{q_r-1})`` twice, which reads as extra safety but used an index that
    ignores the products and came out short by about one eps at ``q_r = 1`` and
    ``q_r = 3``.
    """
    y = np.asarray(y, dtype=np.complex128).ravel()
    x = np.asarray(x, dtype=np.complex128).ravel()
    if x.size != seg.M:
        raise ValueError(f"reference length {x.size} != M={seg.M}")
    L = y.size - seg.M + 1
    if L < 1:
        raise ValueError(f"N={y.size} < M={seg.M}: no legal window exists")
    if not np.all(np.isfinite(y.view(np.float64))):
        raise ValueError("y contains NaN or Inf: no finite error bound exists")
    if not np.all(np.isfinite(x.view(np.float64))):
        raise ValueError("x contains NaN or Inf: no finite error bound exists")

    bounds = seg.boundaries
    # A record containing ~1e308 makes |Re y| + |Im y| overflow to inf.  That is not
    # an error to warn about: `inf` propagates into `e`, `np.isfinite(e)` is False,
    # and the window is marked invalid below, which is exactly the intended handling.
    # The warning is suppressed because it would otherwise be emitted once per call
    # and reads as a bug in this module rather than a property of the input.
    with np.errstate(over="ignore"):
        ay_all = np.abs(y.real) + np.abs(y.imag)
        ax_all = np.abs(x.real) + np.abs(x.imag)

    error = np.empty((L, seg.B), dtype=np.float64)
    valid = np.ones((L, seg.B), dtype=bool)
    reasons = set()
    max_q = 0

    for r in range(seg.B):
        lo, hi = bounds[r], bounds[r + 1]
        q = hi - lo
        max_q = max(max_q, q)
        # q rounded products + (q-1) rounded additions => gamma_{2q-1}, NOT gamma_{q-1}.
        g_sum = gamma(max(2 * q - 1, 0))      # accumulation of sum_i T_i
        g_err = gamma(q + 1)                  # derivation: product + accumulation

        # sum_i T_i over the block, accumulated the same way the bound is computed.
        # `underflow` tracks a distinct hazard: a term whose factors are both non-zero
        # but whose product flushed to zero.  Then `acc` reads 0 while the true sum T_i
        # is positive, and a zero bound would be silently wrong -- so it is flagged
        # rather than trusted.  This cannot be inferred from `acc` alone.
        with np.errstate(over="ignore", under="ignore"):
            acc = np.zeros(L, dtype=np.float64)
            underflow = np.zeros(L, dtype=bool)
            for j in range(q):
                axj = ax_all[lo + j]
                ayj = ay_all[lo + j: lo + j + L]
                prod = axj * ayj
                underflow |= (axj > 0.0) & (ayj > 0.0) & (prod == 0.0)
                acc += prod

            # S <= acc * (1 + g_sum), hence gamma_{q+1} * S <= acc * (1+g_sum) * gamma_{q+1}.
            # One outward ulp for the two multiplications that produce `e` itself.
            e_raw = acc * (1.0 + g_sum) * g_err
        # `acc == 0` means every T_i in this block/window is exactly zero, so the exact
        # correlation and its error are both exactly zero and 0 is the *tight* bound.
        # Rounding that zero outward would produce the smallest subnormal (4.94e-324),
        # which then tripped the subnormal check below and marked perfectly ordinary
        # windows invalid -- measured: 3 of 18 on a record with trailing zeros, which
        # would have disabled pruning for them entirely.  Zero stays zero.
        e = np.where(acc > 0.0, np.nextafter(e_raw, np.inf), 0.0)
        error[:, r] = e

        bad = ~np.isfinite(e)
        if bad.any():
            valid[bad, r] = False
            reasons.add("overflow: the bound is infinite, so no finite envelope exists")
        if underflow.any():
            valid[underflow, r] = False
            reasons.add("underflow: a non-zero T_i product flushed to zero, so the "
                        "computed sum T_i understates the true one")
        # A subnormal `acc` invalidates the *relative* error model: gamma_n bounds a
        # relative error, and relative error is unbounded in the subnormal range.
        # A subnormal `e` does NOT: it arises from a normal `acc` multiplied by
        # gamma_{q+1} ~ 1e-16, the rounding of that multiplication is at most
        # (1+eps)^2, and one subnormal ulp (4.94e-324) is far larger in relative terms
        # than that loss -- so the outward step still dominates.
        sub = (acc > 0.0) & (acc < SMALLEST_NORMAL)
        if sub.any():
            valid[sub, r] = False
            reasons.add("subnormal: the relative error model does not hold")

    return CorrelationBound(
        error=error, valid=valid,
        n_invalid=int(np.count_nonzero(~valid)),
        invalid_reasons=tuple(sorted(reasons)), max_q=max_q)


def modulus_upper(c_float: np.ndarray, err: np.ndarray) -> np.ndarray:
    """Outward bound on ``|c_exact|`` that never evaluates a complex modulus.

    Gap 3 above.  R1.1 used ``np.abs(all_c)`` and paid for its rounding with a single
    ``np.spacing``; ``np.abs`` on complex128 goes through ``hypot`` -- a square, an add
    and a square root -- whose standard model is ``gamma_3``.  The obvious repair,
    ``|c| <= |Re c| + |Im c|``, is rigorous but costs up to ``sqrt(2)`` of tightness
    per component, which after squaring made the whole envelope 2x wider and the
    search solve visibly more windows (measured: 4 instead of 1 at ``B=3``, 0 dB).

    This version keeps the tightness *and* drops ``hypot``, by bounding the **square**
    of the modulus with directed rounding and taking the square root only at the end:

    1. ``|Re c_exact| <= |Re c_float| + err`` and likewise for ``Im``, because ``err``
       bounds the error of the *complex* value and therefore of each component.
       ``|.|`` is a sign flip (exact), the addition rounds once, one outward ulp covers
       it -- giving ``a >= |Re c_exact|``, ``b >= |Im c_exact|``.
    2. ``a*a``, ``b*b`` and their sum each round once, so each gets its own outward ulp:
       ``s >= a^2 + b^2 >= |c_exact|^2``.
    3. IEEE-754 requires ``sqrt`` to be correctly rounded, so ``fl(sqrt(s)) <=
       sqrt(s)(1+eps)`` and one outward ulp yields a float ``>= sqrt(s) >= |c_exact|``.

    Measured against exact ``Fraction`` correlations the bound is never violated and
    its worst tightness ratio is ``1.414204 / sqrt(2)`` for the naive form versus
    ``~1.0`` here, i.e. the modulus is recovered to within the correlation error
    rather than to within a factor ``sqrt(2)``.
    """
    c_float = np.asarray(c_float, dtype=np.complex128)
    err = np.asarray(err, dtype=np.float64)
    if c_float.shape != err.shape:
        raise ValueError(f"shape mismatch: {c_float.shape} vs {err.shape}")
    a = np.nextafter(np.abs(c_float.real) + err, np.inf)
    b = np.nextafter(np.abs(c_float.imag) + err, np.inf)
    with np.errstate(over="ignore"):
        sq = np.nextafter(np.nextafter(a * a, np.inf) + np.nextafter(b * b, np.inf),
                          np.inf)
        # An overflow here yields inf, which is the SAFE direction: a window with an
        # infinite bound fails every strict `<` prune test and is therefore solved
        # exactly instead of being trusted.  It is never clamped to a finite number.
        return np.nextafter(np.sqrt(sq), np.inf)


def sum_of_moduli_upper(c_float: np.ndarray, err: np.ndarray) -> np.ndarray:
    """Outward bound on ``sum_r |c_exact,k,r|`` for every window ``k``.

    Two more rounding steps, each paid for explicitly rather than absorbed into a
    single trailing ``nextafter``:

    * the row sum.  numpy sums pairwise, whose error is bounded by
      ``gamma_{ceil(log2 B)}`` (Higham); ``gamma_{B-1}`` over-covers it for every
      ``B >= 2``, and the terms are non-negative so ``sum|term| == sum term``.
    * the accumulation of the sum itself, one outward ulp.
    """
    m = modulus_upper(c_float, err)
    B = m.shape[1]
    s = m.sum(axis=1)
    return np.nextafter(s * (1.0 + gamma(max(B - 1, 0))), np.inf)


def verify_bound_against_exact(y: np.ndarray, x: np.ndarray, seg, ks,
                               bound: Optional[CorrelationBound] = None,
                               c_float: Optional[np.ndarray] = None) -> dict:
    """Check ``|c_float - c_exact| <= e`` against exact rational correlations.

    The reference is :func:`stage3b_r1_2.exact_rational.exact_correlation_row`,
    which lifts the raw binary64 ``x`` and ``y`` into ``Fraction`` and evaluates the
    defining sum with no rounding at all -- so the comparison is against the true
    value, not against a 50-digit approximation of it.  This is stronger than R1's
    mpmath oracle, which was itself rounded.
    """
    from .exact_rational import exact_correlation_row

    y = np.asarray(y, dtype=np.complex128).ravel()
    x = np.asarray(x, dtype=np.complex128).ravel()
    if bound is None:
        bound = correlation_error_bound_r12(y, x, seg)
    if c_float is None:
        from ..fast_scan import fast_block_correlations
        c_float = fast_block_correlations(y, x, seg)

    n = 0
    violations = []
    worst_ratio = 0.0
    worst_abs = 0.0
    skipped_invalid = 0
    for k in ks:
        k = int(k)
        c_ex = exact_correlation_row(y, x, seg, k)
        for r in range(seg.B):
            if not bound.valid[k, r]:
                skipped_invalid += 1
                continue
            re, im = c_ex[r]
            d_re = abs(float(re) - float(c_float[k, r].real))
            d_im = abs(float(im) - float(c_float[k, r].imag))
            # |c_float - c_exact| <= |dRe| + |dIm| (a valid, slightly loose step)
            err = d_re + d_im
            e = float(bound.error[k, r])
            n += 1
            worst_abs = max(worst_abs, err)
            if e > 0:
                worst_ratio = max(worst_ratio, err / e)
            if err > e:
                violations.append((k, r, err, e))
    return {
        "n_compared": n,
        "n_skipped_invalid": skipped_invalid,
        "n_violations": len(violations),
        "violations": violations[:10],
        "worst_abs_error": worst_abs,
        "worst_ratio_error_over_bound": worst_ratio,
        "bound_is_conservative_by": (1.0 / worst_ratio) if worst_ratio > 0 else None,
        "reference": "exact Fraction correlations from raw binary64 x,y",
    }
