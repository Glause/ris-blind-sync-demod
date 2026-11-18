"""Stage 3B-R1.3: a correlation error bound whose derivation matches the code that runs.

Defect B, and why the fix is a construction rather than a bigger epsilon
-----------------------------------------------------------------------
R1.2 bounded ``|c_float - c_exact|`` by ``gamma_{q+1} (1 + gamma_{2q-1}) sum T_i`` with

    T_i = (|Re x_i| + |Im x_i|) (|Re y_{k+i}| + |Im y_{k+i}|)

but computed ``T_i`` in plain float64.  The task book's counterexample shows the
intermediate inequality is false: with ``u = 2^-53`` and ``x = y = 1 + j u``,
round-to-nearest ties-to-even gives ``fl(1 + u) = 1``, so the computed ``T~ = 1`` while
the exact ``T = (1+u)^2 = 1 + 2^-52 + 2^-106``.  Measured: shortfall 2.220e-16, and
``acc * (1 + gamma_1) >= S`` evaluates to **False**.  Inflating an already-downward-
rounded quantity by a factor that itself rounds cannot repair a wrong direction.

So R1.3 constructs ``T_i`` **outward at every step** instead of inflating afterwards:

    ax_i = nextUp(fl(|Re x_i| + |Im x_i|))     >= |Re x_i| + |Im x_i|   (exact)
    ay_i = nextUp(fl(|Re y_i| + |Im y_i|))     >= |Re y_i| + |Im y_i|
    T_i  = nextUp(fl(ax_i * ay_i))             >= (|Re x_i|+|Im x_i|)(|Re y_i|+|Im y_i|)
    S_j  = nextUp(fl(S_{j-1} + T_j))           >= sum_{i<=j} T_i        (induction)

Each step is one rounding covered by one outward step, so ``S_q >= sum T_i`` holds by
induction with **no gamma factor at all** for the construction.  Zero is handled
separately: an exact zero stays zero, because rounding it outward would manufacture
the smallest subnormal and then be mistaken for underflow (R1.2's own bug).

Defect B', the execution path
-----------------------------
R1.2 asserted that ``np.correlate`` accumulates sequentially.  Measured on numpy 2.4.3
/ Windows AMD64, ``np.correlate`` is **not** bit-identical to an explicit sequential
complex accumulation for ``q >= 2`` on ordinary O(1) data: 0/30 trials matched at
q = 2, 20 and 320, with relative differences up to 3.9e-13.  The premise was therefore
not merely unverified, it was contradicted.

Task book section 4.4 offers three remedies; R1.3 takes the second:
:func:`controlled_block_correlations` computes the correlations with an accumulation
order that is **explicit in this file** -- sequential over the block's samples,
vectorised over windows, four real multiplies and two real adds per complex product,
each numpy ufunc rounding separately so no FMA contraction is possible.  The error
model below is derived for exactly that code, so no library internal is assumed.

The bound, with an absolute underflow floor
-------------------------------------------
For IEEE-754 binary64 with gradual underflow, every basic operation satisfies

    |fl(op) - op| <= eps |op| + ETA ,      ETA = 2^-1074

The relative part gives the usual ``gamma`` bookkeeping; the ``ETA`` part is what makes
the subnormal range provable instead of merely flagged.  The controlled path performs
``8q - 2`` roundings for a length-``q`` block (per sample: 2 multiplies + 1 add for the
real part and the same for the imaginary part = 6, plus 2 for the accumulation, minus
the 2 accumulation roundings the first sample does not need).  Hence

    |c_float - c_exact| <= gamma_{q+1} * S_upper  +  (8q - 2) * ETA * (1 + gamma_{q+1})

with every quantity on the right rounded outward.  The second term is the propagated
absolute floor: each rounding contributes at most ETA, and subsequent roundings
amplify it by at most ``(1 + gamma_{q+1})``.

Consequence worth stating: because the bound is now valid in the subnormal range too,
**subnormal windows no longer have to be invalidated**.  R1.2 forced them all to be
solved exactly; R1.3 can prune them soundly.  Only overflow (a non-finite bound) still
invalidates a window.

What is NOT claimed
-------------------
This bounds the correlation error.  ``E_x`` and the inner QPSK optimum are exact
rational quantities handled elsewhere.  The bound assumes gradual underflow, which
:func:`stage3b_r1_3.interval_sum.check_underflow_environment` verifies at run time
rather than assuming; with FTZ/DAZ the search refuses to certify.
"""
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction

import numpy as np

from .interval_sum import (
    ETA,
    SMALLEST_NORMAL,
    add_up_nonneg,
    div_up,
    float_up,
    gamma_exact,
    gamma_up,
    mul_up_nonneg,
    next_up,
    sqrt_up,
    square_up,
    sum_up_nonneg,
)

__all__ = [
    "CorrelationBound",
    "controlled_block_correlations",
    "correlation_error_bound_r13",
    "modulus_upper",
    "sum_of_moduli_upper",
    "t_upper_terms",
    "upper_envelope",
    "verify_bound_against_exact",
]


# ----------------------------------------------------------------------
# the controlled correlation path
# ----------------------------------------------------------------------
def controlled_block_correlations(y: np.ndarray, x: np.ndarray, seg) -> np.ndarray:
    """``c_{k,r} = sum_{i in I_r} conj(x_i) y_{k+i}`` with an explicit sequential order.

    Vectorised over the ``L`` windows, sequential over the block's samples.  Each
    complex product is written as four real multiplies and two real adds:

        Re(conj(x) y) = xr*yr + xi*yi
        Im(conj(x) y) = xr*yi - xi*yr

    Every numpy ufunc rounds separately, so there is no FMA contraction and no
    re-association: the accumulation order is the loop order, which is what the error
    bound in this module is derived for.  This replaces ``np.correlate``, whose order
    was measured to differ (see the module docstring).
    """
    y = np.ascontiguousarray(y, dtype=np.complex128).ravel()
    x = np.ascontiguousarray(x, dtype=np.complex128).ravel()
    if x.size != seg.M:
        raise ValueError(f"reference length {x.size} != M={seg.M}")
    L = y.size - seg.M + 1
    if L < 1:
        raise ValueError(f"N={y.size} < M={seg.M}: no legal window exists")
    out = np.empty((L, seg.B), dtype=np.complex128)
    yr_all, yi_all = y.real, y.imag
    for r in range(seg.B):
        lo, hi = seg.boundaries[r], seg.boundaries[r + 1]
        ar = np.zeros(L, dtype=np.float64)
        ai = np.zeros(L, dtype=np.float64)
        for i in range(lo, hi):
            xr, xi = x[i].real, x[i].imag
            yr = yr_all[i:i + L]
            yi = yi_all[i:i + L]
            ar += xr * yr + xi * yi
            ai += xr * yi - xi * yr
        out[:, r] = ar + 1j * ai
    return out


# ----------------------------------------------------------------------
# outward T construction
# ----------------------------------------------------------------------
def _abs_sum_up(v: np.ndarray) -> np.ndarray:
    """``nextUp(fl(|Re v| + |Im v|)) >= |Re v| + |Im v|`` exactly.

    ``|.|`` is a sign flip, hence exact.  The sum is one rounding, covered by one
    outward step.  Where both components are zero the exact sum is zero and stays
    zero -- stepping up from an exact zero would manufacture a subnormal.
    """
    re = np.abs(v.real)
    im = np.abs(v.imag)
    with np.errstate(over="ignore"):
        s = re + im
    return np.where((re > 0.0) | (im > 0.0), np.nextafter(s, np.inf), 0.0)


def t_upper_terms(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Outward upper bounds on ``T_i = (|Re x_i|+|Im x_i|)(|Re y_i|+|Im y_i|)``.

    This is the fix for defect B.  Every one of the three roundings (two sums, one
    product) is stepped outward, so the result is ``>=`` the exact ``T_i`` -- including
    the task book's ``x = y = 1 + j*2^-53`` case, where ``fl(1+u) = 1`` but
    ``nextUp(1) = 1 + 2^-52 > 1 + u``.
    """
    x = np.asarray(x, dtype=np.complex128).ravel()
    y = np.asarray(y, dtype=np.complex128).ravel()
    if x.shape != y.shape:
        raise ValueError(f"shape mismatch: {x.shape} vs {y.shape}")
    return mul_up_nonneg(_abs_sum_up(x), _abs_sum_up(y))


# ----------------------------------------------------------------------
# the bound
# ----------------------------------------------------------------------
@dataclass(frozen=True)
class CorrelationBound:
    """Per-(window, block) absolute error bound plus a validity mask.

    ``error[k,r] >= |c_float[k,r] - c_exact[k,r]|`` whenever ``valid[k,r]``.  Unlike
    R1.2, subnormal and underflowed intermediates do **not** invalidate a window: the
    bound carries an explicit ``ETA`` floor that covers them.  Only a non-finite bound
    (overflow) invalidates, because no finite envelope exists there.
    """

    error: np.ndarray
    valid: np.ndarray
    n_invalid: int
    invalid_reasons: tuple
    max_q: int
    #: Number of (window, block) entries with at least one subnormal raw T term.
    #: Diagnostic only -- these windows are NOT invalidated, because the ETA floor
    #: makes the bound provable there.
    n_subnormal_windows: int
    #: Number of (window, block) entries with at least one T term that flushed to zero
    #: despite both factors being positive.  Also diagnostic only, for the same reason.
    n_underflow_terms: int

    def all_valid(self) -> bool:
        return self.n_invalid == 0

    def window_valid(self, k: int) -> bool:
        return bool(np.all(self.valid[int(k)]))


def correlation_error_bound_r13(y: np.ndarray, x: np.ndarray, seg) -> CorrelationBound:
    """Bound for :func:`controlled_block_correlations`, derived for that exact code.

    ``e[k,r] = gamma_up(q+1) * S_upper + (8q-2) * ETA * (1 + gamma_up(q+1))``, every
    operation outward.  ``S_upper`` is the outward term-by-term accumulation of the
    outward ``T_i``, so it needs no inflation factor of its own.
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

    ax = _abs_sum_up(x)
    ay = _abs_sum_up(y)
    error = np.empty((L, seg.B), dtype=np.float64)
    valid = np.ones((L, seg.B), dtype=bool)
    reasons = set()
    max_q = 0
    n_sub = 0
    n_under = 0

    for r in range(seg.B):
        lo, hi = seg.boundaries[r], seg.boundaries[r + 1]
        q = hi - lo
        max_q = max(max_q, q)
        g = gamma_up(q + 1)                     # exact rational, rounded UP
        n_ops = 8 * q - 2                       # roundings in the controlled path
        # Absolute floor.  The amplification factor is formed from the EXACT gamma, not
        # from the float one: `1.0 + g` in float can round down (for g near half an ulp
        # of 1 it rounds to exactly 1.0), which would understate the floor.  Keeping it
        # rational removes that question instead of answering it with another epsilon.
        floor = float_up(_floor_term(n_ops, ETA, 1 + gamma_exact(q + 1)))

        # S_upper: outward T terms, accumulated outward one at a time.
        # The raw product is computed ONCE and reused for both the outward term and the
        # diagnostics; an earlier revision multiplied twice per term and ran four
        # count_nonzero reductions per term, which made the bound cost 44.7 ms at
        # L=2881 -- more than the correlation itself.
        acc = np.zeros(L, dtype=np.float64)
        under_win = np.zeros(L, dtype=bool)
        sub_win = np.zeros(L, dtype=bool)
        for j in range(q):
            axj = ax[lo + j]
            ayj = ay[lo + j:lo + j + L]
            with np.errstate(over="ignore", under="ignore"):
                raw = axj * ayj
                both_pos = (axj > 0.0) & (ayj > 0.0)
                tj = np.where(both_pos, np.nextafter(raw, np.inf), 0.0)
            acc = add_up_nonneg(acc, tj)
            under_win |= both_pos & (raw == 0.0)
            sub_win |= (raw > 0.0) & (raw < SMALLEST_NORMAL)
        n_under += int(np.count_nonzero(under_win))
        n_sub += int(np.count_nonzero(sub_win))

        with np.errstate(over="ignore"):
            rel = acc * g
        e = np.nextafter(np.where(rel > 0.0, np.nextafter(rel, np.inf), 0.0) + floor,
                         np.inf)
        error[:, r] = e
        bad = ~np.isfinite(e)
        if bad.any():
            valid[bad, r] = False
            reasons.add("overflow: the bound is infinite, so no finite envelope exists")

    return CorrelationBound(
        error=error, valid=valid,
        n_invalid=int(np.count_nonzero(~valid)),
        invalid_reasons=tuple(sorted(reasons)), max_q=max_q,
        n_subnormal_windows=n_sub, n_underflow_terms=n_under)


def _floor_term(n: int, eta: float, factor: Fraction) -> Fraction:
    """``n * eta * factor`` as an exact rational, for the outward absolute floor.

    ``eta`` is exactly representable (2^-1074) and ``factor`` is an exact rational
    ``1 + gamma_{q+1}``, so the whole product is exact in ``Fraction`` and is converted
    to binary64 only once, upward.  No intermediate float rounding can shrink it.
    """
    return Fraction(n) * Fraction(eta) * factor


# ----------------------------------------------------------------------
# from correlation error to U_upper, every step outward
# ----------------------------------------------------------------------
def modulus_upper(c_float: np.ndarray, err: np.ndarray) -> np.ndarray:
    """Outward bound on ``|c_exact|``, never evaluating a complex modulus.

    ``|Re c_exact| <= |Re c_float| + err`` and likewise for Im, because ``err`` bounds
    the complex modulus and hence each component.  Then

        a = nextUp(|Re c_float| + err) >= |Re c_exact|
        b = nextUp(|Im c_float| + err) >= |Im c_exact|
        s = nextUp(nextUp(a*a) + nextUp(b*b)) >= |c_exact|^2
        |c_exact| <= nextUp(sqrt(s))

    ``sqrt`` is correctly rounded by IEEE-754 requirement, so one outward step covers
    it.  Each ``nextUp`` is tied to a named rounding above; none is a catch-all.
    """
    c_float = np.asarray(c_float, dtype=np.complex128)
    err = np.asarray(err, dtype=np.float64)
    if c_float.shape != err.shape:
        raise ValueError(f"shape mismatch: {c_float.shape} vs {err.shape}")
    a = add_up_nonneg(np.abs(c_float.real), err)
    b = add_up_nonneg(np.abs(c_float.imag), err)
    with np.errstate(over="ignore"):
        sq = add_up_nonneg(mul_up_nonneg(a, a), mul_up_nonneg(b, b))
        out = np.sqrt(sq)
    return np.where(np.isfinite(out), np.nextafter(out, np.inf), out)


def sum_of_moduli_upper(c_float: np.ndarray, err: np.ndarray) -> np.ndarray:
    """Outward bound on ``sum_r |c_exact,k,r|``, accumulated term by term.

    R1.2 used ``m.sum(axis=1)`` inflated by ``gamma_{B-1}``, which assumes a bound on
    numpy's pairwise summation.  This uses :func:`sum_up_nonneg` instead: one outward
    rounding per term, rigorous by induction, independent of the library's order and
    valid in the subnormal range.  Cost is one pass per block, the same order as the
    sum it replaces.
    """
    m = modulus_upper(c_float, err)
    return sum_up_nonneg(m.T)


def upper_envelope(c_float: np.ndarray, err: np.ndarray, e_x_lower: float) -> np.ndarray:
    """``U_upper[k] >= J*_k``, with the square and the division each rounded outward.

    ``e_x_lower`` must already be a proved lower bound on the exact ``E_x`` (R1.3
    obtains it by rounding the exact rational down, so it is one ulp below at most).
    Overflow yields ``+inf``, which is the safe direction: ``inf`` fails every strict
    ``<`` prune test, so such a window is solved exactly rather than trusted.  NaN is
    refused outright.
    """
    if not (e_x_lower > 0.0) or not np.isfinite(e_x_lower):
        raise ValueError(f"E_x lower bound must be positive and finite, got {e_x_lower!r}")
    s = sum_of_moduli_upper(c_float, err)
    with np.errstate(over="ignore", invalid="ignore"):
        sq = np.where(s > 0.0, np.nextafter(s * s, np.inf), 0.0)
        out = sq / e_x_lower
    if np.any(np.isnan(out)):
        raise ValueError("U_upper produced NaN; refusing to certify from it")
    return np.where(np.isfinite(out), np.nextafter(out, np.inf), out)


# ----------------------------------------------------------------------
# verification against an exact oracle
# ----------------------------------------------------------------------
def verify_bound_against_exact(y, x, seg, ks, bound=None, c_float=None) -> dict:
    """Check ``|c_float - c_exact| <= e`` against exact ``Fraction`` correlations.

    The reference is lifted from the raw binary64 ``x, y`` with no rounding at all, so
    the comparison is against the true value rather than against a high-precision
    approximation of it.  The comparison itself is done in ``Fraction`` so that an
    exact value outside binary64 range cannot overflow the check.
    """
    from ..stage3b_r1_2.exact_rational import exact_correlation_row
    from ..stage3b_r1_1.exact_rational import fr

    y = np.asarray(y, dtype=np.complex128).ravel()
    x = np.asarray(x, dtype=np.complex128).ravel()
    if bound is None:
        bound = correlation_error_bound_r13(y, x, seg)
    if c_float is None:
        c_float = controlled_block_correlations(y, x, seg)
    n = 0
    violations = []
    worst = 0.0
    skipped = 0
    for k in ks:
        k = int(k)
        c_ex = exact_correlation_row(y, x, seg, k)
        for r in range(seg.B):
            if not bound.valid[k, r]:
                skipped += 1
                continue
            a, b = c_ex[r]
            if not (np.isfinite(c_float[k, r].real) and np.isfinite(c_float[k, r].imag)):
                skipped += 1
                continue
            d = abs(a - fr(c_float[k, r].real)) + abs(b - fr(c_float[k, r].imag))
            e = bound.error[k, r]
            n += 1
            if e > 0 and np.isfinite(e):
                worst = max(worst, float(d / fr(e)))
            if d > fr(e):
                violations.append((k, r, float(d), float(e)))
    return {"n_compared": n, "n_skipped_invalid": skipped,
            "n_violations": len(violations), "violations": violations[:10],
            "worst_ratio_error_over_bound": worst,
            "bound_is_conservative_by": (1.0 / worst) if worst > 0 else None,
            "reference": "exact Fraction correlations from raw binary64 x,y"}
