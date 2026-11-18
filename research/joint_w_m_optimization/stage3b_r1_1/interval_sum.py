"""Stage 3B-R1.1, Problem A: interval arithmetic for *signed* sums.

The defect being fixed
----------------------
``stage3b/certified.py::certified_incumbent`` bounded a signed sum like this::

    s_lo = float(re_lo.sum())
    s_lo -= gamma(B) * abs(s_lo)          # <-- scaled by the SUM

The standard forward error bound for floating-point summation is

    |fl(sum_i r_i) - sum_i r_i|  <=  gamma_{n-1} * sum_i |r_i|

i.e. it scales with the sum of the **magnitudes of the terms**, not with the
magnitude of the result.  The two differ without bound when the terms cancel.  The
textbook example, used as a test below:

    r = (1e16, -1e16, 1.0)

The exact sum is ``1``.  In binary64, ``1e16 + 1 == 1e16`` (1 is below the ulp of
1e16, which is 2), so a naive left-to-right sum returns ``0.0``.  The error is
``1.0``, but ``gamma_3 * |0.0| == 0``: the old bound certifies an error of zero
where the true error is one.  An inward lower envelope built that way can sit
*above* the true value, which is exactly the failure mode that makes pruning
unsafe.

Two remedies are provided, and the code uses the first.

``fsum``-based accumulation (primary)
    ``math.fsum`` is *correctly rounded*: it computes the exact sum of its inputs
    and rounds once.  So ``|fsum(v) - sum(v)| <= 0.5 ulp(fsum(v))``, regardless of
    cancellation, and pushing the result outward by one ulp gives a rigorous
    envelope that is also **tight** -- no ``gamma_n`` pessimism at all.  This is
    strictly better than any ``gamma``-form bound and costs one pass.

``gamma``-form with absolute values (fallback / cross-check)
    ``gamma_{n-1} * fsum(|r_i|)`` -- the textbook bound, stated correctly.  Kept so
    the two can be compared and so the fsum path has an independent check.

Per-term interval arithmetic
    ``RealInterval`` supports ``+``, ``-``, ``*``, ``sqr`` and ``/`` with every
    endpoint rounded **outward** via ``math.nextafter``.  Non-finite endpoints and
    a denominator interval containing zero raise ``IntervalError`` rather than
    propagating ``inf`` or ``nan`` into a comparison that would then silently
    decide a prune (roadmap section 7).

Direction, not proximity
    Every test in ``test_stage3b_r1_1.py`` asserts ``S_lo <= S_exact <= S_hi``
    against an ``mpmath`` reference.  Checking that an interval is "close" to the
    truth would pass for an interval that is close on the wrong side, which is the
    only side that matters.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterable, Optional, Sequence

import numpy as np

__all__ = [
    "IntervalError",
    "RealInterval",
    "down",
    "gamma",
    "signed_sum_interval_fsum",
    "signed_sum_interval_gamma",
    "sum_outward",
    "up",
    "validate_finite",
]

EPS = 2.0 ** -53


class IntervalError(ValueError):
    """Raised when an interval operation cannot be performed soundly.

    Raised rather than returned as ``inf``/``nan``: a non-finite endpoint flowing
    into the pruning comparison would make ``max_remaining < J_lower`` evaluate to
    ``False`` and the search would silently continue, or evaluate unpredictably.
    Failing loudly is the only safe behaviour (roadmap section 7).
    """


def gamma(n: int) -> float:
    """``gamma_n = n eps / (1 - n eps)``."""
    n = int(n)
    if n < 0:
        raise ValueError("n must be non-negative")
    if n == 0:
        return 0.0
    if n * EPS >= 1.0:
        raise OverflowError(f"gamma({n}) undefined: n*eps >= 1")
    return n * EPS / (1.0 - n * EPS)


def down(v: float) -> float:
    """Next float towards -inf; ``-inf`` is a fixed point."""
    v = float(v)
    if math.isnan(v):
        raise IntervalError("NaN cannot be rounded outward")
    return math.nextafter(v, -math.inf)


def up(v: float) -> float:
    """Next float towards +inf; ``+inf`` is a fixed point."""
    v = float(v)
    if math.isnan(v):
        raise IntervalError("NaN cannot be rounded outward")
    return math.nextafter(v, math.inf)


def validate_finite(values, name: str = "values") -> None:
    """Reject NaN/inf inputs explicitly instead of letting them poison an interval."""
    a = np.asarray(values, dtype=np.float64)
    if a.size == 0:
        raise IntervalError(f"{name} is empty")
    if not np.all(np.isfinite(a)):
        n_nan = int(np.count_nonzero(np.isnan(a)))
        n_inf = int(np.count_nonzero(np.isinf(a)))
        raise IntervalError(
            f"{name} contains non-finite entries ({n_nan} NaN, {n_inf} inf); "
            "the floating-point error model does not apply, so no certified "
            "interval can be produced")


@dataclass(frozen=True)
class RealInterval:
    """``[lo, hi]`` with outward-rounded arithmetic."""

    lo: float
    hi: float

    def __post_init__(self) -> None:
        lo, hi = float(self.lo), float(self.hi)
        if math.isnan(lo) or math.isnan(hi):
            raise IntervalError("interval endpoint is NaN")
        if lo > hi:
            raise IntervalError(f"reversed interval [{lo!r}, {hi!r}]")
        object.__setattr__(self, "lo", lo)
        object.__setattr__(self, "hi", hi)

    # -- construction helpers -------------------------------------------------
    @staticmethod
    def exact(v: float) -> "RealInterval":
        """A degenerate interval around an already-exact value (e.g. an integer)."""
        v = float(v)
        if math.isnan(v) or math.isinf(v):
            raise IntervalError("exact() requires a finite value")
        return RealInterval(v, v)

    @staticmethod
    def rounded(v: float) -> "RealInterval":
        """Widen a single rounded float by one ulp on each side."""
        v = float(v)
        if math.isnan(v) or math.isinf(v):
            raise IntervalError("rounded() requires a finite value")
        return RealInterval(down(v), up(v))

    # -- arithmetic -----------------------------------------------------------
    def __add__(self, o: "RealInterval") -> "RealInterval":
        if not isinstance(o, RealInterval):
            return NotImplemented
        lo = self.lo + o.lo
        hi = self.hi + o.hi
        if math.isnan(lo) or math.isnan(hi):
            raise IntervalError("addition produced NaN")
        if math.isinf(lo) or math.isinf(hi):
            raise IntervalError("addition overflowed to infinity")
        return RealInterval(down(lo), up(hi))

    def __sub__(self, o: "RealInterval") -> "RealInterval":
        if not isinstance(o, RealInterval):
            return NotImplemented
        return self + RealInterval(-o.hi, -o.lo)

    def __neg__(self) -> "RealInterval":
        return RealInterval(-self.hi, -self.lo)

    def __mul__(self, o: "RealInterval") -> "RealInterval":
        if not isinstance(o, RealInterval):
            return NotImplemented
        prods = (self.lo * o.lo, self.lo * o.hi, self.hi * o.lo, self.hi * o.hi)
        if any(math.isnan(p) for p in prods):
            raise IntervalError("multiplication produced NaN")
        if any(math.isinf(p) for p in prods):
            raise IntervalError("multiplication overflowed to infinity")
        return RealInterval(down(min(prods)), up(max(prods)))

    def sqr(self) -> "RealInterval":
        if self.lo >= 0.0:
            lo, hi = self.lo * self.lo, self.hi * self.hi
        elif self.hi <= 0.0:
            lo, hi = self.hi * self.hi, self.lo * self.lo
        else:
            lo, hi = 0.0, max(self.lo * self.lo, self.hi * self.hi)
        if math.isinf(hi):
            raise IntervalError("squaring overflowed to infinity")
        return RealInterval(down(lo), up(hi))

    def abs(self) -> "RealInterval":
        if self.lo >= 0.0:
            return self
        if self.hi <= 0.0:
            return RealInterval(-self.hi, -self.lo)
        m = max(-self.lo, self.hi)
        return RealInterval(0.0, up(m))

    def div(self, o: "RealInterval") -> "RealInterval":
        """``self / o``; ``o`` must be strictly away from zero."""
        if o.lo <= 0.0 <= o.hi:
            raise IntervalError(
                "division by an interval containing zero is undefined; E_x must be "
                "certified strictly positive")
        prods = (self.lo / o.lo, self.lo / o.hi, self.hi / o.lo, self.hi / o.hi)
        if any(math.isnan(p) for p in prods):
            raise IntervalError("division produced NaN")
        if any(math.isinf(p) for p in prods):
            raise IntervalError("division overflowed to infinity")
        return RealInterval(down(min(prods)), up(max(prods)))

    def width(self) -> float:
        return self.hi - self.lo

    def contains(self, v: float) -> bool:
        return self.lo <= float(v) <= self.hi


# ----------------------------------------------------------------------
# Signed sums
# ----------------------------------------------------------------------
def signed_sum_interval_fsum(lo_terms: Sequence[float],
                             hi_terms: Sequence[float]) -> RealInterval:
    """Rigorous envelope of ``sum_i r_i`` with ``lo_i <= r_i <= hi_i``.

    Uses ``math.fsum``, which is correctly rounded: its result differs from the
    exact sum of its inputs by at most half an ulp of that result.  One outward
    ulp on each side therefore yields a valid envelope, and -- unlike a
    ``gamma_n`` bound -- it does **not** inflate with the number of terms or with
    the magnitudes of cancelling terms.  Cancellation is handled exactly, which is
    the whole point of this function.
    """
    lo_a = np.asarray(lo_terms, dtype=np.float64).ravel()
    hi_a = np.asarray(hi_terms, dtype=np.float64).ravel()
    if lo_a.shape != hi_a.shape:
        raise IntervalError(f"endpoint arrays differ in shape: {lo_a.shape} vs {hi_a.shape}")
    if lo_a.size == 0:
        raise IntervalError("cannot sum an empty term list")
    validate_finite(lo_a, "lo_terms")
    validate_finite(hi_a, "hi_terms")
    if np.any(lo_a > hi_a):
        bad = int(np.count_nonzero(lo_a > hi_a))
        raise IntervalError(f"{bad} term interval(s) are reversed (lo > hi)")

    s_lo = math.fsum(lo_a.tolist())
    s_hi = math.fsum(hi_a.tolist())
    if math.isinf(s_lo) or math.isinf(s_hi):
        raise IntervalError("sum overflowed to infinity; no finite envelope exists")
    return RealInterval(down(s_lo), up(s_hi))


def signed_sum_interval_gamma(lo_terms: Sequence[float],
                              hi_terms: Sequence[float]) -> RealInterval:
    """The textbook ``gamma_{n-1} * sum|r_i|`` bound, stated correctly.

    Retained as an independent cross-check on :func:`signed_sum_interval_fsum`.
    It is uniformly **wider**: the error term scales with ``sum |r_i|`` rather than
    with the result, so it stays valid under cancellation, but it grows linearly in
    ``n`` where the fsum form does not grow at all.
    """
    lo_a = np.asarray(lo_terms, dtype=np.float64).ravel()
    hi_a = np.asarray(hi_terms, dtype=np.float64).ravel()
    if lo_a.shape != hi_a.shape:
        raise IntervalError("endpoint arrays differ in shape")
    n = lo_a.size
    if n == 0:
        raise IntervalError("cannot sum an empty term list")
    validate_finite(lo_a, "lo_terms")
    validate_finite(hi_a, "hi_terms")

    # Magnitudes that dominate each term's interval, so the bound covers any true
    # value inside [lo_i, hi_i].
    mags = np.maximum(np.abs(lo_a), np.abs(hi_a))
    abs_sum = math.fsum(mags.tolist())
    g = gamma(max(n - 1, 0))

    s_lo = math.fsum(lo_a.tolist())
    s_hi = math.fsum(hi_a.tolist())
    pad = g * abs_sum
    if math.isinf(s_lo - pad) or math.isinf(s_hi + pad):
        raise IntervalError("sum or its error bound overflowed")
    return RealInterval(down(s_lo - pad), up(s_hi + pad))


def sum_outward(values: Iterable[float]) -> RealInterval:
    """Envelope of ``sum(values)`` when the terms are exact float64 values.

    Convenience wrapper for the common case ``lo_i == hi_i``.
    """
    v = list(values)
    return signed_sum_interval_fsum(v, v)
