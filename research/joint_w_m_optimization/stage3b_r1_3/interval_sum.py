"""Stage 3B-R1.3: directed rounding, exact gamma, and a checked underflow environment.

What R1.2 got wrong here, and what replaces it
----------------------------------------------
Three separate defects, all in the *direction* of a rounding rather than its size:

``gamma(n)`` was a float expression
    ``n * EPS / (1 - n * EPS)`` performs three rounded operations and the last one can
    round **down**.  Measured against the exact rational value, the float result was
    *below* it for 7 of 12 sampled ``n`` (2, 3, 5, 19, 63, 321, 2881), by up to
    2.05e-29.  A coefficient that is supposed to inflate an error bound must never be
    smaller than the quantity it stands for.  :func:`gamma_up` computes it in
    ``Fraction`` and converts with a proved upward rounding.

``1 + gamma`` was added in float
    R1.2 inflated an accumulated sum by ``(1.0 + g_sum)``.  That addition itself
    rounds, and for ``g_sum`` near half an ulp of 1 it can round to exactly 1.0, i.e.
    no inflation at all.  The replacement never forms ``1 + gamma`` in float: every
    accumulation step is rounded outward individually (:func:`add_up_nonneg`), so no
    inflation factor is needed and none can be lost.

Summation relied on numpy's pairwise order
    ``m.sum(axis=1)`` plus a ``gamma_{B-1}`` inflation assumes a bound on numpy's
    pairwise summation.  That bound is real but it is a property of the library, not
    of this code, and it says nothing about the subnormal range.
    :func:`sum_up_nonneg` accumulates term by term with an outward rounding at every
    step, which is rigorous by induction and independent of any library detail.

The underflow floor
-------------------
A relative error model ``|fl(op) - op| <= eps |op|`` is false when the result is
subnormal or flushes to zero.  The correct statement for IEEE-754 binary64 with
gradual underflow is

    |fl(op) - op|  <=  eps * |op|  +  ETA ,        ETA = 2^-1074

because a result that underflows is rounded to a multiple of 2^-1074 and the rounding
error is at most half that spacing, which is below ETA.  :data:`ETA` is exactly
representable (it is the smallest positive subnormal), so no rounding of the constant
itself is needed.  Every bound in R1.3 carries an explicit ``count * ETA`` term
alongside its relative term; that is what makes the subnormal range provable instead
of merely flagged.

Gradual underflow is an environment assumption, so it is CHECKED
--------------------------------------------------------------
With FTZ/DAZ enabled, subnormal results are flushed to zero and ``nextafter`` no longer
steps by 2^-1074, so the whole outward-rounding argument collapses.
:func:`check_underflow_environment` probes it at run time and the search refuses to
certify if the probe fails.  A certification that silently depends on an unchecked
CPU mode is not a certification.
"""
from __future__ import annotations

import math
from fractions import Fraction
from functools import lru_cache

import numpy as np

__all__ = [
    "ETA",
    "EPS",
    "SMALLEST_NORMAL",
    "UnderflowEnvironmentError",
    "add_down_nonneg",
    "add_up_nonneg",
    "check_underflow_environment",
    "div_up",
    "float_down",
    "float_down_sat",
    "float_up",
    "float_up_sat",
    "gamma_exact",
    "gamma_up",
    "mul_down_nonneg",
    "mul_up_nonneg",
    "next_down",
    "next_up",
    "sqrt_up",
    "square_up",
    "sum_down_nonneg",
    "sum_up_nonneg",
    "verify_float_of_fraction_is_correctly_rounded",
]

EPS = 2.0 ** -53
#: Smallest positive subnormal = 2^-1074.  Exactly representable.  Bounds the absolute
#: rounding error of any operation whose result underflows (half the spacing is
#: 2^-1075, which is below ETA).
ETA = 2.0 ** -1074
SMALLEST_NORMAL = 2.2250738585072014e-308
_EPS_FR = Fraction(1, 2) ** 53


class UnderflowEnvironmentError(RuntimeError):
    """The CPU/library does not provide gradual underflow, so no bound here holds."""


# ----------------------------------------------------------------------
# exact rationals -> binary64, with a proved direction
# ----------------------------------------------------------------------
def float_down(q) -> float:
    """Largest float64 ``<= q``.  Raises if ``q`` does not fit in binary64."""
    try:
        f = float(q)
    except OverflowError:
        raise UnderflowEnvironmentError(
            f"the exact value {q} does not fit in binary64; a directed rounding of it "
            "does not exist") from None
    if math.isnan(f) or math.isinf(f):
        raise UnderflowEnvironmentError(f"cannot round {f!r} directedly")
    if Fraction(f) > q:
        f = math.nextafter(f, -math.inf)
    return f


def float_up(q) -> float:
    """Smallest float64 ``>= q``.  Raises if ``q`` does not fit in binary64."""
    try:
        f = float(q)
    except OverflowError:
        raise UnderflowEnvironmentError(
            f"the exact value {q} does not fit in binary64; a directed rounding of it "
            "does not exist") from None
    if math.isnan(f) or math.isinf(f):
        raise UnderflowEnvironmentError(f"cannot round {f!r} directedly")
    if Fraction(f) < q:
        f = math.nextafter(f, math.inf)
    return f


def float_down_sat(q) -> float:
    """``float_down`` that saturates to ``+inf`` instead of raising, for an incumbent.

    Soundness of the saturation, which is the only reason it is allowed: the incumbent
    lower bound is used solely in the strict test ``U_upper < incumbent_lower``.  If the
    exact ``J*`` exceeds the largest finite binary64, then every *finite* ``U_upper`` is
    below it, so ``+inf`` prunes exactly the windows that are provably worse and no
    others.  A window whose own ``U_upper`` is ``+inf`` fails ``inf < inf`` and is solved
    exactly, which is also safe.  So saturation never prunes a window that could win.

    ``float_down`` itself stays strict because it is also used for ``E_x``, where an
    unrepresentable denominator genuinely makes the division undefined and refusing is
    the right answer.
    """
    try:
        return float_down(q)
    except UnderflowEnvironmentError:
        return math.inf if q > 0 else -math.inf


def float_up_sat(q) -> float:
    """``float_up`` that saturates to ``+inf``, for reporting an unrepresentable value.

    Used only for *reported* endpoints (the residual interval), never for a decision.
    An interval whose upper end is ``+inf`` is honest about being unbounded in this
    format; a finite understatement would not be.
    """
    try:
        return float_up(q)
    except UnderflowEnvironmentError:
        return math.inf if q > 0 else -math.inf


@lru_cache(maxsize=4096)
def gamma_exact(n: int) -> Fraction:
    """``gamma_n = n eps / (1 - n eps)`` as an **exact rational**."""
    n = int(n)
    if n < 0:
        raise ValueError("n must be non-negative")
    if n == 0:
        return Fraction(0)
    if n * _EPS_FR >= 1:
        raise OverflowError(f"gamma({n}) undefined: n*eps >= 1")
    return (n * _EPS_FR) / (1 - n * _EPS_FR)


@lru_cache(maxsize=4096)
def gamma_up(n: int) -> float:
    """``gamma_n`` rounded **up** into binary64.  Never below the exact value.

    R1.2's ``n * EPS / (1 - n * EPS)`` was a float expression whose final division
    could round down; measured shortfall against the exact rational for 7 of 12
    sampled ``n``.  Computing in ``Fraction`` and converting with :func:`float_up`
    removes the question entirely.
    """
    return float_up(gamma_exact(n))


# ----------------------------------------------------------------------
# scalar directed operations
# ----------------------------------------------------------------------
def next_up(v: float) -> float:
    return math.nextafter(float(v), math.inf)


def next_down(v: float) -> float:
    return math.nextafter(float(v), -math.inf)


def sqrt_up(v: float) -> float:
    """``sqrt(v)`` rounded up.  IEEE-754 requires sqrt to be correctly rounded."""
    v = float(v)
    if math.isnan(v) or v < 0.0:
        raise UnderflowEnvironmentError(f"sqrt_up of {v!r} is undefined")
    if math.isinf(v):
        return v
    return math.nextafter(math.sqrt(v), math.inf)


def square_up(v: float) -> float:
    """``v*v`` rounded up (one rounding, one outward step)."""
    v = float(v)
    if math.isnan(v):
        raise UnderflowEnvironmentError("square_up of NaN")
    if math.isinf(v):
        return v
    return math.nextafter(v * v, math.inf)


def div_up(num: float, den: float) -> float:
    """``num/den`` rounded up, for ``num >= 0`` and ``den > 0``."""
    num, den = float(num), float(den)
    if math.isnan(num) or math.isnan(den) or den <= 0.0:
        raise UnderflowEnvironmentError(f"div_up({num!r}, {den!r}) is undefined")
    if math.isinf(num):
        return num
    return math.nextafter(num / den, math.inf)


# ----------------------------------------------------------------------
# vectorised outward operations on NON-NEGATIVE arrays
# ----------------------------------------------------------------------
def _check_nonneg(a: np.ndarray, name: str) -> np.ndarray:
    a = np.asarray(a, dtype=np.float64)
    if np.any(np.isnan(a)):
        raise UnderflowEnvironmentError(f"{name} contains NaN; no directed bound exists")
    if np.any(a < 0.0):
        raise UnderflowEnvironmentError(
            f"{name} has negative entries; the outward non-negative operations are "
            "only proved for non-negative inputs (signed sums must be exact)")
    return a


def add_up_nonneg(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Outward upper bound of ``a + b`` for non-negative ``a, b``.

    One rounding, one outward step.  Where the exact sum is zero the result stays
    zero: rounding an exact zero outward would manufacture the smallest subnormal and
    then be mistaken for an underflow, which is the defect R1.2 had.
    """
    a = _check_nonneg(a, "a")
    b = _check_nonneg(b, "b")
    with np.errstate(over="ignore"):
        s = a + b
    return np.where(s > 0.0, np.nextafter(s, np.inf), 0.0)


def mul_up_nonneg(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Outward upper bound of ``a * b`` for non-negative ``a, b``.

    ``np.where((a > 0) & (b > 0), ...)`` is what makes underflow-to-zero safe: if both
    factors are positive the exact product is positive, so stepping up from the
    rounded result (even from 0.0) lands above it, because any exact value that
    flushed to zero is below half the smallest subnormal.  If either factor is exactly
    zero the product is exactly zero and stays zero -- no manufactured subnormal.
    """
    a = _check_nonneg(a, "a")
    b = _check_nonneg(b, "b")
    with np.errstate(over="ignore", under="ignore"):
        p = a * b
    return np.where((a > 0.0) & (b > 0.0), np.nextafter(p, np.inf), 0.0)


def _tree_reduce(arr: np.ndarray, op) -> np.ndarray:
    """Explicit pairwise tree reduction with a directed rounding at every node.

    The order is written here, not inherited from numpy: at each level adjacent pairs
    are combined with ``op`` (which rounds outward or inward as appropriate), and an odd
    tail element is carried up unchanged.  By induction over the levels the result bounds
    the exact sum of all terms, because every internal node bounds the exact sum of its
    own subtree.  **No assumption about numpy's internal summation order is made** --
    that is the whole point of doing the tree explicitly.

    Cost is ``O(log n)`` vectorised passes instead of ``n`` scalar-step passes.  A chain
    accumulation over N=3200 samples cost 97.5 ms inside ``norm2_interval`` -- 55% of the
    entire search -- for a quantity that is only reported.  The tree gives the identical
    guarantee at ~1/100 of the cost, so this is an implementation fix, not a relaxation.
    """
    cur = arr
    while cur.shape[0] > 1:
        n = cur.shape[0]
        half = n // 2
        paired = op(cur[:2 * half:2], cur[1:2 * half:2])
        if n % 2:
            cur = np.concatenate([paired, cur[-1:]])
        else:
            cur = paired
    return cur


def sum_up_nonneg(terms) -> np.ndarray:
    """Outward upper bound of a sum of non-negative terms, by an explicit directed tree.

    ``terms`` is a 2-D array summed along axis 0 (a 1-D array is read as one term).
    Every node rounds outward, so the result dominates the exact sum by induction, in
    the normal and the subnormal range alike, with no ``gamma`` inflation and no
    pairwise-summation assumption.  See :func:`_tree_reduce` for the cost argument.
    """
    arr = np.asarray(terms, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr[None, :]
    if arr.shape[0] == 0:
        raise UnderflowEnvironmentError("cannot sum an empty term list")
    _check_nonneg(arr, "terms")
    # Squeeze the reduced axis so the result has shape (n_columns,), matching what
    # callers index.  The tree leaves a leading axis of length 1; without this a (N, 1)
    # input would return (1, 1) and `result[0]` would be an array, not a scalar.
    return _tree_reduce(arr, add_up_nonneg).reshape(arr.shape[1])


def add_down_nonneg(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Inward lower bound of ``a + b`` for non-negative ``a, b``.

    One rounding, one step towards zero.  An exact zero stays zero: stepping down from
    zero would give a negative number, which is still a valid lower bound but would
    break the non-negativity invariant the callers rely on, and clamping at zero is
    tight because the exact sum of non-negative terms is non-negative.
    """
    a = _check_nonneg(a, "a")
    b = _check_nonneg(b, "b")
    with np.errstate(over="ignore"):
        s = a + b
    return np.maximum(np.nextafter(s, -np.inf), 0.0)


def mul_down_nonneg(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Inward lower bound of ``a * b`` for non-negative ``a, b``.

    If either factor is zero the exact product is zero, so the lower bound is zero --
    not a stepped-down zero.  Otherwise one rounding is covered by one downward step,
    clamped at zero because the exact product is non-negative.
    """
    a = _check_nonneg(a, "a")
    b = _check_nonneg(b, "b")
    with np.errstate(over="ignore", under="ignore"):
        p = a * b
    return np.where((a > 0.0) & (b > 0.0), np.maximum(np.nextafter(p, -np.inf), 0.0), 0.0)


def sum_down_nonneg(terms) -> np.ndarray:
    """Inward lower bound of a sum of non-negative terms, by an explicit directed tree.
    See :func:`sum_up_nonneg`; the guarantee and the cost argument are the same."""
    arr = np.asarray(terms, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr[None, :]
    if arr.shape[0] == 0:
        raise UnderflowEnvironmentError("cannot sum an empty term list")
    _check_nonneg(arr, "terms")
    return _tree_reduce(arr, add_down_nonneg).reshape(arr.shape[1])


# ----------------------------------------------------------------------
# environment checks
# ----------------------------------------------------------------------
def check_underflow_environment() -> dict:
    """Probe gradual underflow and the behaviour the outward argument relies on.

    Checks, each of which would invalidate a bound if it failed:

    1. the smallest positive subnormal exists and equals 2^-1074;
    2. ``nextafter`` steps by exactly that amount in the subnormal range (FTZ/DAZ
       would make subnormals disappear or make the step wrong);
    3. a product that must underflow rounds to zero rather than to a normal number,
       and stepping up from zero exceeds the exact product;
    4. adding two subnormals does not flush to zero.

    Returns the measurements so the report can quote them, and raises
    :class:`UnderflowEnvironmentError` if any check fails.  The search calls this once
    per run rather than trusting the platform.
    """
    tiny = math.nextafter(0.0, 1.0)
    checks = {}
    checks["smallest_subnormal"] = tiny
    checks["smallest_subnormal_is_2^-1074"] = (tiny == ETA)
    checks["nextafter_step_in_subnormal"] = math.nextafter(tiny, math.inf) - tiny
    checks["step_equals_eta"] = (math.nextafter(tiny, math.inf) - tiny == ETA)
    # 2^-600 * 2^-600 = 2^-1200, far below the subnormal floor -> must round to 0
    a = 2.0 ** -600
    prod = a * a
    checks["underflow_product_is_zero"] = (prod == 0.0)
    checks["next_up_from_zero_exceeds_exact"] = (math.nextafter(0.0, 1.0) > 2.0 ** -1200)
    s = tiny + tiny
    checks["subnormal_add_not_flushed"] = (s == 2 * tiny and s > tiny)
    checks["normal_min"] = SMALLEST_NORMAL
    ok = all(checks[k] for k in ("smallest_subnormal_is_2^-1074", "step_equals_eta",
                                 "underflow_product_is_zero",
                                 "next_up_from_zero_exceeds_exact",
                                 "subnormal_add_not_flushed"))
    checks["gradual_underflow_ok"] = ok
    if not ok:
        raise UnderflowEnvironmentError(
            f"the running environment does not provide the gradual-underflow behaviour "
            f"every outward bound here depends on: {checks}. Refusing to certify "
            "rather than reporting a bound that FTZ/DAZ would invalidate.")
    return checks


def verify_float_of_fraction_is_correctly_rounded(n_trials: int = 2000,
                                                  seed: int = 20261119) -> dict:
    """Check on *this* interpreter that ``float(Fraction)`` rounds to nearest.

    :func:`float_down` / :func:`float_up` are only valid if this holds here, so it is
    measured rather than quoted.  For each random exact rational, neither adjacent
    float may be strictly closer than the conversion result.
    """
    rng = np.random.default_rng(seed)
    n_bad = 0
    for i in range(n_trials):
        q = Fraction(int(rng.integers(1, 10 ** 6)), int(rng.integers(1, 10 ** 6)))
        q *= Fraction(2) ** int(rng.integers(-40, 40))
        if i % 4 == 0:
            q = Fraction(2) ** int(rng.integers(-20, 20)) + Fraction(
                1, 3 * 2 ** int(rng.integers(45, 60)))
        f = float(q)
        if f == 0.0 or math.isinf(f):
            continue
        d = abs(Fraction(f) - q)
        d_lo = abs(Fraction(math.nextafter(f, -math.inf)) - q)
        d_hi = abs(Fraction(math.nextafter(f, math.inf)) - q)
        if d > min(d, d_lo, d_hi):
            n_bad += 1
    return {"n_trials": n_trials, "n_not_nearest": n_bad,
            "correctly_rounded": n_bad == 0}
