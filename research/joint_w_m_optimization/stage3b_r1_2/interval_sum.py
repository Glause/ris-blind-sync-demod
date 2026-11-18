"""Stage 3B-R1.2: directed rounding primitives, and why ``math.fsum`` is not used.

The question task book section 4 asks
-------------------------------------
``stage3b_r1_1/interval_sum.py`` built its inward envelope on ``math.fsum`` and
justified it with a comment: "``math.fsum`` is correctly rounded".  Section 4 forbids
resting a certification on that comment:

    不要仅凭注释中的 "correctly rounded" 就认为 math.fsum 在所有平台上都能提供
    形式化正确舍入保证。必须核实 Python 和实际运行平台的保证。如果无法提供完整
    依据，采用有明确误差推导的区间方法或精确有理数计算。

CPython's ``math.fsum`` does in fact track the exact partial sum and round once, and
its documentation says so.  But that is an **implementation property of one
interpreter**, not a clause of IEEE-754 or of the C standard, and nothing in this
repository can verify it for the interpreter that will eventually run the published
benchmark.  A certification whose soundness rests on an unverified property of the
host is not a certification.

So R1.2 takes the second of the two options section 4 offers, and the stronger one:
**exact rational arithmetic wherever a verdict is decided, and explicitly derived
``gamma``-form bounds wherever a float64 aggregate is unavoidable.**

``math.fsum`` is not called anywhere in ``stage3b_r1_2``
--------------------------------------------------------
This is a checked fact, not a claim; :func:`verify_no_fsum_dependency` greps the
package sources and is exercised by the test-suite.  The complete list of float64
aggregations R1.2 performs, and what covers each:

``np.sum(y.real**2 + y.imag**2)`` in :func:`stage3b_r1_2.certified_bnb.certified_norm2`
    ``N`` non-negative terms.  Two roundings per term plus the sum give
    ``|s - S| <= gamma_{N+1} * S``; returned as an absolute bound alongside the value,
    so ``residual`` and ``profile_likelihood`` carry a stated uncertainty instead of
    being presented as exact.  ``gamma_{N-1}`` over-covers numpy's pairwise summation
    (whose true bound is ``gamma_{ceil(log2 N)}``), which is the safe direction.

``m.sum(axis=1)`` in :func:`stage3b_r1_2.correlation_bounds.sum_of_moduli_upper`
    ``B`` non-negative terms, inflated by ``gamma_{B-1}`` on the same argument.

``np.correlate`` inside ``fast_scan.fast_block_correlations``
    Not ours to bound from the inside, which is exactly why
    :mod:`stage3b_r1_2.correlation_bounds` derives an external bound against the
    sequential complex128 path it actually executes.

Everything that **decides** something -- which window wins, whether a prune is strict,
whether two windows tie -- is an exact ``Fraction`` comparison, where no summation
error model is needed at all.

What this module provides
-------------------------
The three directed-rounding primitives the exact-to-float boundary rests on, each with
the platform guarantee it needs stated explicitly and each checkable at run time:

``float_down`` / ``float_up``
    Round an exact ``Fraction`` towards ``-inf`` / ``+inf``.  Relies on
    ``float(Fraction)`` being *correctly rounded* -- which, unlike ``fsum``, is not an
    optional extra: CPython implements it as a correctly rounded integer division, and
    :func:`verify_float_of_fraction_is_correctly_rounded` checks the property on this
    interpreter rather than trusting the documentation.
``outward_sqrt``
    Round ``sqrt`` of a float upwards.  Relies on ``np.sqrt`` being correctly rounded,
    which IEEE-754 **does** require of a square root (unlike transcendentals), so this
    one is a standard guarantee rather than an implementation detail.
``sum_nonneg_outward``
    The ``gamma``-form envelope for a sum of non-negative terms, with the derivation
    in the docstring.  Restricted to non-negative input on purpose: that is the case
    where ``sum|r_i| == sum r_i``, so the bound cannot be loosened by cancellation,
    and it is the only case R1.2 actually needs.  Signed sums are not approximated at
    all -- they are computed exactly.
"""
from __future__ import annotations

import ast
import math
from fractions import Fraction
from pathlib import Path

import numpy as np

__all__ = [
    "R12_FLOAT_AGGREGATIONS",
    "float_down",
    "float_up",
    "gamma",
    "outward_sqrt",
    "sum_nonneg_outward",
    "verify_float_of_fraction_is_correctly_rounded",
    "verify_no_fsum_dependency",
]

EPS = 2.0 ** -53

#: The complete inventory of float64 aggregations R1.2 performs, with what bounds
#: each.  Kept as data so a test can assert the inventory is still complete -- i.e.
#: that nobody added a fourth aggregation without deriving a bound for it.
R12_FLOAT_AGGREGATIONS = (
    ("certified_norm2", "np.sum(y.real**2 + y.imag**2)",
     "gamma_{N+1} * S, returned as y_norm2_abs_err"),
    ("sum_of_moduli_upper", "m.sum(axis=1)",
     "gamma_{B-1} inflation of a non-negative row sum"),
    ("fast_block_correlations", "np.correlate (external, sequential complex128)",
     "correlation_error_bound_r12: gamma_{q+1} * (1+gamma_{2q-1}) * sum T_i"),
)


class IntervalError(ValueError):
    """A directed-rounding or bound operation cannot be performed soundly."""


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


def _reject_nonfinite(q, what: str) -> None:
    if isinstance(q, float) and (math.isnan(q) or math.isinf(q)):
        raise IntervalError(f"{what} is not finite; it cannot be rounded outward")


def float_down(q) -> float:
    """Largest float64 ``<= q`` for an exact rational ``q``.

    Used for anything that must not overstate a lower bound -- the incumbent, whose
    optimism is the one error that makes pruning unsound.

    Correctness rests on ``float(Fraction)`` being correctly rounded to nearest, which
    :func:`verify_float_of_fraction_is_correctly_rounded` checks on this interpreter.
    Given that, ``float(q)`` is either exactly ``q`` or within half an ulp of it, so a
    single ``nextafter`` towards ``-inf`` whenever the conversion rounded *up* is
    sufficient -- and is not applied when it rounded down, keeping the result as tight
    as it can be.
    """
    _reject_nonfinite(q, "the value to round down")
    try:
        f = float(q)
    except OverflowError:
        raise IntervalError(
            f"the exact value {q} does not fit in binary64 (|value| >~ 1.8e308); "
            "a directed rounding of it does not exist") from None
    if Fraction(f) > q:
        f = math.nextafter(f, -math.inf)
    return f


def float_up(q) -> float:
    """Smallest float64 ``>= q`` for an exact rational ``q``.  See :func:`float_down`."""
    _reject_nonfinite(q, "the value to round up")
    try:
        f = float(q)
    except OverflowError:
        raise IntervalError(
            f"the exact value {q} does not fit in binary64 (|value| >~ 1.8e308); "
            "a directed rounding of it does not exist") from None
    if Fraction(f) < q:
        f = math.nextafter(f, math.inf)
    return f


def outward_sqrt(v: float) -> float:
    """``sqrt(v)`` rounded up.

    IEEE-754 **requires** a square root to be correctly rounded (it is one of the five
    basic operations, unlike ``exp``/``sin``), so ``fl(sqrt(v)) <= sqrt(v)(1+eps)`` and
    one ``nextafter`` upward yields a float ``>= sqrt(v)``.  This is a standard
    guarantee, not a host-specific one -- the distinction that makes it acceptable
    here where ``math.fsum``'s exactness was not.
    """
    v = float(v)
    if math.isnan(v):
        raise IntervalError("cannot take the square root of NaN outwardly")
    if v < 0.0:
        raise IntervalError(f"sqrt of a negative value {v!r}")
    if math.isinf(v):
        return v
    return math.nextafter(math.sqrt(v), math.inf)


def sum_nonneg_outward(values) -> tuple:
    """Outward envelope of ``sum(values)`` for **non-negative** float64 terms.

    Returns ``(s, err)`` with ``S_exact in [s - err, s + err]``, where ``S_exact`` is
    the exact real sum of the given float64 values (each of which is itself exact).

    Derivation, for a length-``n`` sum with every term ``>= 0``::

        pairwise/sequential accumulation:  |fl(sum) - sum| <= gamma_{n-1} * sum|r_i|
        all terms non-negative           :  sum|r_i| == sum r_i == S
        =>  |s - S| <= gamma_{n-1} * S  <=  gamma_{n-1} * s * (1 + gamma_{n-1})

    so ``err = s * gamma_{n-1} * (1 + gamma_{n-1})`` rounded one ulp outward is valid,
    and ``gamma_{n-1}`` over-covers numpy's pairwise order.  Signed terms are refused
    rather than bounded: with cancellation the honest bound scales with ``sum|r_i|``
    while ``s`` can be near zero, and R1.2 computes such sums exactly instead of
    bounding them -- that is the whole reason :func:`float_down` exists.
    """
    a = np.asarray(values, dtype=np.float64).ravel()
    if a.size == 0:
        raise IntervalError("cannot sum an empty term list")
    if not np.all(np.isfinite(a)):
        raise IntervalError(
            "a non-finite term has no error model; refusing to produce a bound that "
            "would look finite")
    if np.any(a < 0.0):
        raise IntervalError(
            "sum_nonneg_outward requires non-negative terms: under cancellation the "
            "relative form is unsound. Compute signed sums exactly instead.")
    s = float(np.sum(a))
    if math.isinf(s):
        raise IntervalError("the sum overflowed binary64; no finite envelope exists")
    g = gamma(a.size - 1)
    err = math.nextafter(s * g * (1.0 + g), math.inf)
    return s, err


# ----------------------------------------------------------------------
# Verification of the platform properties the primitives rely on
# ----------------------------------------------------------------------
def verify_float_of_fraction_is_correctly_rounded(n_trials: int = 4000,
                                                  seed: int = 20261118) -> dict:
    """Check on *this* interpreter that ``float(Fraction)`` rounds to nearest.

    Section 4 requires the platform guarantee to be verified rather than quoted.  The
    test is direct: for a random exact rational ``q``, neither adjacent float may be
    strictly closer to ``q`` than ``float(q)`` is.  Trials are drawn to include values
    just past a power of two (where the ulp changes), values needing many significant
    bits, and tiny/huge magnitudes.

    Returns a dict of measurements so the report can quote real numbers.
    """
    rng = np.random.default_rng(seed)
    worst_ratio = 0.0
    n_bad = 0
    for i in range(n_trials):
        num = int(rng.integers(1, 10 ** 6))
        den = int(rng.integers(1, 10 ** 6))
        scale = Fraction(2) ** int(rng.integers(-40, 40))
        q = Fraction(num, den) * scale
        if i % 4 == 0:                       # land just past a power of two
            q = Fraction(2) ** int(rng.integers(-20, 20)) + Fraction(1, 3) * Fraction(
                1, 2 ** int(rng.integers(45, 60)))
        f = float(q)
        if f == 0.0 or math.isinf(f):
            continue
        lo = math.nextafter(f, -math.inf)
        hi = math.nextafter(f, math.inf)
        d = abs(Fraction(f) - q)
        d_lo = abs(Fraction(lo) - q)
        d_hi = abs(Fraction(hi) - q)
        nearest = min(d, d_lo, d_hi)
        if d > nearest:
            n_bad += 1
        if nearest > 0:
            worst_ratio = max(worst_ratio, float(d / nearest))
    return {
        "n_trials": n_trials,
        "n_not_nearest": n_bad,
        "worst_distance_ratio_to_nearest": worst_ratio,
        "correctly_rounded": n_bad == 0,
        "verdict": ("float(Fraction) is correctly rounded on this interpreter; "
                    "float_down/float_up are therefore valid"
                    if n_bad == 0 else
                    "float(Fraction) is NOT correctly rounded here; float_down and "
                    "float_up are unsound on this platform and must not be used"),
    }


def verify_no_fsum_dependency(package_dir=None) -> dict:
    """Grep this package's sources and prove no ``fsum`` call exists.

    A comment saying "we do not use fsum" rots the moment someone adds one.  This
    parses every module in the package with ``ast`` and reports any call whose
    function name ends in ``fsum``, plus any import of ``stage3b_r1_1.interval_sum``
    (the module whose soundness rests on fsum's exactness).  The test-suite asserts
    both counts are zero, so the claim in this docstring is enforced.
    """
    here = Path(package_dir) if package_dir is not None else Path(__file__).resolve().parent
    calls: list = []
    imports: list = []
    for path in sorted(here.glob("*.py")):
        if path.name == Path(__file__).name:
            continue                      # this module names fsum in prose and __all__
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Call):
                fn = node.func
                name = fn.attr if isinstance(fn, ast.Attribute) else (
                    fn.id if isinstance(fn, ast.Name) else None)
                if name and name.endswith("fsum"):
                    calls.append(f"{path.name}:{node.lineno}")
            if isinstance(node, ast.ImportFrom) and node.module:
                if node.module.endswith("interval_sum") and "r1_1" in node.module:
                    imports.append(f"{path.name}:{node.lineno}")
    return {
        "n_fsum_calls": len(calls),
        "fsum_call_sites": tuple(calls),
        "n_r1_1_interval_sum_imports": len(imports),
        "r1_1_interval_sum_import_sites": tuple(imports),
        "independent_of_fsum": not calls and not imports,
    }
