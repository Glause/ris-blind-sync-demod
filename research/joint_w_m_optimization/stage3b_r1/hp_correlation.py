"""Stage 3B-R1, Problem A: high-precision audit of the *raw* block correlations.

The gap this closes
-------------------
``stage3b.certified.audit_against_high_precision`` takes the already-computed
float64 ``all_c`` and does its high-precision work from there.  That validates
the *bound arithmetic* but it cannot validate the *correlation error bound*
itself, because the thing the bound is supposed to cover -- the difference between
the float64 ``c_{k,r}`` and the exact value of ``sum_i conj(x_i) y_{k+i}`` -- was
never measured against an independent reference.  This module computes that
reference directly from the raw binary64 ``x`` and ``y``.

Re-derivation of the complex product error (the Stage 3B bound was too tight)
------------------------------------------------------------------------------
Stage 3B used ``e = gamma_{q_r+2} * sum_i |x_i| |y_{k+i}|``, which is the *real*
summation bound with a fudge factor.  A complex product is not one rounding.
With ``z = a + bi``, ``w = c + di`` and the ordinary four-multiply form

    Re(zw) = ac - bd,     Im(zw) = ad + bc,

IEEE-754 binary64 without FMA performs four rounded multiplies and two rounded
additions.  Bounding each:

    |fl(ac) - ac| <= eps|ac|,  |fl(bd) - bd| <= eps|bd|
    |fl(t1 - t2) - (ac - bd)| <= eps|ac| + eps|bd| + eps|fl(t1-t2)|
                              <= gamma_2 (|ac| + |bd|)

and identically for the imaginary part, so with ``T(z,w) = (|a|+|b|)(|c|+|d|)``

    |fl(zw) - zw| <= |dRe| + |dIm| <= gamma_2 * T(z,w).

Note ``T(z,w) <= 2 |z| |w|`` and equality is attained when ``|Re| = |Im|`` for both
operands -- which is *exactly* the case for a unit-modulus LFM sample at 45 degrees
multiplied by a QPSK-weighted received sample.  Summing ``q_r`` products adds the
accumulation term ``gamma_{q_r-1} * sum |fl(p_i)|``, and because
``|fl(p_i)| <= (1 + gamma_2) T_i`` and ``|p_i| <= T_i``, the identity
``gamma_a + gamma_b + gamma_a gamma_b = gamma_{a+b}`` collapses the total to

    BOXED:  |fl(c_{k,r}) - c_{k,r}^exact|  <=  gamma_{q_r+1} * sum_{i in I_r} T_i
            T_i = (|Re x_i| + |Im x_i|) * (|Re y_{k+i}| + |Im y_{k+i}|)

Stage 3B's bound replaced ``sum T_i`` by ``sum |x_i||y_{k+i}|``, which is smaller by
up to a factor of 2, while the ``gamma`` index only grew by one (a factor
``(q_r+2)/(q_r+1) -> 1``).  **The old bound can therefore be violated by up to
about 2x**, and the violation grows with the block length rather than shrinking.
It is replaced here, not patched with a larger fudge factor, because the derivation
above is what makes the new one auditable.

Why ``T_i`` and not ``|x_i||y_{k+i}|`` is also *cheaper* to justify: ``|Re|`` and
``|Im|`` are exact operations in IEEE-754 (a sign flip), so ``T_i`` is built from
exact inputs with only the two sums and one product rounded -- and those are
covered by the same ``gamma`` bookkeeping.

High-precision input fidelity
-----------------------------
``mpmath.mpf(<float>)`` converts a binary64 value **exactly**, because mpf is
itself a binary floating-point type with arbitrary precision.  Converting through
``str()`` or through ``Decimal(str(v))`` would round to 17 significant digits and
silently lose the low bits -- which is precisely the failure mode section 2.1 warns
about.  Every conversion here goes ``float -> mpf`` directly, and
``test_hp_conversion_is_bit_exact`` pins that property.

Scope limits stated rather than assumed
---------------------------------------
The bound assumes the *non-FMA* four-multiply complex product.  If numpy's loop is
compiled with FMA contraction the true error is **smaller**, so the bound stays
valid -- it is conservative in that direction.  It does NOT cover:

* overflow to ``inf`` (the bound becomes meaningless); callers must check;
* underflow to subnormal, where relative error is unbounded -- handled by
  reporting ``subnormal_terms`` so a user can see it happened;
* a summation algorithm whose error exceeds ``gamma_{q-1}``, e.g. one that
  re-associates in a data-dependent way beyond pairwise.  Pairwise summation is
  *better* than ``gamma_{q-1}``, so numpy's default is covered.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional, Sequence

import numpy as np

from ..model import block_correlations, block_correlations_at
from ..fast_scan import block_correlations_subset, fast_block_correlations
from ..segmentation import Segmentation

__all__ = [
    "CorrelationBoundReport",
    "correlation_error_bound_legacy",
    "correlation_error_bound_v2",
    "gamma",
    "hp_block_correlations",
    "mp_of",
    "verify_correlation_bound",
]

EPS = 2.0 ** -53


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


def mp_of(z) -> "mpmath.mpc":
    """Exact binary64 -> mpmath conversion.  Never routes through a decimal string."""
    from mpmath import mpc, mpf
    z = complex(z)
    return mpc(mpf(z.real), mpf(z.imag))


def _T_terms(x: np.ndarray, y_win: np.ndarray) -> np.ndarray:
    """``T_i = (|Re x_i| + |Im x_i|)(|Re y_i| + |Im y_i|)``, elementwise.

    ``|.|`` is exact in IEEE-754, so the only rounding is in the two sums and the
    product; those are absorbed by the ``gamma`` bookkeeping in the caller.
    """
    ax = np.abs(np.real(x)) + np.abs(np.imag(x))
    ay = np.abs(np.real(y_win)) + np.abs(np.imag(y_win))
    return ax * ay


def hp_block_correlations(y: np.ndarray, x: np.ndarray, seg: Segmentation,
                          ks: Sequence[int], dps: int = 60) -> np.ndarray:
    """Exact ``c_{k,r} = sum_{i in I_r} conj(x_i) y_{k+i}`` in ``dps``-digit arithmetic.

    Returns a complex ``object`` array of shape ``(len(ks), B)`` holding mpmath
    values, so no precision is lost on the way out.  The float64 ``x`` and ``y``
    are lifted with :func:`mp_of`, which is bit-exact.
    """
    from mpmath import mp
    mp.dps = int(dps)
    y = np.asarray(y, dtype=np.complex128).ravel()
    x = np.asarray(x, dtype=np.complex128).ravel()
    if x.size != seg.M:
        raise ValueError("reference length must equal M")
    bounds = seg.boundaries
    x_hp = [mp_of(v).conjugate() for v in x]        # conj is exact
    out = np.empty((len(ks), seg.B), dtype=object)
    for row, k in enumerate(ks):
        k = int(k)
        y_hp = [mp_of(v) for v in y[k:k + seg.M]]
        for r in range(seg.B):
            lo, hi = bounds[r], bounds[r + 1]
            acc = x_hp[0] * 0                        # exact zero of the right type
            for i in range(lo, hi):
                acc = acc + x_hp[i] * y_hp[i]
            out[row, r] = acc
    return out


def correlation_error_bound_v2(y: np.ndarray, x: np.ndarray, seg: Segmentation,
                               all_c: Optional[np.ndarray] = None) -> np.ndarray:
    """The re-derived bound ``e[k,r] = gamma_{q_r+3} * sum_{i in I_r} T_i``.

    ``gamma_{q_r+1}`` is what the derivation gives; two extra units are carried to
    cover the rounding of ``T_i`` itself (two sums and one product) and the
    accumulation of ``sum_i T_i`` over the block.  This is deliberate slack in the
    *safe* direction and is disclosed rather than hidden.
    """
    y = np.asarray(y, dtype=np.complex128).ravel()
    x = np.asarray(x, dtype=np.complex128).ravel()
    L = y.size - seg.M + 1
    if L < 1:
        raise ValueError("record shorter than the reference pulse")
    bounds = seg.boundaries
    out = np.empty((L, seg.B), dtype=np.float64)
    ax = np.abs(np.real(x)) + np.abs(np.imag(x))          # exact per element
    ay_all = np.abs(np.real(y)) + np.abs(np.imag(y))
    for r in range(seg.B):
        lo, hi = bounds[r], bounds[r + 1]
        q = hi - lo
        g = gamma(q + 3)
        w = ax[lo:hi]
        acc = np.zeros(L, dtype=np.float64)
        for j in range(q):
            acc += w[j] * ay_all[lo + j: lo + j + L]
        # one outward ulp per block for the float64 accumulation of sum T_i
        out[:, r] = np.nextafter(g * acc, np.inf)
    return out


def correlation_error_bound_legacy(y: np.ndarray, x: np.ndarray, seg: Segmentation,
                                   all_c: Optional[np.ndarray] = None) -> np.ndarray:
    """The Stage 3B bound, kept so the two can be compared on identical inputs.

    ``gamma_{q_r+2} * sum_i |x_i| |y_{k+i}|`` -- derived from the *real* summation
    formula and therefore too tight for a complex product by up to ~2x.  Retained
    only to demonstrate the violation empirically; never use it for pruning.
    """
    y = np.asarray(y, dtype=np.complex128).ravel()
    x = np.asarray(x, dtype=np.complex128).ravel()
    L = y.size - seg.M + 1
    bounds = seg.boundaries
    abs_x = np.abs(x)
    abs_y = np.abs(y)
    out = np.empty((L, seg.B), dtype=np.float64)
    for r in range(seg.B):
        lo, hi = bounds[r], bounds[r + 1]
        q = hi - lo
        g = gamma(q + 2)
        w = abs_x[lo:hi]
        acc = np.zeros(L, dtype=np.float64)
        for j in range(q):
            acc += w[j] * abs_y[lo + j: lo + j + L]
        out[:, r] = g * acc
    return out


@dataclass(frozen=True)
class CorrelationBoundReport:
    """Outcome of comparing every float64 correlation route against the HP oracle."""

    n_compared: int
    worst_abs_error: float
    worst_ratio_v2: float
    worst_ratio_legacy: float
    n_violations_v2: int
    n_violations_legacy: int
    violations_legacy: tuple
    violations_v2: tuple
    max_q: int
    max_T_over_absprod: float
    n_subnormal_terms: int
    n_nonfinite: int
    routes: dict
    max_route_disagreement: float

    def as_dict(self) -> dict:
        return {
            "n_compared": self.n_compared,
            "worst_abs_error": self.worst_abs_error,
            "worst_ratio_v2": self.worst_ratio_v2,
            "worst_ratio_legacy": self.worst_ratio_legacy,
            "n_violations_v2": self.n_violations_v2,
            "n_violations_legacy": self.n_violations_legacy,
            "violations_legacy_sample": list(self.violations_legacy[:8]),
            "violations_v2_sample": list(self.violations_v2[:8]),
            "max_block_length_q": self.max_q,
            "max_T_over_abs_product": self.max_T_over_absprod,
            "n_subnormal_terms": self.n_subnormal_terms,
            "n_nonfinite": self.n_nonfinite,
            "max_route_disagreement": self.max_route_disagreement,
            "routes_compared": sorted(self.routes),
        }


def verify_correlation_bound(y: np.ndarray, x: np.ndarray, seg: Segmentation,
                             ks: Sequence[int], dps: int = 60,
                             routes: Sequence[str] = ("fast", "at", "model", "subset", "pyloop"),
                             ) -> CorrelationBoundReport:
    """Compare every float64 route and both error bounds against the HP oracle.

    ``routes`` defaults to five *different accumulation orders* for the same
    mathematical quantity, because section 2.1 requires the bound to hold for the
    order numpy actually used, and the only honest way to know that is to test
    several and require the bound to cover all of them.
    """
    y = np.asarray(y, dtype=np.complex128).ravel()
    x = np.asarray(x, dtype=np.complex128).ravel()
    ks = [int(k) for k in ks]
    hp = hp_block_correlations(y, x, seg, ks, dps=dps)

    e_v2 = correlation_error_bound_v2(y, x, seg)
    e_leg = correlation_error_bound_legacy(y, x, seg)

    c_fast = fast_block_correlations(y, x, seg)
    c_model = block_correlations(y, x, seg)
    route_vals: dict[str, np.ndarray] = {"fast": c_fast[ks], "model": c_model[ks]}
    if "at" in routes:
        route_vals["at"] = np.stack([block_correlations_at(y, x, seg, k) for k in ks])
    if "subset" in routes:
        route_vals["subset"] = block_correlations_subset(y, x, seg, ks)
    if "pyloop" in routes:
        # An explicit Python loop: a fourth, wholly independent accumulation order.
        pl = np.empty((len(ks), seg.B), dtype=np.complex128)
        for a, k in enumerate(ks):
            for r in range(seg.B):
                lo, hi = seg.boundaries[r], seg.boundaries[r + 1]
                acc = 0j
                for i in range(lo, hi):
                    acc += np.conj(x[i]) * y[k + i]
                pl[a, r] = acc
        route_vals["pyloop"] = pl

    worst_abs = 0.0
    worst_r_v2 = 0.0
    worst_r_leg = 0.0
    viol_v2: list = []
    viol_leg: list = []
    n_cmp = 0
    max_route = 0.0
    n_sub = 0
    n_nonfinite = 0

    for a, k in enumerate(ks):
        for r in range(seg.B):
            exact = hp[a, r]
            for rname, arr in route_vals.items():
                fl = complex(arr[a, r])
                if not (math.isfinite(fl.real) and math.isfinite(fl.imag)):
                    n_nonfinite += 1
                    continue
                err = abs(mp_of(fl) - exact)
                err_f = float(err)
                n_cmp += 1
                worst_abs = max(worst_abs, err_f)
                b_v2 = float(e_v2[k, r])
                b_leg = float(e_leg[k, r])
                if b_v2 > 0:
                    worst_r_v2 = max(worst_r_v2, err_f / b_v2)
                    if err_f > b_v2:
                        viol_v2.append((k, r, rname, err_f, b_v2))
                if b_leg > 0:
                    worst_r_leg = max(worst_r_leg, err_f / b_leg)
                    if err_f > b_leg:
                        viol_leg.append((k, r, rname, err_f, b_leg))
            # route-to-route spread, and subnormal detection
            vals = [complex(v[a, r]) for v in route_vals.values()]
            if vals:
                spread = max(abs(p - q) for p in vals for q in vals)
                max_route = max(max_route, float(spread))
            for v in vals:
                for part in (v.real, v.imag):
                    if part != 0.0 and abs(part) < 2.2250738585072014e-308:
                        n_sub += 1

    # How much larger sum(T_i) is than sum(|x||y|) -- the factor the legacy bound missed.
    max_ratio = 0.0
    for r in range(seg.B):
        lo, hi = seg.boundaries[r], seg.boundaries[r + 1]
        for k in ks:
            T = float(np.sum(_T_terms(x[lo:hi], y[k + lo:k + hi])))
            A = float(np.sum(np.abs(x[lo:hi]) * np.abs(y[k + lo:k + hi])))
            if A > 0:
                max_ratio = max(max_ratio, T / A)

    return CorrelationBoundReport(
        n_compared=n_cmp,
        worst_abs_error=worst_abs,
        worst_ratio_v2=worst_r_v2,
        worst_ratio_legacy=worst_r_leg,
        n_violations_v2=len(viol_v2),
        n_violations_legacy=len(viol_leg),
        violations_legacy=tuple(viol_leg),
        violations_v2=tuple(viol_v2),
        max_q=max(seg.lengths),
        max_T_over_absprod=max_ratio,
        n_subnormal_terms=n_sub,
        n_nonfinite=n_nonfinite,
        routes={k: None for k in route_vals},
        max_route_disagreement=max_route,
    )
