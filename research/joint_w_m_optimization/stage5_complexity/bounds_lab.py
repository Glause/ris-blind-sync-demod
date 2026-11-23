"""Stage 5A-R1 (research only): admissible window upper bounds with STRICT rational
upward envelopes (certifiable), plus clearly-labelled float approximations.

All certified bounds are computed from the EXACT per-sample correlations (samplewise
receiver, B=M, each block q=1 so c_{k,r}=conj(x_r) y_{k+r} is a single dyadic product, exact
in Fraction).  The inner exact optimum is
    J*_k = max_{m in Q^M} |m^H c_k|^2 / E_x = (max_phi psi_c(phi))^2 / E_x,
    psi_c(phi) = sum_r max(|Re(e^{-i phi} c_r)|, |Im(e^{-i phi} c_r)|).

R1 fix (P1-02): Stage 5A used a single ``math.nextafter`` ULP step after cumulative float
arithmetic, which does NOT guarantee the accumulated result stays an upper bound.  Here every
square root is replaced by a **strict rational upward envelope** built with integer square
roots (``_sqrt_upper``), all sums / squares / divisions are exact ``Fraction`` operations, and
admissibility ``U >= J*`` is verified in the rational domain (no float tolerance).

Three tiers are kept distinct:
* **mathematically admissible** — the inequality U >= J* holds in exact real arithmetic
  (proved in UPPER_BOUND_ANALYSIS.md);
* **float approximation** — ``bound_triangle`` / ``bound_component`` evaluate the admissible
  expression in binary64 with round-to-nearest; useful for tightness studies but NOT a
  certificate (rounding can dip below the true value);
* **certifiable strict upward envelope** — ``bound_sum_moduli``, ``bound_groupwise``,
  ``bound_triangle_certified``, ``bound_component_certified`` use only exact rational ops and
  ``_sqrt_upper``, so the returned Fraction is provably >= the exact bound >= J*.

The certified float-input variants (``*_certified``) additionally assume ``err >=
|c_float - c_exact|`` (an input contract supplied in production by
``stage3b_r1_3.correlation_bounds.correlation_error_bound_r13``); that assumption is stated
here and must be verified by the caller, it is not re-derived in this module.

None of these changes the GLRT statistic; they only bound it from above for pruning.
"""
from __future__ import annotations

import math
from fractions import Fraction

import numpy as np

from ..stage3b_r1_2.exact_phase_sweep import exact_complex_window_optimum_sweep

__all__ = [
    "exact_jstar",
    "sqrt_upper",
    "bound_sum_moduli",
    "bound_groupwise",
    "bound_component",
    "bound_triangle",
    "bound_component_certified",
    "bound_triangle_certified",
    "group_partition",
]

#: denominator scale for the rational sqrt envelope; relative slack ~ 2^-64
_SQRT_D = 1 << 64


def _pairs(c_row):
    out = []
    for p in c_row:
        if isinstance(p, tuple):
            out.append((Fraction(p[0]), Fraction(p[1])))
        else:
            z = complex(p)
            out.append((Fraction(z.real), Fraction(z.imag)))
    return out


def sqrt_upper(x: Fraction) -> Fraction:
    """Strict rational upward envelope of sqrt(x) for x >= 0 (P1-02 core).

    Write x = p/q (p>=0, q>0).  Choose D = _SQRT_D and let v be the MINIMAL integer with
    q*v^2 >= p*D^2.  Then (v/D)^2 >= p/q, i.e. v/D >= sqrt(x).  v is obtained from
    ``math.isqrt`` plus exact integer increment / decrement correction, so no floating point
    enters the certificate.  x == 0 returns exactly 0.
    """
    if x < 0:
        raise ValueError("sqrt_upper requires x >= 0")
    p, q = x.numerator, x.denominator
    if p == 0:
        return Fraction(0)
    D = _SQRT_D
    N = p * D * D
    v = math.isqrt(N // q)
    while v * v * q < N:
        v += 1
    while v > 0 and (v - 1) * (v - 1) * q >= N:
        v -= 1
    return Fraction(v, D)


def exact_jstar(c_row, e_x: Fraction) -> Fraction:
    j, _, _, _ = exact_complex_window_optimum_sweep(c_row, e_x)
    return j


def bound_sum_moduli(c_row, e_x: Fraction) -> Fraction:
    """Certified U = (sum_r |c_r|)^2 / E_x, all-rational upward envelope.

    |c_r| = sqrt(a_r^2+b_r^2) <= sqrt_upper(a_r^2+b_r^2); the sum, square and division are
    exact Fraction ops, so U >= (sum |c_r|)^2/E_x >= J*.
    """
    total = Fraction(0)
    for a, b in _pairs(c_row):
        total += sqrt_upper(a * a + b * b)
    return (total * total) / e_x


def bound_groupwise(c_row, e_x: Fraction, G: int) -> Fraction:
    """Certified U_G = (sum_g S_g)^2 / E_x, S_g = exact group QPSK optimum (e_x=1).

    Each S_g = sqrt(s_g) with s_g an exact Fraction from the group sweep; replaced by
    sqrt_upper(s_g); group sums / final square / division all exact Fraction.  G=1 returns
    the exact J* (no envelope needed); G=M reduces to bound_sum_moduli (singleton groups have
    s_g = |c_r|^2).  Admissible: max_phi sum_g psi_g <= sum_g max_phi psi_g = sum_g S_g.
    """
    pairs = _pairs(c_row)
    M = len(pairs)
    if G == 1:
        return exact_jstar(c_row, e_x)
    total = Fraction(0)
    for lo, hi in group_partition(M, G):
        grp = pairs[lo:hi]
        s_g, _, _, _ = exact_complex_window_optimum_sweep(grp, Fraction(1))
        total += sqrt_upper(s_g)
    return (total * total) / e_x


def group_partition(M: int, G: int) -> list:
    """Contiguous groups of sizes as equal as possible; G=M -> singletons, G=1 -> one group."""
    if not (1 <= G <= M):
        raise ValueError("need 1 <= G <= M")
    base, rem = divmod(M, G)
    groups, lo = [], 0
    for g in range(G):
        size = base + (1 if g < rem else 0)
        groups.append((lo, lo + size))
        lo += size
    return groups


# ----------------------------------------------------------------------
# float approximations (NOT certificates) -- kept for tightness studies only
# ----------------------------------------------------------------------
def bound_component(c_float, err, e_x: float) -> np.ndarray:
    """FLOAT approximation of sqrt((|Re|+err)^2+(|Im|+err)^2).  Admissible in exact real
    arithmetic given err >= |c_float-c_exact|, but round-to-nearest eval is NOT a certificate.
    Use bound_component_certified for a provable upper bound."""
    c = np.asarray(c_float, dtype=np.complex128)
    e = np.asarray(err, dtype=np.float64)
    a = np.abs(c.real) + e
    b = np.abs(c.imag) + e
    return np.sqrt(a * a + b * b)


def bound_triangle(c_float, err, e_x: float) -> np.ndarray:
    """FLOAT approximation of |c_float|+err (triangle inequality).  Admissible in exact real
    arithmetic given the err contract, but NOT a certificate in binary64.  Use
    bound_triangle_certified for a provable upper bound."""
    c = np.asarray(c_float, dtype=np.complex128)
    e = np.asarray(err, dtype=np.float64)
    return np.abs(c) + e


# ----------------------------------------------------------------------
# certifiable rational envelopes for the float-input modulus bounds
# ----------------------------------------------------------------------
def bound_triangle_certified(c_float, err) -> list:
    """Per-entry certified Fraction >= |c_float| + err >= |c_exact| (given err contract).

    |c_float| = sqrt(re^2+im^2) with re,im exact dyadic Fractions; envelope via sqrt_upper;
    adding Fraction(err) is exact.  No float arithmetic in the certificate.
    """
    c = np.asarray(c_float, dtype=np.complex128)
    e = np.asarray(err, dtype=np.float64)
    out = []
    for z, ee in zip(c.ravel(), e.ravel()):
        re, im = Fraction(float(z.real)), Fraction(float(z.imag))
        out.append(sqrt_upper(re * re + im * im) + Fraction(float(ee)))
    return out


def bound_component_certified(c_float, err) -> list:
    """Per-entry certified Fraction >= sqrt((|Re|+err)^2+(|Im|+err)^2) >= |c_exact|.

    (|Re|+err) and (|Im|+err) are exact Fractions; their squares and sum are exact; the outer
    sqrt uses sqrt_upper.  Provably >= the component expression >= triangle >= |c_exact|.
    """
    c = np.asarray(c_float, dtype=np.complex128)
    e = np.asarray(err, dtype=np.float64)
    out = []
    for z, ee in zip(c.ravel(), e.ravel()):
        ef = Fraction(float(ee))
        a = abs(Fraction(float(z.real))) + ef
        b = abs(Fraction(float(z.imag))) + ef
        out.append(sqrt_upper(a * a + b * b))
    return out