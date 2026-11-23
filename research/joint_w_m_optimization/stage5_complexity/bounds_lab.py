"""Stage 5A (research only): admissible window upper bounds and their tightness.

All bounds here are computed from the EXACT per-sample correlations (samplewise receiver,
B=M, each block q=1 so c_{k,r}=conj(x_r) y_{k+r} is a single dyadic product, exact in
Fraction).  Using exact c isolates the *relaxation* gap from floating-point error, which is
what dominates the H0 pruning weakness.

The inner exact optimum is J*_k = max_{m in Q^M} |m^H c_k|^2 / E_x
                              = (max_{phi in [0,pi/2)} psi_c(phi))^2 / E_x,
psi_c(phi) = sum_r max(|Re(e^{-i phi} c_r)|, |Im(e^{-i phi} c_r)|).

Bounds (all admissible: U >= J*_k):

* ``bound_sum_moduli``  U = (sum_r |c_r|)^2 / E_x.  This is the production B1 relaxation:
  max(|R|,|I|) <= |w| termwise, i.e. relax each QPSK symbol to continuous phase.  Tight only
  when the c_r are phase-coherent (signal); under random phases max(|cos|,|sin|) ~ 0.9 so
  U / J* ~ 1/0.81 ~ 1.23, and combined with the concentration of sum|c| across noise windows
  this yields the weak (~10%) H0 pruning.

* ``bound_component`` / ``bound_triangle``: the production modulus_upper inflates each real
  component by err then takes sqrt; the triangle inequality |c_exact| <= |c_float| + err is
  tighter (sqrt((|Re|+e)^2+(|Im|+e)^2) >= |c_float|+e).  A free but small tightening in the
  float-err regime; with exact c and err=0 both reduce to sum_moduli.

* ``bound_groupwise``: partition the M blocks into G contiguous groups; let
  S_g = max_{phi} sum_{r in g} max(|R_r|,|I_r|) = max_{b_g in Q^{|g|}} |b_g^H c_g| (an exact
  group sweep).  Then max_phi psi_c = max_phi sum_g psi_g <= sum_g max_phi psi_g = sum_g S_g,
  so U = (sum_g S_g)^2 / E_x >= J*_k.  G=M gives sum_moduli (current); G=1 gives J* (tightest).
  Cost G * O((M/G)^2) = O(M^2/G): a tunable tighter bound.  Admissibility proof in
  UPPER_BOUND_ANALYSIS.md.

None of these changes the GLRT statistic; they only bound it from above for pruning.
"""
from __future__ import annotations

import math
from fractions import Fraction

import numpy as np

from ..stage3b_r1_2.exact_phase_sweep import exact_complex_window_optimum_sweep

__all__ = [
    "exact_jstar",
    "bound_sum_moduli",
    "bound_component",
    "bound_triangle",
    "bound_groupwise",
    "group_partition",
]


def _pairs(c_row):
    out = []
    for p in c_row:
        if isinstance(p, tuple):
            out.append((Fraction(p[0]), Fraction(p[1])))
        else:
            z = complex(p)
            out.append((Fraction(z.real), Fraction(z.imag)))
    return out


def _up(x: float) -> float:
    return math.nextafter(x, math.inf)


def exact_jstar(c_row, e_x: Fraction) -> Fraction:
    j, _, _, _ = exact_complex_window_optimum_sweep(c_row, e_x)
    return j


def bound_sum_moduli(c_row, e_x: Fraction) -> Fraction:
    # outward: each nonzero |c_r| rounded up, sum rounded up, square rounded up -> U >= J*.
    # Exact zeros stay zero (stepping up a zero would manufacture a subnormal).
    s = 0.0
    for a, b in _pairs(c_row):
        t = math.hypot(float(a), float(b))
        s += _up(t) if t > 0 else 0.0
    s = _up(s) if s > 0 else 0.0
    return Fraction(_up(s * s) if s > 0 else 0.0) / e_x


def bound_component(c_float, err, e_x: float) -> np.ndarray:
    """Production-style modulus_upper per entry: sqrt((|Re|+err)^2+(|Im|+err)^2)."""
    c = np.asarray(c_float, dtype=np.complex128)
    e = np.asarray(err, dtype=np.float64)
    a = np.abs(c.real) + e
    b = np.abs(c.imag) + e
    return np.sqrt(a * a + b * b)


def bound_triangle(c_float, err, e_x: float) -> np.ndarray:
    """Tighter modulus bound |c_exact| <= |c_float| + err (triangle inequality)."""
    c = np.asarray(c_float, dtype=np.complex128)
    e = np.asarray(err, dtype=np.float64)
    return np.abs(c) + e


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


def bound_groupwise(c_row, e_x: Fraction, G: int) -> Fraction:
    """U = (sum_g S_g)^2 / E_x with S_g the exact group QPSK optimum (e_x=1 within group)."""
    pairs = _pairs(c_row)
    M = len(pairs)
    if G == 1:
        # single group = the exact optimum; return it exactly (no float sqrt/square)
        return exact_jstar(c_row, e_x)
    total = 0.0
    for lo, hi in group_partition(M, G):
        grp = pairs[lo:hi]
        s_g, _, _, _ = exact_complex_window_optimum_sweep(grp, Fraction(1))
        sg = math.sqrt(float(s_g))
        total += _up(sg) if sg > 0 else 0.0
    total = _up(total) if total > 0 else 0.0
    return Fraction(_up(total * total) if total > 0 else 0.0) / e_x