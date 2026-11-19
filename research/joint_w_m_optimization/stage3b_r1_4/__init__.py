"""Stage 3B-R1.4: closing the numerical environment contract around R1.3.

R1.3's mathematics passed independent review with conditions.  What it did not do was
*check* the machine it runs on: it verified gradual underflow but assumed binary64
round-to-nearest, assumed NumPy's ufunc paths behaved like Python scalars, and tested
``float(Fraction)`` conversion without making that test a gate.  R1.4 closes those gaps
without touching a single R1.3 file.

Modules
-------
``environment``
    Constructive, deterministic runtime probes for the four assumptions the error model
    rests on: round-to-nearest/ties-to-even on **numpy arrays** with both signs;
    subnormal multiply/add, ``nextafter``, ``sqrt`` and FTZ/DAZ on the actual numpy
    paths; ``float(Fraction)`` correct rounding at constructed midpoints and extremes,
    with the supported interpreter declared; and gradual underflow.  Any failure raises
    and certification is refused.  Every probe result is recorded and carried into the
    detection result.

    On ``sqrt`` the guarantee is stated honestly: IEEE-754 clause 5.4.1 *requires* a
    correctly rounded square root and x86-64 SSE2 ``sqrtsd`` implements it.  The
    deterministic cases here **verify** that on this platform; they are not a proof for
    all inputs, and the module says so in its own output.

``certified``
    A safe wrapper over ``certified_bnb_r1_3``.  Runs the contract first, then corrects
    two reported fields:

    * ``explained_abs_err`` is converted **upward** (R1.3 used nearest rounding, so a
      field documented as an error bound could sit below the error it bounds);
    * ``float_down_sat``'s saturation description is corrected to the measured
      three-regime behaviour -- ``+inf`` appears only at the *overflow threshold*
      ``DBL_MAX + ulp/2``, not at ``DBL_MAX``; in between, the returned ``DBL_MAX`` is
      still a legal lower bound, so the algorithm is unchanged and only the prose was
      wrong.

``benchmark_audit``
    Re-runs R1.1 on the R1.3 benchmark's frozen seeds and measures whether reading
    ``candidates[0]`` instead of the candidate matching ``r.k`` mis-stated the historical
    inner-certification rate.  Writes to ``stage3b_r1_4/results/``; R1.3's benchmark and
    results are left byte-for-byte alone.

Nothing in ``stage3b/``, ``stage3b_r1/``, ``stage3b_r1_1/``, ``stage3b_r1_2/`` or
``stage3b_r1_3/`` is modified.
"""
from __future__ import annotations

__all__ = ["benchmark_audit", "certified", "environment"]
