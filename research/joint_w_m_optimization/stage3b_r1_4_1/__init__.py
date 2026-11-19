"""Stage 3B-R1.4.1: the environment gates R1.4 left open, without touching R1.4.

R1.4 checked round-to-nearest on ``np.add``/``np.multiply``, the subnormal paths,
``np.sqrt``, and ``float(Fraction)`` nearest-ness.  Three gaps remained, and this package
closes them in a **separate version directory**:

1. **CPU architecture was not a refusal condition.**  R1.4's ``sqrt`` guarantee rests on
   IEEE-754 clause 5.4.1 *plus* x86-64 SSE2, but ``run_environment_contract`` accepted any
   machine whose numeric probes happened to pass.  A handful of probes passing on ARM64
   is not evidence that every ``np.sqrt`` and every outward path on ARM64 satisfies the
   assumption.  R1.4.1 restricts certification to the **verified** platform set and
   refuses everything else, rather than widening support on the strength of samples.

2. **Only addition and multiplication were probed.**  R1.3's bounds also use subtraction
   and division.  R1.4.1 adds ``np.subtract`` and ``np.divide`` probes whose expectations
   are derived from **exact rational arithmetic independently of NumPy**, covering both
   signs, exact midpoints, and points strictly above/below a midpoint.

3. **Nearest-ness does not pin the tie direction.**  At an exact midpoint both neighbours
   are equidistant, so R1.4's distance test passes under ties-to-away as well as
   ties-to-even.  R1.4.1 asserts the *direction* at even- and odd-significand midpoints,
   for positive and negative values, in the normal range and at the subnormal boundary.

R1.4 is not modified.  Its contract is re-run and embedded, so every R1.4 numeric result
stays reproducible; on a supported platform R1.4.1 adds refusals, never new arithmetic.

A note on division midpoints
----------------------------
In the **normal** range a quotient of two binary64 values can never be exactly a
midpoint: if ``a/b = m`` with ``m`` a midpoint, then ``m`` has a 54-bit significand, so
``a = m*b`` would need 54 significant bits and would not be representable.  Exact division
midpoints therefore exist only where the spacing is clamped -- the subnormal range -- and
the probes use ``3*2^-1074 / 2`` and ``2^-1074 / 2`` there.  The normal-range division
probes are *near*-midpoint (e.g. ``1/nextafter(1,0)``, which lies strictly above the
midpoint by ``2^-106 + ...``), which is what separates nearest from directed rounding.
"""
from __future__ import annotations

__all__ = ["certified", "environment"]