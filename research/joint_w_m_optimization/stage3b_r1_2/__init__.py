"""Stage 3B-R1.2: global-optimality certification anchored to the original input.

R1.1 proved things exactly -- about the wrong quantity.  Its ``Fraction`` arithmetic
was applied to the float64 block correlations ``all_c[k]`` and to
``float(pulse_energy(x))``, so the certified objective was ``|b^H c~|^2 / E~_x``,
not the ``|b^H c|^2 / E_x`` that the received data ``y`` and reference ``x`` define.
Measured on a real record the two differ by 2.8e-17 to 1.7e-16 relative, and
``E~_x`` differs from the exact ``E_x`` by 1.8e-17 relative -- small numbers, but
they are the same size as the gaps that decide a prune, and a proof about ``J~`` is
not a proof about ``J``.

R1.2 rebuilds the chain so that every certified statement refers to the original
binary64 input:

``exact_rational``
    ``E_x`` and, for each *solved* window, ``c_{k,r}`` recomputed from the raw
    ``x`` and ``y`` in ``Fraction``.  Also the two exact inner solvers: an ``O(B)``
    rational closed form for the positive-real gain (valid for any ``B``, because
    ``max(|Re c_r|,|Im c_r|)`` is always *one of* ``+-Re c_r, +-Im c_r`` and hence
    rational -- no radical ever appears), and ``4^B`` enumeration for the complex
    gain at ``B <= 8``.  Plus the exact rational tightness certificate that settles
    ``J* = J(b)`` without any phase information.  ``J_true``, ``J_float`` and their
    difference are reported as three separate numbers, never collapsed into one.

``exact_phase_sweep``
    The complex-gain inner optimum as an exact rational for **any** ``B``.
    Substituting ``t = tan(phi)`` turns every event location into a rational root of
    ``[(a-b) + t(a+b)] * [(a+b) + t(b-a)] = 0`` and every candidate objective into a
    ratio of rationals, so ``max_b |b^H c|^2`` needs no irrational extension and no
    ``4^B`` enumeration.  ``O(B^2)`` rational operations; validated against
    enumeration on 118 cases at ``B = 1..7`` with zero mismatches.

``correlation_bounds``
    The error bound re-derived against the code that runs -- ``np.correlate`` with a
    length-``q_r`` kernel accumulates sequentially in complex128 -- and covering three
    holes in R1's derivation: the rounding of the bound's own accumulation (whose
    correct model is ``gamma_{2q-1}``, not ``gamma_{q-1}``), subnormal/overflow inputs
    that R1 merely counted instead of refusing, and the ``hypot`` rounding that R1.1
    paid for with a single ``np.spacing``.  Returns a validity mask, and windows whose
    bound is not valid are solved rather than trusted.

``certified_bnb``
    ``certified_bnb_r1_2``: a new entry point wiring exact ``E_x``, certified upper
    bounds for all ``L`` windows, exact per-window inner optima, an exact rational
    incumbent, strict ``<`` pruning, and a final verdict decided by comparing exact
    rationals.  Four statuses -- ``CERTIFIED_UNIQUE``, ``CERTIFIED_TIED_MIN_K``,
    ``UNRESOLVED``, plus ``CertificationError`` for inputs the model does not cover.

Nothing in ``stage3b/``, ``stage3b_r1/`` or ``stage3b_r1_1/`` is modified; R1.1 stays
as the historical version and its published numbers still refer to its own code.

What is still genuinely limited
-------------------------------
The exact route is not free.  The sweep costs ``O(B^2)`` rational operations per
*solved* window -- measured 5.4 ms at ``B = 16``, 395 ms at ``B = 160``, 1.53 s at
``B = 320`` -- so a low-SNR samplewise run that solves hundreds of windows pays it
hundreds of times.  ``allow_exact_sweep=False`` buys the speed back at the price of
an ``UNRESOLVED`` verdict; the trade is the caller's to make explicitly, never silent.

The bound is also honest about being a bound, not a measurement: ``U_upper`` is
derived for the non-FMA four-multiply complex product and for ``np.correlate``'s
sequential accumulation.  FMA contraction or pairwise summation only *reduces* the
true error, so the bound stays valid, but a future numpy that re-associates in a
data-dependent way beyond pairwise would need the derivation redone -- which is why
the executed path is written down instead of assumed.
"""
from __future__ import annotations

__all__ = [
    "certified_bnb",
    "correlation_bounds",
    "exact_phase_sweep",
    "exact_rational",
]
