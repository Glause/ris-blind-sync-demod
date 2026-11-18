"""Stage 3B-R1.3: targeted correctness repair of the R1.2 certification chain.

R1.2 established the right framework -- exact rational optimisation anchored to the
original binary64 input -- and R1.3 does not redesign it.  What R1.3 fixes is the part
R1.2's own summary understated: **computing the inner objective exactly does not by
itself make the outer pruning bound correct.**  Every arrow in

    raw input -> correlation error bound -> window upper bound -> exact inner optimum
              -> safe global pruning -> global optimality proof

has to have an auditable justification, and three of them did not.

The eight findings, and where each is addressed
-----------------------------------------------
``A`` (S1) invalid windows skipped by early termination -- :mod:`certified_bnb`
    R1.2 broke out of a single descending loop on the first strict bound test, checking
    validity only for the window in hand.  Invalid windows later in the order were
    never solved yet were counted as safely pruned.  Reproduced: 17 windows, 13
    invalid, 12 of them left unsolved, two with true ``J* = 0.125`` (not negligible).
    Fixed with two explicit phases -- all invalid windows solved exactly first, then
    valid windows in descending bound order -- so at the stop every remaining window
    is valid and every invalid one is already solved.

``B`` (S1) ``T_i`` construction error not in the bound -- :mod:`correlation_bounds`
    With ``x = y = 1 + j*2^-53``, ties-to-even gives ``fl(1+u) = 1``, so the computed
    ``T~ = 1`` while the exact ``T = (1+u)^2``; the intermediate inequality
    ``acc*(1+gamma_1) >= S`` evaluates to False.  Fixed by constructing every ``T_i``
    outward (two sums and a product, each stepped up) and accumulating outward term by
    term, so no inflation factor is needed and none can round away.

``B'`` (S1) the execution path was not what R1.2 assumed -- :mod:`correlation_bounds`
    Measured on numpy 2.4.3 / Windows AMD64: ``np.correlate`` is not bit-identical to
    explicit sequential complex accumulation for ``q >= 2`` on ordinary data (0/30 at
    q = 2, 20, 320).  R1.3 uses :func:`controlled_block_correlations`, whose order is
    explicit in the source, and derives the bound for exactly that code.

``C`` (S2) ``certified_norm2`` under squared underflow -- :mod:`exact_rational`
    Replaced by :func:`norm2_interval`, a genuine two-sided interval with directed
    rounding on every square, add and accumulation step; valid in the subnormal range.

``D`` (S2) ``sum_of_moduli_upper`` relied on pairwise summation -- :mod:`correlation_bounds`
    Now accumulates term by term with an outward rounding per step, so no library
    summation detail is assumed.

``E`` (S2) ``residual`` omitted ``|float(J*) - J*|`` -- :mod:`exact_rational`
    :func:`residual_interval` carries the norm interval, the rounding of the reported
    ``explained``, and the subtraction, and returns intervals for both ``residual`` and
    ``profile_likelihood``.

``F`` (P2) ``gain_exact`` was a Python ``complex`` -- :mod:`certified_bnb`
    Now four ``Fraction`` fields; the float pair is a separate display field.

``G``/``H`` (P2) contradictory docs and conflated tie counts -- :mod:`exact_rational`
    Enumeration's ``B <= 8`` limit is a *complexity* limit, not a certifiability limit;
    the rational phase sweep is exact for any ``B``.  ``n_optimal_sequences`` and
    ``n_tied_at_selected_parameter`` are now separate fields with separate meanings.

Also new: ``gamma`` is computed in ``Fraction`` and rounded up (R1.2's float expression
was below the exact value for 7 of 12 sampled ``n``), and gradual underflow is probed at
run time rather than assumed -- with FTZ/DAZ the search refuses to certify.

Nothing in ``stage3b/``, ``stage3b_r1/``, ``stage3b_r1_1/`` or ``stage3b_r1_2/`` is
modified.  R1.2's verified exact inner solvers are imported unchanged; re-implementing
them would create a second copy to keep in sync for no gain.
"""
from __future__ import annotations

__all__ = [
    "certified_bnb",
    "correlation_bounds",
    "exact_rational",
    "interval_sum",
]
