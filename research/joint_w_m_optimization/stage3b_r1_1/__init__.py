"""Stage 3B-R1.1: end-to-end numerical certification of the bound-pruned search.

R1 built the individual pieces -- a re-derived correlation error bound, a
high-precision correlation oracle, per-candidate intervals, deterministic tie
constructions.  R1.1 addresses the four gaps that stopped those pieces from
amounting to a certified *algorithm*:

Problem A -- ``interval_sum``
    The signed-sum envelope in ``stage3b.certified`` scaled its error term by the
    magnitude of the *result* (``gamma_B * |s|``) instead of the sum of the
    magnitudes of the *terms*.  Under cancellation the result can be near zero
    while the error is large, so an "inward" lower bound could sit above the truth
    -- the one direction that makes pruning unsafe.  Replaced by
    ``math.fsum``-based accumulation, which is correctly rounded and therefore
    needs no term-magnitude inflation at all, plus a correctly stated
    ``gamma_{n-1} * sum|r_i|`` form kept as an independent cross-check.

Problem B -- ``exact_rational``
    R1's ``refine_candidates`` converted mpmath values to ``float`` before sorting.
    Two distinct high-precision values can round to the same float64, and two equal
    float64 values do not prove a mathematical tie, so neither the "unique" nor the
    "tied" verdict was sound.  Because binary64 values *are* dyadic rationals and
    QPSK symbols are Gaussian integers, ``J_k(b) = |b^H c_k|^2 / E_x`` is an exact
    rational: comparisons are now proofs, not approximations, and for ``B <= 8`` the
    whole window optimum is obtained by exact enumeration of ``4^B``.

Problem C -- ``certified_bnb``
    ``certified_bnb_r1_1`` is a **new entry point**, not a patch over
    ``stage3b.certified.certified_bnb``.  It wires all ten steps of roadmap section
    5.2 into one search and returns a full certification record: every prune
    decision with the bound and incumbent that justified it, the winning candidate's
    exact rational objective, the refinement count and precision used, the terminal
    margin, the six-way timing split, and an explicit final status.  The incumbent
    that drives pruning is the *same* candidate that is returned.

Problem D -- ``tie_record``
    A record-level construction with ``J*_{k1} == J*_{k2}`` but
    ``U_1(k1) != U_1(k2)``, so the bound-descending search meets the larger ``k``
    first, the certified intervals overlap, refinement is forced, and the outcome
    must be ``CERTIFIED_TIED_MIN_K``.  This exercises the branch that R1's fixtures
    could only reach with hand-made intervals.

Section 7 (degenerate numerics) is enforced by raising ``IntervalError`` or
returning ``UNCERTIFIABLE`` rather than skipping a check and still reporting
``certified``.

Nothing in ``stage3b/``, ``stage3b_r1/`` or any Stage 1-3A artefact is modified.
"""
from __future__ import annotations

__all__ = [
    "certified_bnb",
    "exact_rational",
    "interval_sum",
    "tie_record",
]
