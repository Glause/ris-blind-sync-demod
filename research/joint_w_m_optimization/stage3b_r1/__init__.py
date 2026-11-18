"""Stage 3B-R1: numerical-safety revision and code-defect repair.

Scope is fixed by the roadmap's section 11: **only R1 runs in this round**.  R2
(literature full-text review), R3 (segmented-model gap filling), R4
(segmentation-aware LS-EXPP-I fair baseline), R5 (unified audit) and R6 (final
Go/No-Go) are explicitly out of scope until R1 has been reviewed and approved.

Nothing in Stage 1-3A or Stage 3B is modified or overwritten: those results stay
frozen as historical evidence.  The single exception is the repair of
``model.insertion_matrix`` authorised by section 2.4, which is done in its own
commit with the before/after source hashes recorded, per section 1.4.

Modules
-------
``hp_correlation``
    Problem A.  A high-precision oracle for the *raw* block correlations, lifted
    bit-exactly from the binary64 inputs, plus a re-derived error bound.  The
    Stage 3B bound ``gamma_{q+2} sum|x||y|`` is shown to be too tight by up to a
    factor of two because a complex product is four rounded multiplies and two
    rounded additions, not one rounding; the replacement is
    ``gamma_{q+3} sum (|Re x|+|Im x|)(|Re y|+|Im y|)``.

``candidate_certification``
    Problem B.  Per-candidate intervals ``[J_i^L, J_i^U]`` so that the window
    actually returned is the window whose lower bound did the pruning, adaptive
    high-precision refinement when two candidates' intervals overlap, and an
    explicit ``UNRESOLVED`` status instead of a silent float64 centre-value
    comparison.

``tie_cases``
    Problem C.  Deterministic constructions that *do* produce tied optima, so the
    tie-break branch is actually executed rather than vacuously asserted.

``legacy``
    Section 2.5.  Wraps Stage 3A's ``bound_driven_full_prune`` with an explicit
    ``legacy / uncertified`` label.  The historical implementation itself is not
    altered and its published numbers are not restated as certified.
"""
from __future__ import annotations

__all__ = [
    "candidate_certification",
    "hp_correlation",
    "legacy",
    "tie_cases",
]
