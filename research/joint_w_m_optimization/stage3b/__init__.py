"""Stage 3B: exact profile-ML, certified B1 pruning and samplewise generalisation.

This sub-package is deliberately *additive*.  Nothing here imports from or
writes to the frozen Stage 1-3A artefacts, and no production module under
``src/ris_blind_sync`` is modified.  The Stage 3A results, records, figures and
reports stay exactly as they were published; every new number produced by this
stage lands in ``stage3b/results``, ``stage3b/figures`` and ``stage3b/manifests``.

Module map
----------
``audit_algebra``
    Phase 1.  Executable checks of the model algebra: the structure of ``S``,
    the energy identity ``b^H S^H X^H X S b = E_x``, correlation definitions and
    conjugation directions, the full-record profile residual and its ``||y||^2``
    constant, both gain models, the complex-gain gauge, and agreement with the
    frozen production simulator.

``exhaustive_oracle``
    Phase 1/3.  Brute-force references written *independently* of the fast
    solvers: exhaustive ``4^B`` symbol search and exhaustive joint ``(k, b)``
    search with a dense design matrix.  Used to validate the phase sweep and the
    branch-and-bound, never tuned to make a test pass.

``certified``
    Phase 2.  The numerical-safety core: an ``mpmath`` high-precision reference,
    outward/inward envelopes ``U_upper`` / ``J_lower`` built with directed
    rounding, and a certified branch-and-bound that prunes only on a strict
    inequality between them.  Every prune decision is recorded so it can be
    audited against the high-precision oracle.

``timing``
    Phase 2/3.  Phase-separated instrumentation (correlation, bound, sort,
    exact solve) plus peak-memory measurement, so that "fewer exact solves" is
    never reported as "less work".

``protocol``
    Phase 3/4.  Pre-registration: configurations, seeds, code SHA-256 and input
    hashes are frozen into a manifest *before* any result is inspected.

``statistics``
    Phase 3-6.  Wilson and Clopper-Pearson intervals for binary metrics (a
    100/100 bootstrap interval is degenerate and must not be reported as if it
    carried no uncertainty) and paired bootstrap for continuous metrics.

``samplewise`` / ``segmented`` / ``fair_baselines`` / ``figures``
    The experiment drivers and their visualisations.
"""
from __future__ import annotations

__all__ = [
    "audit_algebra",
    "certified",
    "exhaustive_oracle",
    "fair_baselines",
    "figures",
    "protocol",
    "samplewise",
    "segmented",
    "statistics",
    "timing",
]
