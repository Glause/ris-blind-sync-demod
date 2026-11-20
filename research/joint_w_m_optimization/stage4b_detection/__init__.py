"""Stage 4B: the formal noncooperative GLRT detection experiment.

Stage 4A/4A-R1 established and reviewed the mathematics, the certified solver, the
independent-random-stream generators, the five detectors and the distribution-free
finite-sample threshold calibration.  Stage 4B runs the **formal** detection campaign
with enough samples to answer the research question at matched false-alarm rate:

    is the noncooperative GLRT better at finding an RIS-modulated target than
    conventional LFM matched filtering and noncoherent energy detection?

and to resolve the Stage 4A-R1 surprise that the energy detector was competitive with
the GLRT at M=32 (which had only 12 H1 records per SNR cell).

Design commitments
------------------
* The protocol is **frozen and hashed before any record is generated** (``protocol``).
  SNR grid, geometries, sample sizes, target P_FA, seeds and the analysis plan are all
  pre-registered; nothing is tuned from test results.
* The campaign is **checkpointed and resumable** (``campaign``): a multi-hour run can be
  interrupted and continued, and every record's statistics, seed, input hash and
  certification status are persisted.
* Reuses Stage 4A-R1 by import (generators, certified GLRT, baselines, calibration); no
  algorithm, statistic or threshold rule is changed or duplicated.
* ``analysis`` computes the frozen analyses: per-cell tolerance-bound calibration,
  P_FA / P_D / P_Miss with exact binomial intervals, **paired** detector comparisons on
  the same H1 records (McNemar discordant pairs), and post-detection recovery reported
  both unconditionally and conditional on detection.
* ``benchmark_m320`` is a small M=320/N=3200 samplewise timing/certification/pruning
  benchmark (full-window equivalence is infeasible at that size and is not attempted).

Scope and honesty
-----------------
n_calib = n_test = 3000 per geometry supports the p=0.001 **per-cell** tolerance bound
(needs n>=2995) but NOT the family-wise p=0.001 bound over 30 cells (needs n>=6394); the
reports state this explicitly.  Statistic magnitude, detection probability at matched
P_FA, and post-detection recovery are three different quantities and are never conflated.
"""
from __future__ import annotations

__all__ = ["protocol", "campaign", "analysis", "benchmark_m320"]