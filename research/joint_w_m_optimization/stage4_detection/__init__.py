"""Stage 4A: noncooperative GLRT detection of RIS-modulated LFM echoes.

This is the stage where the research line changes task.  Stages 1-3B-R1.4 solved
*conditional* exact ML: given that an echo exists, find its delay and modulation with a
certified global optimum.  Stage 4A asks the prior question -- **is there a target at
all?** -- and only then estimates.

    noncooperative target detection -> exact delay estimation -> QPSK state recovery

The receiver model is samplewise ``m in Q^M`` (``S = I_M``, ``B = M``).  It contains every
piecewise-constant QPSK sequence for every segmentation, so unknown boundaries, unknown
segment count and unknown hold times are covered implicitly.  The generator may use a
random segmentation; the receiver is never given it.  :func:`glrt.glrt_detect` has no
segmentation parameter at all, so the truth cannot leak in through an argument.

Modules
-------
``glrt``
    The detection interface.  Derives and implements both GLRT forms (known and unknown
    noise variance), computes the exact statistic by calling **R1.4's certified solver**
    rather than duplicating a phase sweep or B1, and reports the joint estimates with
    their certification status.  Degenerate cases (zero record, zero residual, an
    interval straddling the threshold) are named explicitly, and ``UNRESOLVED`` is never
    used as a certified detection decision.

``simulation``
    H0 noise-only and H1 random-segmentation QPSK generators, with independent
    reproducible seeds.  Truth is returned in a separate ``evaluation_only`` object.

``baselines``
    Conventional LFM matched filter, sliding-window energy detector, oracle phase-aware
    matched filter (sequence known, delay still unknown), and full-window exact GLRT as
    the no-pruning reference.  Plus empirical threshold calibration with calibration and
    test samples kept separate, and binomial confidence intervals that refuse to let
    "0 false alarms in 30 records" be reported as a 1e-3 false-alarm rate.

Scope
-----
Stage 4A is derivation, reference implementation and small-scale independent testing.
The formal Pd-Pfa campaign, the M=320/N=3200 samplewise benchmark, and any literature
conclusions are **not** part of this stage.
"""
from __future__ import annotations

__all__ = ["baselines", "glrt", "simulation"]
