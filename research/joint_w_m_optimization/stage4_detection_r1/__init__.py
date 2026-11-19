"""Stage 4A-R1: targeted revision of the noncooperative GLRT detection experiment.

Stage 4A established the mathematics (confirmed by independent review) and a reference
implementation.  This package does **not** redesign the algorithm.  It fixes the
experimental tooling so that Stage 4B can fairly answer the actual research question:

    at the same false-alarm rate, is the noncooperative GLRT better at finding an
    RIS-modulated target than conventional LFM matched filtering and noncoherent energy
    detection?

What changed, and why each change matters
-----------------------------------------
``simulation``
    Stage 4A's ``h1_record`` drew segmentation/states/delay from ``default_rng(seed)`` and
    then called ``simulate_record(seed=seed)``, which re-initialised a generator from the
    **same seed**.  The gain phase and the noise therefore read the same PCG64 stream from
    position 0 that had already produced the modulation structure -- a random-stream reuse
    defect.  Here one ``SeedSequence`` root spawns five named children (segmentation,
    state, delay, gain, noise) and ``y`` is constructed directly, so no second seed
    initialisation exists.  Also, ``nonuniform`` and ``random_blocks`` ran the same
    algorithm in Stage 4A; they are now genuinely different distributions.

``threshold_calibration``
    The empirical quantile has an upward bias ``(k+1)/(n+1)`` and carries no confidence
    statement.  Replaced by a distribution-free **one-sided order-statistic tolerance
    bound**: the smallest rank ``r`` with ``P(Bin(n,1-p) >= r) <= alpha``, giving
    ``P_calibration(P_FA_true <= p) >= 1-alpha``.  When no rank exists the tool returns
    ``INSUFFICIENT_CALIBRATION`` and refuses to produce a threshold, rather than falling
    back and still claiming the guarantee.  The binomial tail is implemented without SciPy
    and validated against exact rational arithmetic and Monte Carlo.

``baselines``
    All five detectors are evaluated on the **same** H1 records, each with its own
    threshold calibrated on independent H0 data, reporting P_FA, P_D, P_Miss and binomial
    intervals.  Stage 4A passed ``[]`` for H1, so the baselines' P_D was never computed.
    The genie-aided detector's H0 side information is drawn from the H1 QPSK prior via an
    independent substream, and it is not claimed to be a proven upper bound.

``glrt``
    ``rho_interval`` crashed on the ``+inf`` norm upper bound that R1.3 deliberately
    returns on overflow; it now propagates every finite/zero/infinite combination
    conservatively.  ``glrt_detect`` validated nothing before converting dtype; it now
    inspects the original dtype and refuses anything that cannot embed exactly into
    binary64, recording what it saw.

Scope
-----
Small-scale verification only: M in {8,16,32}, N/M in {3,5}, SNR in {-6,0,+8} dB, six
genuinely different modulation modes, ~216 H1 records, independent H0 calibration/test.
No 100k campaign, no M=320/N=3200 benchmark, no frozen paper results, no Doppler/clutter/
multipath.  Statistics and threshold rules are **not** tuned from smoke results.

History
-------
``stage4_detection/`` and ``stage3b_r1_4/`` are untouched, including their reports,
``stage4a_smoke.json`` and ``seed_manifest.json``.  New H1 data is regenerated here; the
stream-reuse version's data is not reused as a new result.
"""
from __future__ import annotations

__all__ = ["baselines", "glrt", "simulation", "threshold_calibration"]