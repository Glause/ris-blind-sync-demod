"""Stage 4A-R1: the five detection statistics and the no-pruning exact reference.

Detectors (all evaluated on the SAME H1 records, each with its OWN threshold)
----------------------------------------------------------------------------
``matched_filter``
    Conventional LFM pulse compression assuming an *unmodulated* echo:
    ``max_k |x^H P_k^H y|^2 / E_x``.  This is what the QPSK modulation destroys.
``energy_detector``
    Sliding-window noncoherent energy ``max_k sum_{i=k}^{k+M-1} |y_i|^2``.  No phase
    structure at all.
``glrt_T``
    Proposed known-variance GLRT, ``T = max_k max_m |m^H c_k|^2 / E_x``.
``glrt_rho``
    Proposed unknown-variance GLRT, ``rho = T / ||y||^2``.  Same ``T``, different
    statistic, so it needs its own threshold -- it is not a rescaling of ``glrt_T``
    because ``||y||^2`` is record-dependent.
``genie_phase_aware``
    Genie-aided phase-aware matched filter ``max_k |(X m_side)^H P_k^H y|^2 / E_x``.
    **Not a deployable noncooperative receiver.**  It is given side information:

    * under H1, ``m_side`` is the generator's true QPSK sequence;
    * under H0 there is no true sequence, so ``m_side`` is drawn from the **same prior as
      H1's** (mode uniform over the H1 grid's modes, then that mode's segmentation and
      i.i.d. uniform block states), from a substream independent of the noise.

    The H0 choice matters and is not arbitrary: the statistic maximises over delays, so
    different templates have different correlation structure and an arbitrary fixed
    sequence need not share the null distribution.  Drawing from the H1 prior is the
    defensible side-information model.

    It is **not** claimed to be a strict mathematical performance upper bound for all
    detectors.  That would require a proof; what is proved here is only the *pointwise*
    relation below.

Pointwise dominance is a theorem; detection performance is not
-----------------------------------------------------------
``T >= T_genie`` and ``T >= T_MF`` on every record, because the GLRT's feasible set
contains ``(k, m_side)`` and contains ``m = 1``.  This says **nothing** about which
detector has higher ``P_D`` at matched ``P_FA``: searching ``4^(M-1)`` extra sequences
inflates the GLRT's H0 tail, so its threshold must be higher.  The comparison has to be
experimental, at equal target P_FA, which is what ``run_smoke`` does.

``full_window_exact_glrt``
    Solves EVERY window with the rational sweep, no B1 pruning.  A statistic-consistency
    reference for B1, **not** a sixth detector: it computes the same ``T``, so running it
    as a separate detector would duplicate the expensive solve for no information.
"""
from __future__ import annotations

from fractions import Fraction

import numpy as np

from ..model import num_legal_windows
from ..segmentation import Segmentation
from ..stage3b_r1_2.exact_phase_sweep import exact_complex_window_optimum_sweep
from ..stage3b_r1_2.exact_rational import exact_correlation_row, exact_e_x

__all__ = [
    "DETECTOR_NAMES",
    "energy_detector_statistic",
    "full_window_exact_glrt",
    "genie_phase_aware_statistic",
    "matched_filter_statistic",
]

#: The five detectors compared at matched target P_FA.  ``full_window_exact_glrt`` is
#: deliberately absent: it is a consistency reference, not a separate detector.
DETECTOR_NAMES = ("matched_filter", "energy_detector", "glrt_T", "glrt_rho",
                  "genie_phase_aware")


def _validate(y, x):
    y = np.asarray(y, dtype=np.complex128).ravel()
    x = np.asarray(x, dtype=np.complex128).ravel()
    if x.size == 0 or y.size < x.size:
        raise ValueError("need a non-empty reference and N >= M")
    return y, x


def matched_filter_statistic(y, x) -> float:
    """``max_k |x^H P_k^H y|^2 / E_x`` -- conventional unmodulated LFM compression."""
    y, x = _validate(y, x)
    M, N = x.size, y.size
    L = num_legal_windows(N, M)
    e_x = float(np.vdot(x, x).real)
    # np.correlate(y, x, 'valid')[k] = sum_i y[k+i] conj(x[i]) = x^H P_k^H y
    corr = np.correlate(y, x, mode="valid")[:L]
    return float(np.max(np.abs(corr) ** 2) / e_x)


def energy_detector_statistic(y, x) -> float:
    """``max_k sum_{i=k}^{k+M-1} |y_i|^2`` -- noncoherent sliding-window energy."""
    y, x = _validate(y, x)
    M, N = x.size, y.size
    L = num_legal_windows(N, M)
    p = np.abs(y) ** 2
    csum = np.concatenate([[0.0], np.cumsum(p)])
    windows = csum[M:M + L] - csum[:L]
    return float(np.max(windows))


def genie_phase_aware_statistic(y, x, m_side) -> float:
    """``max_k |(X m_side)^H P_k^H y|^2 / E_x`` -- genie-aided, delay still unknown.

    ``m_side`` is side information: the true sequence under H1, an independent draw from
    the H1 QPSK prior under H0.  Keeping it a separate argument of a separate function is
    what makes the information flow auditable at the call site -- the proposed GLRT has no
    such parameter.
    """
    y, x = _validate(y, x)
    m = np.asarray(m_side, dtype=np.complex128).ravel()
    if m.size != x.size:
        raise ValueError("m_side must have length M")
    M, N = x.size, y.size
    L = num_legal_windows(N, M)
    ref = x * m                        # X m_side
    e_x = float(np.vdot(x, x).real)    # |m_i| = 1 so ||X m||^2 = E_x
    corr = np.correlate(y, ref, mode="valid")[:L]
    return float(np.max(np.abs(corr) ** 2) / e_x)


def full_window_exact_glrt(y, x) -> dict:
    """Exact ``T`` by solving **every** window, no pruning.  The B1-equivalence reference.

    Uses exact ``Fraction`` correlations lifted from the raw binary64 input and the
    rational phase sweep.  It does not prune, so agreement with the B1 path proves pruning
    changed the cost and not the statistic.
    """
    y, x = _validate(y, x)
    M, N = x.size, y.size
    L = num_legal_windows(N, M)
    e_x = exact_e_x(x)
    seg = Segmentation.from_lengths([1] * M)
    best = Fraction(-1)
    best_k = None
    per_window = []
    for k in range(L):
        c = exact_correlation_row(y, x, seg, k)
        j, _syms, _n_tied, _ = exact_complex_window_optimum_sweep(c, e_x)
        per_window.append(j)
        if j > best:
            best, best_k = j, k
    return {"T_exact": best, "T": float(best), "k_hat": best_k,
            "n_windows_solved": L, "per_window_exact": per_window}