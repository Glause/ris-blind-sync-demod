"""Stage 4A: reference detectors and the threshold-calibration machinery.

Four statistics, all on the same record
---------------------------------------
``matched_filter``
    Conventional LFM pulse compression, assuming an *unmodulated* echo:
    ``T_MF = max_k |x^H P_k^H y|^2 / E_x``.  This is what the QPSK modulation destroys,
    so it is the baseline the proposed receiver must beat.
``energy_detector``
    Sliding-window noncoherent energy, ``max_k sum_{i=k}^{k+M-1} |y_i|^2``.  Uses no
    phase structure at all.
``oracle_phase_aware``
    Knows the generator's true QPSK sequence but **still not the delay**:
    ``max_k |(X m_true)^H P_k^H y|^2 / E_x``.  The true sequence is never an input to the
    proposed GLRT -- the oracle is a separate function with a separate argument, so the
    two cannot be confused at a call site.

    Two different orderings must not be confused here.  **Pointwise**, the GLRT dominates
    the oracle: ``(k, m_true)`` is feasible for the GLRT, so ``T >= T_oracle`` on every
    record, and likewise ``T >= T_MF`` because the unmodulated sequence ``m = 1`` lies in
    ``Q^M``.  The oracle is an upper reference on **detection performance at matched
    P_FA**, not on the statistic's value: searching ``4^M`` sequences inflates the GLRT's
    H0 tail, so at a common false-alarm rate the known-sequence detector is more powerful.
    At low SNR the GLRT overfits noise and strictly exceeds the oracle statistic, which is
    that search penalty made visible.
``full_window_exact_glrt``
    The exact statistic computed by solving **every** window with the rational phase
    sweep, with no B1 pruning.  This is the reference that proves B1 does not change the
    statistic, only the cost.

Thresholds
----------
``T`` is a maximum over ``L`` correlated windows and ``4^M`` sequences, so a single
matched-filter chi-square threshold does not apply and the windows are not independent.
Thresholds are calibrated empirically on **independent H0 records**, and calibration and
test sets are kept separate: :func:`calibrate_threshold` takes calibration statistics,
:func:`evaluate_detector` takes a *different* H0 sample.  Reporting a P_FA of 1e-3 from a
few dozen records is not supported by those records, and :func:`binomial_ci` returns the
interval that says so.

This module builds the tools and runs small-scale verification only.  The formal
large-sample Pd-Pfa campaign is Stage 4B and is not started here.
"""
from __future__ import annotations

import math
from fractions import Fraction
from typing import Optional, Sequence

import numpy as np

from ..model import num_legal_windows
from ..stage3b_r1_2.exact_phase_sweep import exact_complex_window_optimum_sweep
from ..stage3b_r1_2.exact_rational import exact_correlation_row, exact_e_x

__all__ = [
    "DETECTORS",
    "binomial_ci",
    "calibrate_threshold",
    "energy_detector_statistic",
    "evaluate_detector",
    "full_window_exact_glrt",
    "matched_filter_statistic",
    "oracle_phase_aware_statistic",
    "wilson_interval",
]

DETECTORS = ("matched_filter", "energy_detector", "oracle_phase_aware",
             "proposed_glrt", "full_window_exact_glrt")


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


def oracle_phase_aware_statistic(y, x, m_true) -> float:
    """``max_k |(X m_true)^H P_k^H y|^2 / E_x`` -- knows the sequence, not the delay.

    ``m_true`` comes from the generator and is an **oracle-only** input.  The proposed
    GLRT has no such parameter; keeping the oracle in a separate function with a
    separate argument is what makes the separation auditable at the call site.

    Note the pointwise ordering: the proposed GLRT's feasible set contains ``(k, m_true)``,
    so ``T_glrt >= T_oracle`` always.  This is an upper reference on ``P_D`` at matched
    ``P_FA``, not an upper bound on the statistic.  Under H0 there is no true sequence, so
    this detector is not defined there without inventing a reference modulation; its
    ``P_FA`` is therefore not reported.
    """
    y, x = _validate(y, x)
    m = np.asarray(m_true, dtype=np.complex128).ravel()
    if m.size != x.size:
        raise ValueError("m_true must have length M")
    M, N = x.size, y.size
    L = num_legal_windows(N, M)
    ref = x * m                       # X m_true
    e_x = float(np.vdot(x, x).real)   # |m_i| = 1 so ||X m||^2 = E_x
    corr = np.correlate(y, ref, mode="valid")[:L]
    return float(np.max(np.abs(corr) ** 2) / e_x)


def full_window_exact_glrt(y, x) -> dict:
    """Exact ``T`` by solving **every** window, no pruning.  The B1-equivalence reference.

    Uses exact ``Fraction`` correlations lifted from the raw binary64 input and the
    rational phase sweep, so it shares no float64 correlation with the proposed path's
    *statistic* (the proposed path also lifts exactly, but the point here is that this
    reference does not prune, so agreement proves pruning changed nothing).
    """
    y, x = _validate(y, x)
    M, N = x.size, y.size
    L = num_legal_windows(N, M)
    e_x = exact_e_x(x)
    from ..segmentation import Segmentation
    seg = Segmentation.from_lengths([1] * M)
    best = Fraction(-1)
    best_k = None
    per_window = []
    for k in range(L):
        c = exact_correlation_row(y, x, seg, k)
        j, syms, n_tied, _ = exact_complex_window_optimum_sweep(c, e_x)
        per_window.append(j)
        if j > best:
            best, best_k = j, k
    return {"T_exact": best, "T": float(best), "k_hat": best_k,
            "n_windows_solved": L, "per_window_exact": per_window}


# ----------------------------------------------------------------------
# thresholds and intervals
# ----------------------------------------------------------------------
def calibrate_threshold(h0_statistics: Sequence[float], target_pfa: float) -> dict:
    """Empirical threshold from **calibration** H0 statistics at a target P_FA.

    Uses the empirical upper quantile: the smallest observed value such that at most
    ``target_pfa`` of the calibration sample exceeds it.  With ``n`` samples the
    achievable resolution is ``1/n``, so a target of 1e-3 needs ``n >> 1000``; the
    returned ``resolution_warning`` says when the sample cannot support the target.

    **Known upward bias of this plotting position (derived, not fitted).**  Choosing the
    value with exactly ``k_allowed`` exceedances makes the *in-sample* rate equal to
    ``k_allowed/n``, but the expected *true* exceedance probability at that order statistic
    is ``(k_allowed + 1)/(n + 1)``, not ``k_allowed/n``.  At ``n=80, k_allowed=4`` that is
    ``5/81 = 0.0617`` against a target of ``0.05`` -- a 23% relative overshoot.  The field
    ``expected_true_pfa_at_eta`` reports it so a reader is not misled by the in-sample rate.
    This is a property of the estimator, stated here from order-statistic theory; it is
    **not** a correction tuned on test data, and the threshold rule is left unchanged for
    Review to decide.  A larger calibration sample shrinks the gap as ``O(1/n)``.

    No parametric tail is fitted.  Extrapolating a chi-square or Gumbel tail beyond the
    observed range would be a modelling assumption, and the plan requires that any such
    extrapolation be separately validated rather than substituted for Monte Carlo.
    """
    a = np.asarray(h0_statistics, dtype=np.float64)
    if a.size == 0:
        raise ValueError("empty calibration sample")
    if not (0.0 < target_pfa < 1.0):
        raise ValueError("target_pfa must be in (0, 1)")
    n = a.size
    srt = np.sort(a)
    # number of exceedances allowed at the target rate
    k_allowed = int(math.floor(target_pfa * n))
    # threshold = the (k_allowed+1)-th largest value, so exactly k_allowed exceed it
    idx = n - 1 - k_allowed
    idx = max(0, min(n - 1, idx))
    eta = float(srt[idx])
    n_exceed = int(np.count_nonzero(a > eta))
    return {
        "eta": eta,
        "target_pfa": float(target_pfa),
        "n_calibration": n,
        "n_exceeding_in_calibration": n_exceed,
        "empirical_pfa_in_calibration": n_exceed / n,
        "expected_true_pfa_at_eta": (k_allowed + 1) / (n + 1),
        "plotting_position_bias": (
            f"in-sample rate {n_exceed}/{n} = {n_exceed/n:.4f}, but the expected TRUE "
            f"exceedance probability at this order statistic is "
            f"(k_allowed+1)/(n+1) = {k_allowed+1}/{n+1} = {(k_allowed+1)/(n+1):.4f}. "
            "The empirical-quantile rule is upward-biased by O(1/n); a larger "
            "calibration sample shrinks the gap. Not tuned on test data."),
        "resolution": 1.0 / n,
        "resolution_warning": (
            None if n >= 10.0 / target_pfa else
            f"only {n} calibration records: resolution 1/n = {1.0/n:.3g} cannot "
            f"support a target P_FA of {target_pfa:.3g}. At least {int(math.ceil(10.0/target_pfa))} "
            "records are needed for a crude check, and far more for a tight interval."),
        "method": "empirical upper quantile, no parametric tail fit",
    }


def wilson_interval(k: int, n: int, z: float = 1.959963984540054) -> tuple:
    """Wilson score interval for a binomial proportion.  Non-degenerate at k=0 or k=n.

    The endpoints at ``k=0`` and ``k=n`` are pinned to the exact values 0 and 1.  The
    closed form evaluates to 0.9999999999999999 at ``k=n`` through float rounding, which
    is not wrong but is not the exact endpoint either; pinning removes a spurious
    strict-inequality failure in any test that checks the boundary.
    """
    if n <= 0:
        raise ValueError("n must be positive")
    if k == 0:
        lo = 0.0
    else:
        lo = None
    if k == n:
        hi = 1.0
    else:
        hi = None
    p = k / n
    d = 1.0 + z * z / n
    centre = (p + z * z / (2 * n)) / d
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    if lo is None:
        lo = max(0.0, centre - half)
    if hi is None:
        hi = min(1.0, centre + half)
    return (lo, hi)


def binomial_ci(k: int, n: int, confidence: float = 0.95) -> dict:
    """Wilson interval plus the exact one-sided bound at k=0, which is the case that matters.

    At ``k = 0`` successes out of ``n``, the exact one-sided upper bound is
    ``1 - (alpha)^(1/n)``; for a 95% two-sided interval the relevant alpha is 0.025.
    This is what prevents "0 false alarms in 30 records" from being reported as
    "P_FA < 1e-3".
    """
    lo, hi = wilson_interval(k, n)
    alpha = 1.0 - confidence
    exact_upper_at_zero = 1.0 - (alpha / 2.0) ** (1.0 / n) if k == 0 else None
    return {"k": int(k), "n": int(n), "rate": k / n,
            "wilson_lo": lo, "wilson_hi": hi,
            "exact_upper_bound_if_zero": exact_upper_at_zero,
            "confidence": confidence}


def evaluate_detector(statistic_fn, h0_test: Sequence, h1_records: Sequence,
                      eta: float, *, rho_mode: bool = False) -> dict:
    """Actual P_FA on an **independent** H0 test sample, and P_D on H1, at a fixed eta.

    ``h0_test`` must be disjoint from the calibration sample -- the caller is responsible
    for that separation and this function records the sample sizes so a reader can check
    it.  ``h1_records`` are ``(y, x)`` pairs (or ``(y, x, truth)``; the third element is
    ignored here, so no truth leaks into the statistic).
    """
    fa = 0
    h0_vals = []
    for item in h0_test:
        y, x = item[0], item[1]
        v = statistic_fn(y, x)
        h0_vals.append(v)
        fa += (v > eta)
    det = 0
    h1_vals = []
    for item in h1_records:
        y, x = item[0], item[1]
        v = statistic_fn(y, x)
        h1_vals.append(v)
        det += (v > eta)
    n0, n1 = len(h0_vals), len(h1_vals)
    return {
        "eta": eta,
        "n_h0_test": n0, "n_false_alarms": fa,
        "p_fa": fa / n0 if n0 else None,
        "p_fa_ci": binomial_ci(fa, n0) if n0 else None,
        "n_h1": n1, "n_detections": det,
        "p_d": det / n1 if n1 else None,
        "p_d_ci": binomial_ci(det, n1) if n1 else None,
        "p_miss": 1.0 - det / n1 if n1 else None,
        "h0_statistics": h0_vals, "h1_statistics": h1_vals,
        "calibration_and_test_must_be_disjoint": True,
    }
