"""Stage 4B-R1 Task C: paired binary comparison statistics with sound confidence intervals.

The Stage 4B ``analysis.paired_difference`` reports a **Wald** interval on the paired
P_D difference, ``diff +- z * sqrt((b+c)/n^2 - (b-c)^2/n^3)``.  The Wald interval is known
to under-cover for paired binary data, especially when the discordant count ``m=b+c`` is
small, and it degenerates to a zero-width ``[0,0]`` when ``m=0`` (perfect concordance or
both detectors saturated).  This module keeps the exact McNemar test and the Wald interval
(for transparency) and adds a **score-based** interval that is appropriate for paired
binary outcomes:

* **Newcombe (1998) hybrid Wilson-score interval, method 10** for the difference of two
  *paired* proportions.  It builds Wilson score intervals for the two marginal detection
  probabilities and combines them with the estimated within-pair correlation ``phi``, so
  it is genuinely a *paired* interval (it does NOT treat the two detectors as independent
  samples).  Reference: R. G. Newcombe, "Interval estimation for the difference between
  independent proportions: comparison of eleven methods", Statist. Med. 17:873-890 (1998),
  method 10 (the paired hybrid score method); and "Two-sided confidence intervals for the
  single proportion", Statist. Med. 17:853-872 (1998) for the Wilson score interval.

* **Holm-Bonferroni** step-down correction across the family of geometry x SNR comparisons,
  reporting raw and adjusted exact McNemar p-values and significance before/after.

No independent-sample interval is passed off as a paired interval.  The exact McNemar
p-value is retained unchanged.  A non-rejected difference is NOT interpreted as proof of
equivalence (that would require a pre-specified equivalence margin and a TOST).
"""
from __future__ import annotations

import math
from typing import Sequence

import numpy as np

from ..stage4_detection_r1.threshold_calibration import binom_sf

__all__ = [
    "Z95",
    "wilson_score_interval",
    "newcombe_paired_score_ci",
    "wald_paired_ci",
    "mcnemar_exact_p",
    "paired_comparison",
    "holm_correction",
]

Z95 = 1.959963984540054   # two-sided 95% normal quantile


def wilson_score_interval(k: int, n: int, z: float = Z95) -> tuple:
    """Wilson score interval for a single binomial proportion ``k/n``.

    Unlike the Wald interval it is defined at ``k=0`` and ``k=n`` and has far better
    coverage for small n / extreme p.  Returns ``(lo, hi)`` clipped to [0, 1].
    """
    if n <= 0:
        return (0.0, 1.0)
    p = k / n
    denom = 1.0 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    lo = max(0.0, centre - half)
    hi = min(1.0, centre + half)
    # pin the exact endpoints (avoids a ~1e-18 float residue at k=0 / k=n)
    if k == 0:
        lo = 0.0
    if k == n:
        hi = 1.0
    return (lo, hi)


def newcombe_paired_score_ci(n11: int, n10: int, n01: int, n00: int,
                             z: float = Z95) -> dict:
    """Newcombe method-10 hybrid Wilson-score CI for the paired difference ``p1 - p2``.

    Cells: ``n11`` both detect, ``n10`` A-only (b), ``n01`` B-only (c), ``n00`` both miss.
    ``p1=(n11+n10)/n``, ``p2=(n11+n01)/n``, ``diff=(n10-n01)/n``.  The within-pair
    correlation ``phi = (p11 - p1 p2)/sqrt(p1(1-p1)p2(1-p2))`` couples the two marginal
    Wilson intervals so the result is a *paired* interval.

    Degenerate handling: when a marginal proportion is 0 or 1 the correlation denominator
    vanishes; ``phi`` is then set to 0 (the Wilson marginals still give a finite, sensible
    interval).  When ``n=0`` the interval is the trivial [-1, 1].
    """
    n = n11 + n10 + n01 + n00
    if n == 0:
        return {"diff": 0.0, "lo": -1.0, "hi": 1.0, "phi": 0.0,
                "method": "newcombe_hybrid_wilson_score_method10", "degenerate": True}
    p1 = (n11 + n10) / n
    p2 = (n11 + n01) / n
    p11 = n11 / n
    diff = p1 - p2
    l1, u1 = wilson_score_interval(n11 + n10, n, z)
    l2, u2 = wilson_score_interval(n11 + n01, n, z)
    denom = math.sqrt(max(p1 * (1 - p1) * p2 * (1 - p2), 0.0))
    phi = (p11 - p1 * p2) / denom if denom > 0 else 0.0
    phi = max(-1.0, min(1.0, phi))
    # Newcombe method 10 combination (accounts for the pairing through phi)
    term_lo = (p1 - l1) ** 2 + (u2 - p2) ** 2 - 2 * phi * (p1 - l1) * (u2 - p2)
    term_hi = (u1 - p1) ** 2 + (p2 - l2) ** 2 - 2 * phi * (u1 - p1) * (p2 - l2)
    lo = diff - math.sqrt(max(term_lo, 0.0))
    hi = diff + math.sqrt(max(term_hi, 0.0))
    return {"diff": diff, "lo": max(-1.0, lo), "hi": min(1.0, hi), "phi": phi,
            "wilson_p1": [l1, u1], "wilson_p2": [l2, u2],
            "method": "newcombe_hybrid_wilson_score_method10",
            "degenerate": denom == 0}


def wald_paired_ci(n10: int, n01: int, n: int, z: float = Z95) -> dict:
    """The Stage 4B Wald interval, reproduced for comparison (NOT the recommended one)."""
    if n == 0:
        return {"diff": 0.0, "lo": 0.0, "hi": 0.0, "se": 0.0, "method": "wald"}
    diff = (n10 - n01) / n
    var = (n10 + n01) / n ** 2 - (n10 - n01) ** 2 / n ** 3
    se = math.sqrt(max(var, 0.0))
    return {"diff": diff, "lo": diff - z * se, "hi": diff + z * se, "se": se,
            "method": "wald", "zero_width": se == 0.0}


def mcnemar_exact_p(n10: int, n01: int) -> float:
    """Exact two-sided McNemar p-value via ``Bin(m, 0.5)`` with ``m=n10+n01``."""
    m = n10 + n01
    if m == 0:
        return 1.0
    k = min(n10, n01)
    cdf = 1.0 - binom_sf(k + 1, m, 0.5)
    return min(1.0, 2.0 * cdf)


def paired_comparison(a_detect, b_detect, confidence: float = 0.95) -> dict:
    """Full paired comparison of two detectors on the SAME records.

    Returns discordant counts, the P_D difference, the exact McNemar p-value, the Wald CI
    (labelled, for transparency) and the recommended Newcombe paired score CI.
    """
    a = np.asarray(a_detect, dtype=bool)
    bb = np.asarray(b_detect, dtype=bool)
    if a.shape != bb.shape:
        raise ValueError("paired comparison requires identical record sets")
    n = int(a.size)
    n11 = int(np.sum(a & bb))
    n10 = int(np.sum(a & ~bb))
    n01 = int(np.sum(~a & bb))
    n00 = int(np.sum(~a & ~bb))
    z = Z95 if abs(confidence - 0.95) < 1e-9 else _z_for(confidence)
    nc = newcombe_paired_score_ci(n11, n10, n01, n00, z)
    wd = wald_paired_ci(n10, n01, n, z)
    p = mcnemar_exact_p(n10, n01)
    m = n10 + n01
    return {
        "n": n, "n_both_detect": n11, "n_both_miss": n00,
        "b_A_only": n10, "c_B_only": n01, "discordant": m,
        "p_d_A": n11 / n + n10 / n if n else None,
        "p_d_B": n11 / n + n01 / n if n else None,
        "p_d_diff": nc["diff"],
        "mcnemar_exact_p": p,
        "mcnemar_chi2_continuity": (abs(n10 - n01) - 1) ** 2 / m if m else 0.0,
        "significant_at_0.05": p < 0.05,
        "ci_newcombe": [nc["lo"], nc["hi"]],
        "ci_newcombe_phi": nc["phi"],
        "ci_newcombe_degenerate": nc["degenerate"],
        "ci_wald": [wd["lo"], wd["hi"]],
        "ci_wald_zero_width": wd["zero_width"],
        "ci_method_recommended": "newcombe_hybrid_wilson_score_method10",
    }


def _z_for(confidence: float) -> float:
    """Two-sided normal quantile for a general confidence (Acklam inverse-normal CDF)."""
    # inverse normal CDF via rational approximation (Acklam), adequate for CI use
    p = 1.0 - (1.0 - confidence) / 2.0
    a = [-3.969683028665376e+01, 2.209460984245205e+02, -2.759285104469687e+02,
         1.383577518672690e+02, -3.066479806614716e+01, 2.506628277459239e+00]
    b = [-5.447609879822406e+01, 1.615858368580409e+02, -1.556989798598866e+02,
         6.680131188771972e+01, -1.328068155288572e+01]
    c = [-7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e+00,
         -2.549732539343734e+00, 4.374664141464968e+00, 2.938163982698783e+00]
    d = [7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e+00,
         3.754408661907416e+00]
    plow = 0.02425
    if p < plow:
        q = math.sqrt(-2 * math.log(p))
        return (((((c[0]*q+c[1])*q+c[2])*q+c[3])*q+c[4])*q+c[5]) / ((((d[0]*q+d[1])*q+d[2])*q+d[3])*q+1)
    if p > 1 - plow:
        q = math.sqrt(-2 * math.log(1 - p))
        return -(((((c[0]*q+c[1])*q+c[2])*q+c[3])*q+c[4])*q+c[5]) / ((((d[0]*q+d[1])*q+d[2])*q+d[3])*q+1)
    q = p - 0.5
    r = q * q
    return (((((a[0]*r+a[1])*r+a[2])*r+a[3])*r+a[4])*r+a[5])*q / (((((b[0]*r+b[1])*r+b[2])*r+b[3])*r+b[4])*r+1)


def holm_correction(pvalues: Sequence[float], alpha: float = 0.05) -> dict:
    """Holm-Bonferroni step-down correction.

    Sort p ascending; the adjusted p-value of rank ``i`` (1-based) is
    ``max_{j<=i} min(1, (m-j+1) * p_(j))``.  Reject hypothesis ``i`` iff its adjusted
    p-value < alpha (equivalently, step down until the first non-rejection).  Returns
    adjusted p-values and rejection flags **in the original input order**.
    """
    p = np.asarray(pvalues, dtype=float)
    m = int(p.size)
    if m == 0:
        return {"adjusted": [], "reject": [], "alpha": alpha, "m": 0}
    order = np.argsort(p, kind="stable")
    adj_sorted = np.empty(m)
    running = 0.0
    for rank, idx in enumerate(order):
        val = (m - rank) * p[idx]
        running = max(running, val)
        adj_sorted[rank] = min(1.0, running)
    adjusted = np.empty(m)
    adjusted[order] = adj_sorted
    reject = adjusted < alpha
    return {"adjusted": adjusted.tolist(), "reject": reject.tolist(),
            "alpha": alpha, "m": m,
            "n_reject_raw": int(np.sum(p < alpha)),
            "n_reject_holm": int(np.sum(reject))}