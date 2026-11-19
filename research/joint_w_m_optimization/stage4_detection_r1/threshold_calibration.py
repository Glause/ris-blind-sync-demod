"""Stage 4A-R1: distribution-free finite-sample threshold calibration.

Why the empirical quantile is not enough
----------------------------------------
Stage 4A picked the value with exactly ``k_allowed = floor(p*n)`` calibration exceedances.
That makes the *in-sample* rate ``p``, but the expected *true* exceedance probability at
that order statistic is ``(k_allowed+1)/(n+1)`` -- at ``n=80, p=0.05`` that is ``5/81 =
0.0617``, a 23% relative overshoot.  It also carries **no confidence statement at all**:
nothing bounds the probability that the true P_FA exceeds the target.

The one-sided order-statistic tolerance bound
---------------------------------------------
Let ``z_1..z_n`` be i.i.d. H0 calibration statistics with continuous CDF ``F``, sorted
``z_(1) <= ... <= z_(n)``.  Set ``eta = z_(r)`` and decide H1 when ``z > eta``.  Then
``P_FA_true = 1 - F(z_(r))``, and since ``F(z_(r)) = U_(r) ~ Beta(r, n-r+1)``,

    P_calibration( P_FA_true <= p )
      = P( U_(r) >= 1-p )
      = 1 - P( Binomial(n, 1-p) >= r ).

So choosing the **smallest** rank ``r`` with

    P( Binomial(n, 1-p) >= r ) <= alpha

gives the distribution-free guarantee ``P_calibration(P_FA_true <= p) >= 1 - alpha``,
with the least conservative (smallest) threshold that still achieves it.  The tail is
decreasing in ``r``, so the valid ranks form ``{r_min, ..., n}``.

Two consequences that must not be softened
------------------------------------------
* ``n=80, p=0.05, alpha=0.05``: ``P(Bin(80,0.95) >= 80) = 0.95^80 = 0.0164 <= 0.05`` but
  ``P(>= 79) = 0.0854 > 0.05``, so ``r_min = 80`` and **eta is the calibration maximum**.
  That is the correct conservative answer, not a bug to be relaxed away.
* ``n=80, p=0.001``: even ``r=n`` gives ``0.999^80 = 0.923 > 0.05``, so **no rank exists**
  and the tool returns ``INSUFFICIENT_CALIBRATION``.  It must not fall back to an empirical
  quantile and still claim the confidence level.  The minimum usable n is
  ``ceil(log(alpha)/log(1-p))`` = 2995 here.

Binomial tail without SciPy
---------------------------
The environment has no SciPy, so ``P(Bin(n,q) >= r) = I_q(r, n-r+1)`` is computed with the
regularised incomplete beta via the standard modified-Lentz continued fraction.  It is
validated two ways in the test suite: against an **exact rational** summation for small n,
and against Monte Carlo.  ``binom_sf_exact`` is that exact reference and is kept here so
the validation is reproducible rather than a one-off.

Multiple comparisons
--------------------
The guarantee is **per detector, per geometry, per target P_FA**.  Twenty-four cells each
at 95% do not give 95% simultaneously; a family-wise claim needs Bonferroni
(``alpha/m``) or another proven correction.  ``bonferroni_alpha`` is provided and the
smoke reports both the per-cell and the family-wise-adjusted status.
"""
from __future__ import annotations

import math
from fractions import Fraction
from typing import Optional, Sequence

import numpy as np

__all__ = [
    "INSUFFICIENT_CALIBRATION",
    "VALID",
    "binom_sf",
    "binom_sf_exact",
    "binomial_ci",
    "bonferroni_alpha",
    "calibrate_threshold",
    "choose_tolerance_rank",
    "clopper_pearson_upper",
    "evaluate_from_statistics",
    "minimum_calibration_n",
    "one_sided_upper_at_zero",
    "wilson_interval",
]

VALID = "VALID"
INSUFFICIENT_CALIBRATION = "INSUFFICIENT_CALIBRATION"

_MAXIT = 300
_EPS = 3.0e-16
_FPMIN = 1.0e-300


# ----------------------------------------------------------------------
# regularised incomplete beta and the binomial survival function
# ----------------------------------------------------------------------
def _betacf(a: float, b: float, x: float) -> float:
    """Continued fraction for the incomplete beta (modified Lentz)."""
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < _FPMIN:
        d = _FPMIN
    d = 1.0 / d
    h = d
    for m in range(1, _MAXIT + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < _FPMIN:
            d = _FPMIN
        c = 1.0 + aa / c
        if abs(c) < _FPMIN:
            c = _FPMIN
        d = 1.0 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < _FPMIN:
            d = _FPMIN
        c = 1.0 + aa / c
        if abs(c) < _FPMIN:
            c = _FPMIN
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < _EPS:
            return h
    raise ArithmeticError(f"incomplete beta continued fraction did not converge "
                          f"(a={a}, b={b}, x={x})")


def _betai(a: float, b: float, x: float) -> float:
    """Regularised incomplete beta ``I_x(a, b)``."""
    if a <= 0 or b <= 0:
        raise ValueError("beta parameters must be positive")
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    lbeta = math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b)
    bt = math.exp(lbeta + a * math.log(x) + b * math.log1p(-x))
    if x < (a + 1.0) / (a + b + 2.0):
        return bt * _betacf(a, b, x) / a
    return 1.0 - bt * _betacf(b, a, 1.0 - x) / b


def binom_sf(r: int, n: int, q: float) -> float:
    """``P(Binomial(n, q) >= r)``, stable, via ``I_q(r, n-r+1)``.

    Edge cases are handled exactly rather than through the continued fraction: ``r<=0``
    gives 1, ``r>n`` gives 0, ``q<=0`` gives 0 for ``r>=1``, ``q>=1`` gives 1 for ``r<=n``,
    and ``r==n`` is ``q**n`` directly (the fraction is least accurate at that endpoint).
    """
    r, n = int(r), int(n)
    if n < 0:
        raise ValueError("n must be non-negative")
    if not (0.0 <= q <= 1.0):
        raise ValueError("q must be a probability")
    if r <= 0:
        return 1.0
    if r > n:
        return 0.0
    if q <= 0.0:
        return 0.0
    if q >= 1.0:
        return 1.0
    if r == n:
        return float(q ** n)
    return float(_betai(float(r), float(n - r + 1), float(q)))


def binom_sf_exact(r: int, n: int, q: Fraction) -> Fraction:
    """Exact rational ``P(Bin(n, q) >= r)`` -- the independent validation reference.

    Feasible for small n only (the integers grow like ``n^n``); the test suite uses it up
    to n ~ 120 to check :func:`binom_sf` and the rank selection.
    """
    r, n = int(r), int(n)
    q = Fraction(q)
    if r <= 0:
        return Fraction(1)
    if r > n:
        return Fraction(0)
    total = Fraction(0)
    for k in range(r, n + 1):
        total += Fraction(math.comb(n, k)) * q ** k * (1 - q) ** (n - k)
    return total


def choose_tolerance_rank(n: int, p: float, alpha: float) -> Optional[int]:
    """Smallest ``r`` in ``1..n`` with ``P(Bin(n, 1-p) >= r) <= alpha``, else ``None``."""
    n = int(n)
    if n < 1:
        return None
    if not (0.0 < p < 1.0):
        raise ValueError("target_pfa must be in (0, 1)")
    if not (0.0 < alpha < 1.0):
        raise ValueError("alpha must be in (0, 1)")
    q = 1.0 - p
    # the tail is decreasing in r, so r=n is the best case; if it fails, nothing works
    if binom_sf(n, n, q) > alpha:
        return None
    lo, hi = 1, n
    while lo < hi:
        mid = (lo + hi) // 2
        if binom_sf(mid, n, q) <= alpha:
            hi = mid
        else:
            lo = mid + 1
    return lo


def minimum_calibration_n(p: float, alpha: float) -> int:
    """Smallest n for which any rank can work: ``q**n <= alpha``."""
    if not (0.0 < p < 1.0) or not (0.0 < alpha < 1.0):
        raise ValueError("p and alpha must be in (0, 1)")
    return int(math.ceil(math.log(alpha) / math.log1p(-p)))


def bonferroni_alpha(alpha: float, n_comparisons: int) -> float:
    """Family-wise adjustment: each cell must use ``alpha/m`` to claim ``1-alpha`` overall."""
    m = int(n_comparisons)
    if m < 1:
        raise ValueError("n_comparisons must be positive")
    return float(alpha) / m


# ----------------------------------------------------------------------
# calibration
# ----------------------------------------------------------------------
def calibrate_threshold(h0_statistics: Sequence[float], target_pfa: float, *,
                        confidence: float = 0.95) -> dict:
    """One-sided order-statistic tolerance bound on **calibration** H0 statistics.

    Returns ``status = VALID`` with ``eta = z_(r)`` and the achieved confidence, or
    ``status = INSUFFICIENT_CALIBRATION`` with ``eta = None``.  In the latter case no
    threshold is produced and no P_FA guarantee may be claimed; the raw statistics are
    still returned so they can be used for exploratory analysis only.

    No parametric tail is fitted and no empirical-quantile fallback is used.
    """
    a = np.asarray(h0_statistics, dtype=np.float64).ravel()
    n = int(a.size)
    if n == 0:
        raise ValueError("empty calibration sample")
    if not np.all(np.isfinite(a)):
        raise ValueError("calibration statistics must be finite")
    if not (0.0 < target_pfa < 1.0):
        raise ValueError("target_pfa must be in (0, 1)")
    if not (0.0 < confidence < 1.0):
        raise ValueError("confidence must be in (0, 1)")
    alpha = 1.0 - confidence
    q = 1.0 - float(target_pfa)
    srt = np.sort(a)
    r = choose_tolerance_rank(n, float(target_pfa), alpha)
    base = {
        "method": "one-sided order-statistic tolerance bound (distribution-free)",
        "n_calibration": n,
        "target_pfa": float(target_pfa),
        "confidence": float(confidence),
        "alpha": float(alpha),
        "decision_rule": "z > eta  (strict, so ties stay conservative)",
        "guarantee": ("P_calibration( P_FA_true <= target_pfa ) >= confidence, for i.i.d. "
                      "continuous H0 statistics; per detector/geometry/target, NOT "
                      "simultaneous across cells"),
        "iid_assumption": "calibration records are i.i.d. H0; distinct seeds, no reuse",
        "raw_statistics": [float(v) for v in srt],
    }
    if r is None:
        best_tail = binom_sf(n, n, q)
        base.update({
            "status": INSUFFICIENT_CALIBRATION,
            "eta": None,
            "rank": None,
            "minimum_n_required": minimum_calibration_n(float(target_pfa), alpha),
            "best_attainable_tail_at_r_equals_n": float(best_tail),
            "best_attainable_confidence": float(1.0 - best_tail),
            "reason": (
                f"no rank r in 1..{n} satisfies P(Bin({n},{q}) >= r) <= {alpha}. "
                f"Even r=n gives {best_tail:.6g} (confidence {1-best_tail:.6g}). "
                f"At least {minimum_calibration_n(float(target_pfa), alpha)} calibration "
                "records are required. No threshold is returned and no P_FA guarantee "
                "may be claimed; an empirical-quantile fallback would not carry the "
                "stated confidence."),
            "may_report_formal_pd_under_this_target": False,
        })
        return base
    eta = float(srt[r - 1])
    tail = binom_sf(r, n, q)
    n_exceed = int(np.count_nonzero(a > eta))
    base.update({
        "status": VALID,
        "eta": eta,
        "rank": int(r),
        "rank_is_sample_max": bool(r == n),
        "achieved_tail_probability": float(tail),
        "achieved_confidence": float(1.0 - tail),
        "n_exceeding_in_calibration": n_exceed,
        "n_minus_rank": int(n - r),
        "ties_present": bool(n_exceed != n - r),
        "empirical_pfa_in_calibration": n_exceed / n,
        "note_on_ties": ("with ties the strict '>' rule gives fewer exceedances than n-r, "
                         "which is conservative; the guarantee is derived for continuous "
                         "statistics, where ties have probability zero"),
        "may_report_formal_pd_under_this_target": True,
    })
    return base


# ----------------------------------------------------------------------
# confidence intervals for the measured rates
# ----------------------------------------------------------------------
def one_sided_upper_at_zero(n: int, confidence: float = 0.95) -> float:
    """Exact one-sided upper bound at ``k=0``: ``1 - (1-confidence)^(1/n)``.

    Note the alpha convention: a **one-sided** 95% bound uses ``alpha = 0.05``, not
    ``0.025``.  The two-sided 95% Clopper-Pearson upper bound is the ``alpha/2`` version
    and is reported separately by :func:`binomial_ci`.
    """
    if n < 1:
        raise ValueError("n must be positive")
    if not (0.0 < confidence < 1.0):
        raise ValueError("confidence must be in (0, 1)")
    return float(1.0 - (1.0 - confidence) ** (1.0 / n))


def _betai_inv(a: float, b: float, y: float) -> float:
    """Inverse of ``I_x(a,b)`` by bisection; monotone in x, so this is well defined."""
    if y <= 0.0:
        return 0.0
    if y >= 1.0:
        return 1.0
    lo, hi = 0.0, 1.0
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if _betai(a, b, mid) < y:
            lo = mid
        else:
            hi = mid
        if hi - lo < 1e-16:
            break
    return 0.5 * (lo + hi)


def clopper_pearson_upper(k: int, n: int, confidence: float = 0.95, *,
                          one_sided: bool = True) -> float:
    """Exact Clopper-Pearson upper bound.  ``one_sided`` selects alpha vs alpha/2."""
    k, n = int(k), int(n)
    if n < 1 or not (0 <= k <= n):
        raise ValueError("need n >= 1 and 0 <= k <= n")
    alpha = 1.0 - confidence
    if not one_sided:
        alpha /= 2.0
    if k == n:
        return 1.0
    if k == 0:
        return float(1.0 - alpha ** (1.0 / n))
    return float(_betai_inv(k + 1.0, n - k, 1.0 - alpha))


def clopper_pearson_lower(k: int, n: int, confidence: float = 0.95, *,
                          one_sided: bool = True) -> float:
    """Exact Clopper-Pearson lower bound."""
    k, n = int(k), int(n)
    if n < 1 or not (0 <= k <= n):
        raise ValueError("need n >= 1 and 0 <= k <= n")
    alpha = 1.0 - confidence
    if not one_sided:
        alpha /= 2.0
    if k == 0:
        return 0.0
    if k == n:
        return float(alpha ** (1.0 / n))
    return float(_betai_inv(k, n - k + 1.0, alpha))


def wilson_interval(k: int, n: int, z: float = 1.959963984540054) -> tuple:
    """Wilson score interval (supplementary).  Endpoints pinned to exact 0 and 1."""
    if n <= 0:
        raise ValueError("n must be positive")
    if not (0 <= k <= n):
        raise ValueError("need 0 <= k <= n")
    p = k / n
    d = 1.0 + z * z / n
    centre = (p + z * z / (2 * n)) / d
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    lo = 0.0 if k == 0 else max(0.0, centre - half)
    hi = 1.0 if k == n else min(1.0, centre + half)
    return (lo, hi)


def binomial_ci(k: int, n: int, confidence: float = 0.95) -> dict:
    """Exact one-sided and two-sided Clopper-Pearson bounds, plus Wilson as supplement."""
    k, n = int(k), int(n)
    if n < 1:
        raise ValueError("n must be positive")
    wlo, whi = wilson_interval(k, n)
    return {
        "k": k, "n": n, "rate": k / n, "confidence": float(confidence),
        "exact_one_sided_upper": clopper_pearson_upper(k, n, confidence, one_sided=True),
        "exact_one_sided_lower": clopper_pearson_lower(k, n, confidence, one_sided=True),
        "exact_two_sided_lower": clopper_pearson_lower(k, n, confidence, one_sided=False),
        "exact_two_sided_upper": clopper_pearson_upper(k, n, confidence, one_sided=False),
        "wilson_lo": wlo, "wilson_hi": whi,
        "zero_alarm_upper_one_sided": one_sided_upper_at_zero(n, confidence) if k == 0 else None,
        "note": ("zero false alarms is not zero false-alarm probability; the one-sided "
                 "95% bound uses alpha=0.05, the two-sided uses alpha/2=0.025"),
    }


# ----------------------------------------------------------------------
# evaluation from precomputed statistics (no repeated expensive GLRT)
# ----------------------------------------------------------------------
def evaluate_from_statistics(h0_test_stats: Sequence[float], h1_stats: Sequence[float],
                             eta: Optional[float], *, confidence: float = 0.95,
                             calibration_status: str = VALID) -> dict:
    """P_FA on an independent H0 test sample and P_D / P_Miss on H1, at a fixed ``eta``.

    Takes **statistics**, not records, so each expensive GLRT is computed once by the
    caller and reused across thresholds and detectors.  ``eta = None`` (insufficient
    calibration) yields no rates and no guarantee -- only the raw statistics.
    """
    h0 = np.asarray(h0_test_stats, dtype=np.float64).ravel()
    h1 = np.asarray(h1_stats, dtype=np.float64).ravel()
    n0, n1 = int(h0.size), int(h1.size)
    out = {
        "eta": eta, "confidence": float(confidence),
        "calibration_status": calibration_status,
        "n_h0_test": n0, "n_h1": n1,
        "h0_statistics": [float(v) for v in h0],
        "h1_statistics": [float(v) for v in h1],
        "decision_rule": "z > eta (strict)",
    }
    if eta is None or calibration_status != VALID:
        # Same schema as the valid branch, with every rate None: a caller must be able to
        # read the fields uniformly and see that nothing was measured, not KeyError.
        out.update({
            "n_false_alarms": None, "p_fa": None, "p_fa_ci": None,
            "n_detections": None, "p_d": None, "p_d_ci": None,
            "p_miss": None, "n_missed": None,
            "reason": ("no valid threshold: calibration was insufficient, so no formal "
                       "P_FA-constrained P_D may be reported for this target"),
            "formal_rates_withheld": True,
        })
        return out
    fa = int(np.count_nonzero(h0 > eta))
    det = int(np.count_nonzero(h1 > eta))
    out.update({
        "n_false_alarms": fa,
        "p_fa": fa / n0 if n0 else None,
        "p_fa_ci": binomial_ci(fa, n0, confidence) if n0 else None,
        "n_detections": det,
        "p_d": det / n1 if n1 else None,
        "p_d_ci": binomial_ci(det, n1, confidence) if n1 else None,
        "p_miss": (n1 - det) / n1 if n1 else None,
        "n_missed": n1 - det,
        "formal_rates_withheld": False,
    })
    return out