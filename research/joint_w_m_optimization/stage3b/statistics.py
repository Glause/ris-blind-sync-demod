"""Phase 3-6 statistics: binomial intervals for rates, paired bootstrap for reals.

The correction this module exists to make
-----------------------------------------
Stage 3A reported every metric with a paired bootstrap interval.  For a
*continuous* metric that is appropriate.  For a *binary* metric it is not: when
all 100 records succeed, every bootstrap resample also has 100 successes, so the
resampled statistic is constant and the percentile interval collapses to
``[1.000, 1.000]``.  Reporting that as "100% [100%, 100%]" states that the true
success probability is known exactly, which the data do not support -- 100/100 is
perfectly consistent with a true rate of 0.97.

So the two families are handled differently, and the report must say which was
used:

``wilson_interval`` / ``clopper_pearson_interval``
    For Delay Hit Rate, Frame Accuracy, Joint Success Rate, Candidate Recall@K
    and the B1-vs-Exact-ML per-record agreement rate.  Wilson is the default
    because it has better coverage properties at extreme ``p`` than the Wald
    interval and is not degenerate at ``k = n``.  Clopper-Pearson is reported
    alongside it as the exact (conservative) interval; both are computed from the
    binomial, never by resampling.

``paired_bootstrap_difference``
    For Delay MAE, Gain NMSE, Profile Likelihood, runtime, and any difference
    between two methods measured on the *same* records.  The pairing is preserved
    by resampling record indices once and applying the same permutation to both
    methods -- shuffling the two methods independently would destroy exactly the
    variance reduction the paired design was chosen for.

Clopper-Pearson needs the quantile function of the beta distribution.  ``scipy``
is not available in this environment, so it is computed from ``mpmath``'s
regularised incomplete beta by bisection; the routine is monotone and bracketed,
so bisection is sufficient and the tolerance is explicit.
"""
from __future__ import annotations

import math
from typing import Optional, Sequence

import numpy as np

__all__ = [
    "binomial_intervals",
    "clopper_pearson_interval",
    "paired_bootstrap_difference",
    "unpaired_bootstrap_mean",
    "wilson_interval",
    "z_score",
]


def z_score(confidence: float = 0.95) -> float:
    """Two-sided normal quantile, e.g. 1.959963985 for 95%."""
    from mpmath import mp, erfinv, sqrt
    mp.dps = 30
    c = float(confidence)
    if not 0.0 < c < 1.0:
        raise ValueError("confidence must lie in (0, 1)")
    return float(sqrt(2) * erfinv(c))


def wilson_interval(k: int, n: int, confidence: float = 0.95) -> tuple[float, float]:
    """Wilson score interval for a binomial proportion.

    Well defined at ``k = 0`` and ``k = n`` (it does not collapse to a point),
    which is exactly the case a bootstrap interval gets wrong.
    """
    k, n = int(k), int(n)
    if n <= 0:
        raise ValueError("n must be positive")
    if not 0 <= k <= n:
        raise ValueError(f"k={k} outside [0, {n}]")
    z = z_score(confidence)
    z2 = z * z
    denom = n + z2
    centre = (k + 0.5 * z2) / denom
    half = (z / denom) * math.sqrt(k * (n - k) / n + 0.25 * z2)
    return max(0.0, centre - half), min(1.0, centre + half)


def _beta_ppf(p: float, a: float, b: float, tol: float = 1e-12) -> float:
    """Quantile of ``Beta(a, b)`` by bisection on the regularised incomplete beta."""
    from mpmath import mp, betainc, mpf
    mp.dps = 40
    if p <= 0.0:
        return 0.0
    if p >= 1.0:
        return 1.0
    target = mpf(p)

    def cdf(x: float):
        return betainc(mpf(a), mpf(b), 0, mpf(x), regularized=True)

    lo, hi = 0.0, 1.0
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if cdf(mid) < target:
            lo = mid
        else:
            hi = mid
        if hi - lo < tol:
            break
    return 0.5 * (lo + hi)


def clopper_pearson_interval(k: int, n: int,
                             confidence: float = 0.95) -> tuple[float, float]:
    """Exact Clopper-Pearson interval -- conservative, never anti-conservative."""
    k, n = int(k), int(n)
    if n <= 0:
        raise ValueError("n must be positive")
    if not 0 <= k <= n:
        raise ValueError(f"k={k} outside [0, {n}]")
    alpha = 1.0 - float(confidence)
    lo = 0.0 if k == 0 else _beta_ppf(alpha / 2.0, k, n - k + 1)
    hi = 1.0 if k == n else _beta_ppf(1.0 - alpha / 2.0, k + 1, n - k)
    return float(lo), float(hi)


def binomial_intervals(k: int, n: int, confidence: float = 0.95) -> dict:
    """Both binomial intervals plus an explicit note about the degenerate case.

    The ``degenerate_under_bootstrap`` flag is the point of this module: whenever
    ``k`` is ``0`` or ``n``, a percentile bootstrap interval would have zero width
    and must not be reported as if the rate were known exactly.
    """
    k, n = int(k), int(n)
    w = wilson_interval(k, n, confidence)
    cp = clopper_pearson_interval(k, n, confidence)
    p = (k / n) if n else float("nan")
    return {
        "k": k, "n": n, "rate": p,
        "confidence": float(confidence),
        "method": "wilson+clopper_pearson",
        "wilson_lo": w[0], "wilson_hi": w[1],
        "clopper_pearson_lo": cp[0], "clopper_pearson_hi": cp[1],
        "degenerate_under_bootstrap": bool(k == 0 or k == n),
        "note": ("a percentile bootstrap of a 0/n or n/n binary sample is constant "
                 "across resamples and yields a zero-width interval; the binomial "
                 "intervals above do not") if (k == 0 or k == n) else "",
    }


def paired_bootstrap_difference(a: Sequence[float], b: Sequence[float], *,
                                n_boot: int = 2000, seed: int = 1729,
                                confidence: float = 0.95) -> dict:
    """Bootstrap CI for ``mean(a) - mean(b)`` on **paired** observations.

    One index permutation per draw is applied to both vectors, so the record-level
    pairing survives.  ``a`` and ``b`` must be aligned element by element (the
    same record fed to two methods); a length mismatch raises rather than silently
    truncating, because misaligned pairing would fabricate a difference.
    """
    a = np.asarray(a, dtype=np.float64).ravel()
    b = np.asarray(b, dtype=np.float64).ravel()
    if a.shape != b.shape:
        raise ValueError(f"paired bootstrap needs equal lengths, got {a.shape} vs {b.shape}")
    n = a.size
    if n == 0:
        raise ValueError("empty sample")
    rng = np.random.default_rng(int(seed))
    diff = a - b
    observed = float(diff.mean())
    idx = rng.integers(0, n, size=(int(n_boot), n))
    boots = diff[idx].mean(axis=1)
    lo_q = 0.5 * (1.0 - float(confidence))
    hi_q = 1.0 - lo_q
    lo, hi = np.percentile(boots, [100 * lo_q, 100 * hi_q])
    return {
        "method": "paired_bootstrap_percentile",
        "n": int(n), "n_boot": int(n_boot), "seed": int(seed),
        "mean_difference": observed,
        "ci_lo": float(lo), "ci_hi": float(hi),
        "bootstrap_sd": float(boots.std(ddof=1)) if n_boot > 1 else 0.0,
        "excludes_zero": bool(lo > 0.0 or hi < 0.0),
        "all_differences_zero": bool(np.all(diff == 0.0)),
        "note": ("the paired difference is identically zero, so the interval "
                 "degenerates to a point; this is an exact agreement, not a "
                 "sample of a noisy difference") if np.all(diff == 0.0) else "",
    }


def unpaired_bootstrap_mean(values: Sequence[float], *, n_boot: int = 2000,
                            seed: int = 1729,
                            confidence: float = 0.95) -> dict:
    """Bootstrap CI for a single mean -- continuous metrics only."""
    v = np.asarray(values, dtype=np.float64).ravel()
    n = v.size
    if n == 0:
        raise ValueError("empty sample")
    rng = np.random.default_rng(int(seed))
    idx = rng.integers(0, n, size=(int(n_boot), n))
    boots = v[idx].mean(axis=1)
    lo_q = 0.5 * (1.0 - float(confidence))
    lo, hi = np.percentile(boots, [100 * lo_q, 100 * (1.0 - lo_q)])
    return {
        "method": "unpaired_bootstrap_percentile",
        "n": int(n), "n_boot": int(n_boot), "seed": int(seed),
        "mean": float(v.mean()),
        "ci_lo": float(lo), "ci_hi": float(hi),
        "sd": float(v.std(ddof=1)) if n > 1 else 0.0,
    }
