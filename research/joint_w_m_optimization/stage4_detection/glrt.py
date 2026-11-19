"""Stage 4A: the noncooperative GLRT detector for RIS-modulated LFM echoes.

The model (SPL_RESEARCH_PLAN 2026-11-19, sections 2-3)
-----------------------------------------------------
    H0: y = w
    H1: y = g P_k X m + w,      w ~ CN(0, sigma^2 I_N),  m in Q^M

The radar knows its own LFM reference ``x`` and the four-state alphabet
``Q = {1, j, -1, -j}``.  It does **not** know whether a target is present, the delay
``k``, the complex gain ``g``, the QPSK sequence, the switching instants, the number of
switches, the number of segments or the hold times.

**The receiver model is samplewise: ``m in Q^M``, i.e. ``S = I_M`` and ``B = M``.**
That set contains every piecewise-constant QPSK sequence for every possible segmentation,
so unknown segment boundaries and counts are covered implicitly.  The receiver is never
given the generator's segmentation.  Passing a true ``S`` would reintroduce exactly the
cooperative assumption this research line removed.

Derivation
----------
With ``E_x = ||x||^2`` and ``c_k = X^H P_k^H y``, and because ``|m_i| = |x_i| = 1`` gives
``||P_k X m||^2 = E_x``, the ML gain at fixed ``(k, m)`` is ``g_hat = m^H c_k / E_x`` and
the full-record residual is ``||y||^2 - J_k(m)`` with ``J_k(m) = |m^H c_k|^2 / E_x``.
Maximising over the discrete nuisance parameters gives the joint statistic

    T(y) = max_{k in K} max_{m in Q^M} J_k(m).

*Known sigma^2.*  ``log Lambda = T(y) / sigma^2``; decide H1 when ``T > eta``.

*Unknown sigma^2, shared by H0 and H1.*  ``sigma0_hat^2 = ||y||^2 / N`` and
``sigma1_hat^2 = (||y||^2 - T) / N``.  The ``(pi sigma^2)^{-N}`` and ``exp(-N)`` factors
cancel in the ratio, leaving

    Lambda = (||y||^2 / (||y||^2 - T))^N = (1 - rho)^{-N},   rho = T / ||y||^2,

which is strictly increasing in ``rho`` on ``[0, 1)``.  So ``rho > eta_rho`` is an
equivalent test, and it is the one implemented because it is bounded and scale-free.

Degenerate cases, handled explicitly rather than by a silent convention
----------------------------------------------------------------------
* ``y = 0``: ``T = 0`` and ``||y||^2 = 0``, so ``rho = 0/0``.  There is no evidence for
  H1; the detector reports ``rho = 0`` **with a degenerate flag** and decides H0.  The
  known-variance test is unaffected (``T = 0``).
* Zero residual, ``T = ||y||^2``: ``sigma1_hat^2 = 0`` and ``Lambda = +inf``.  This is a
  noiseless exact match; the detector decides H1 and flags it.  ``rho = 1``.
* **Interval straddling the threshold.**  ``T`` is an exact rational but ``||y||^2`` is
  only known within a certified interval, so ``rho`` is an interval too.  If
  ``[rho_lo, rho_hi]`` straddles ``eta_rho`` the decision is ``UNRESOLVED`` -- never a
  float midpoint silently compared against the threshold.
* ``UNRESOLVED`` from the certified search is **never** used as a certified detection
  decision; it propagates to both tests.

Noise convention
----------------
``w ~ CN(0, sigma^2 I_N)`` means ``E[|w_i|^2] = sigma^2``, i.e. real and imaginary parts
are each ``N(0, sigma^2 / 2)``.  This matches the frozen generator.  Stating it matters:
a factor-of-two convention error shifts every threshold by 3 dB.

Thresholds
----------
``T`` is a maximum over ``L`` **correlated** windows and ``4^M`` sequences.  A single
matched-filter chi-square threshold does not apply, and the windows are not independent.
Thresholds must be calibrated on independent H0 records; see :mod:`baselines`.

Inner route policy (measured, not assumed)
------------------------------------------
R1.3's ``solve_inner`` prefers ``4^B`` enumeration whenever ``B <= max_enum_B`` (default
8), because enumeration is the structurally independent oracle.  For a *detection*
receiver that solves every record this is catastrophic: measured on one window at
``B = 8``, enumeration took **5298.52 ms** against **1.75 ms** for the rational phase
sweep -- a factor of **3028** -- with a bit-identical exact ``J*``.  At ``B = 6`` the
factor is 171, at ``B = 4`` it is 12.5, and for ``B >= 10`` both routes are the sweep.
This is why an M=8 record initially appeared 100-1000x *slower* than an M=32 record.

The sweep is proved exact for any ``B`` (R1.2's ``t = tan(phi)`` rational parametrisation;
re-verified per window against full enumeration in Part C category 12).  So the detection
path defaults to ``allow_exact_enumeration=False`` and records the choice in
``GLRTResult.inner_route_policy``.  This is a documented cost decision, **not** a bypass
of certification: disabling the sweep instead (``allow_exact_sweep=False``) still yields
``UNRESOLVED`` / ``not_certified``, and the equivalence of the two routes is tested.

Gauge
-----
``m -> q m``, ``g -> g / q`` for ``q in Q`` leaves ``y`` unchanged, so ``T`` is
gauge-invariant but the absolute symbol phase is **not identifiable**.  Recovery is
reported gauge-aligned (first symbol rotated to 1); see :func:`gauge_align`.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from fractions import Fraction
from typing import Optional

import numpy as np

from ..model import QPSK_ALPHABET, GainModel, num_legal_windows
from ..segmentation import Segmentation
from ..stage3b_r1_3.certified_bnb import CERTIFIED_TIED_MIN_K, CERTIFIED_UNIQUE, UNRESOLVED
from ..stage3b_r1_4.certified import certified_bnb_r1_4
from ..stage3b_r1_4.environment import EnvironmentContract, assert_certifiable

__all__ = [
    "DECISION_H0",
    "DECISION_H1",
    "DECISION_UNRESOLVED",
    "GLRTResult",
    "gauge_align",
    "glrt_detect",
    "receiver_segmentation",
    "rho_interval",
    "unknown_variance_decision",
    "known_variance_decision",
]

DECISION_H0 = "H0"
DECISION_H1 = "H1"
DECISION_UNRESOLVED = "UNRESOLVED"

_CERTIFIED = (CERTIFIED_UNIQUE, CERTIFIED_TIED_MIN_K)


def receiver_segmentation(M: int) -> Segmentation:
    """The **only** segmentation a receiver may use: ``S = I_M``, ``B = M``.

    Every block has length 1, so ``m in Q^M`` is unrestricted samplewise QPSK.  This
    function exists so that no caller can accidentally pass a generator's segmentation:
    the detection path builds its own from ``M`` alone.
    """
    if M < 1:
        raise ValueError("M must be positive")
    return Segmentation.from_lengths([1] * M)


def gauge_align(symbols: np.ndarray) -> tuple:
    """Rotate a QPSK sequence so its first symbol is 1, and return the rotation used.

    Returns ``(aligned, q)`` with ``aligned = conj(q) * symbols`` and ``q = symbols[0]``.
    The gain must be multiplied by ``q`` to keep ``g * m`` invariant.  Absolute phase is
    not identifiable without an external reference, so every recovery metric must compare
    gauge-aligned sequences; this function is the single place that convention is defined.
    """
    s = np.asarray(symbols, dtype=np.complex128).ravel()
    if s.size == 0:
        raise ValueError("empty symbol sequence")
    q = complex(s[0])
    if q not in QPSK_ALPHABET:
        raise ValueError(f"first symbol {q!r} is not in the QPSK alphabet")
    return np.conj(q) * s, q


def rho_interval(t_exact: Fraction, y_lo: float, y_hi: float) -> dict:
    """Certified interval for ``rho = T / ||y||^2``, with the degenerate cases named.

    ``T`` is exact; ``||y||^2`` is a certified interval.  ``rho`` is increasing in ``T``
    and decreasing in ``||y||^2``, so the endpoints come from the corner combinations.
    Both are rounded outward, so the returned interval contains the true ``rho``.
    """
    if t_exact < 0:
        raise ValueError("T must be non-negative")
    if y_lo < 0:
        raise ValueError("||y||^2 lower bound must be non-negative")
    flags = []
    if y_hi == 0.0:
        # y is exactly zero: T must be zero too, rho is 0/0.  No evidence for H1.
        flags.append("y_is_zero_rho_undefined_set_to_zero")
        return {"rho_lo": 0.0, "rho_hi": 0.0, "rho": 0.0, "flags": tuple(flags),
                "zero_residual_possible": False, "y_is_zero": True}
    zero_residual_possible = t_exact >= Fraction(y_lo)
    if zero_residual_possible:
        flags.append("zero_residual_possible_lambda_may_be_infinite")
    # With an interval norm, exact zero residual cannot always be *certained*: the true
    # norm lies in [y_lo, y_hi] and T <= norm, so T >= y_lo means the residual interval
    # [y_lo - T, y_hi - T] contains zero.  When the norm is exactly representable the
    # interval collapses and this becomes an equality test.  Reporting "possible" is
    # honest; claiming certainty from a widened interval would not be.
    # rho_lo = T / y_hi  (largest denominator), rho_hi = T / y_lo (smallest denominator)
    rho_lo = float(t_exact / Fraction(y_hi)) if y_hi > 0 else 0.0
    if y_lo > 0:
        rho_hi = float(t_exact / Fraction(y_lo))
    else:
        rho_hi = math.inf if t_exact > 0 else 0.0
    rho_lo = max(0.0, math.nextafter(rho_lo, -math.inf))
    rho_hi = min(1.0, math.nextafter(rho_hi, math.inf)) if math.isfinite(rho_hi) else 1.0
    if rho_hi < rho_lo:
        rho_hi = rho_lo
    return {"rho_lo": rho_lo, "rho_hi": rho_hi, "rho": (rho_lo + rho_hi) / 2.0,
            "flags": tuple(flags), "zero_residual_possible": bool(zero_residual_possible),
            "y_is_zero": False}


def known_variance_decision(t_exact: Fraction, sigma2: float, eta: float) -> dict:
    """``T > eta`` with ``T`` exact, so the comparison is exact, not float-vs-float.

    ``eta`` is a float threshold from calibration; it is lifted to ``Fraction`` so the
    comparison is against the exact statistic.  ``log_lambda = T / sigma2`` is reported
    for reference but the decision uses ``T`` directly, avoiding a division that could
    round across the threshold.
    """
    if not (sigma2 > 0) or not math.isfinite(sigma2):
        raise ValueError("sigma^2 must be positive and finite")
    eta_fr = Fraction(eta)
    if t_exact > eta_fr:
        decision = DECISION_H1
    elif t_exact < eta_fr:
        decision = DECISION_H0
    else:
        # Exact equality with the threshold: the rule is strict `>`, so this is H0.
        decision = DECISION_H0
    return {"decision": decision,
            "log_lambda": float(t_exact / Fraction(sigma2)),
            "T_exact": str(t_exact), "eta": eta,
            "exact_equality_with_threshold": t_exact == eta_fr}


def unknown_variance_decision(rho_lo: float, rho_hi: float, eta_rho: float,
                              certification_status: str) -> dict:
    """Decide on the **interval**, refusing when it straddles the threshold.

    A float midpoint comparison would silently resolve an ambiguity the certification
    deliberately left open.  ``UNRESOLVED`` from the search also propagates: an
    uncertified statistic cannot support a certified detection decision.
    """
    if certification_status not in _CERTIFIED:
        return {"decision": DECISION_UNRESOLVED,
                "reason": f"search status is {certification_status}, not certified; "
                          "an uncertified statistic cannot support a certified decision"}
    if rho_lo > eta_rho:
        return {"decision": DECISION_H1, "reason": "rho_lo > eta_rho"}
    if rho_hi <= eta_rho:
        return {"decision": DECISION_H0, "reason": "rho_hi <= eta_rho"}
    return {"decision": DECISION_UNRESOLVED,
            "reason": f"rho interval [{rho_lo}, {rho_hi}] straddles eta_rho={eta_rho}"}


@dataclass
class GLRTResult:
    """Everything the detection interface reports, including what it could not prove."""

    # statistic
    T: float
    T_exact: str
    y_norm2: float
    y_norm2_lo: float
    y_norm2_hi: float
    rho: float
    rho_lo: float
    rho_hi: float
    # estimates
    k_hat: int
    symbols_raw: np.ndarray
    symbols_gauge_aligned: np.ndarray
    gauge_rotation: complex
    gain: complex
    gain_gauged: complex
    # certification
    certification_status: str
    certification_reason: str
    safety_level: str
    n_windows_scored: int
    n_windows_exact_solved: int
    n_windows_valid_pruned: int
    n_inner_uncertified: int
    tied_ks: tuple
    # decisions (filled by the caller's thresholds; None until then)
    known_variance: Optional[dict] = None
    unknown_variance: Optional[dict] = None
    # bookkeeping
    degenerate_flags: tuple = ()
    environment_certifiable: bool = True
    timings_s: dict = field(default_factory=dict)
    receiver_model: str = "samplewise_S_is_I_M_B_equals_M"
    #: Which inner routes were enabled.  Recorded so the cost decision above is auditable
    #: from the result alone, without reading the call site.
    inner_route_policy: dict = field(default_factory=dict)

    def decide(self, *, sigma2: Optional[float] = None, eta: Optional[float] = None,
               eta_rho: Optional[float] = None) -> "GLRTResult":
        """Attach decisions for whichever thresholds are supplied."""
        t_exact = Fraction(self.T_exact)
        if sigma2 is not None and eta is not None:
            self.known_variance = known_variance_decision(t_exact, sigma2, eta)
            if self.certification_status not in _CERTIFIED:
                self.known_variance = {
                    "decision": DECISION_UNRESOLVED,
                    "reason": f"search status is {self.certification_status}"}
        if eta_rho is not None:
            self.unknown_variance = unknown_variance_decision(
                self.rho_lo, self.rho_hi, eta_rho, self.certification_status)
        return self


def glrt_detect(y, x, *, contract: Optional[EnvironmentContract] = None,
                allow_exact_sweep: bool = True, max_exact_B: int = 8,
                allow_exact_enumeration: bool = False) -> GLRTResult:
    """Compute the exact GLRT statistic and the joint estimates, samplewise.

    Calls R1.4's certified search, which calls R1.3's.  **No new phase sweep or B1 is
    implemented here** -- the task book forbids duplicating the solver, and duplicating
    it would also create a second copy whose certification could drift.

    The receiver segmentation is built from ``M = len(x)`` alone.  The caller cannot pass
    a segmentation, so the generator's true boundaries cannot leak in by accident.

    ``allow_exact_enumeration`` defaults to ``False`` for the measured cost reason in the
    module docstring (3028x at B=8, identical exact statistic).  Set it to ``True`` to
    cross-check against the independent ``4^B`` oracle; the statistic must not change.
    """
    y = np.ascontiguousarray(y, dtype=np.complex128).ravel()
    x = np.ascontiguousarray(x, dtype=np.complex128).ravel()
    if x.size == 0:
        raise ValueError("empty reference")
    if y.size < x.size:
        raise ValueError("record shorter than the reference pulse")
    c = assert_certifiable(contract)
    seg = receiver_segmentation(x.size)          # S = I_M, B = M -- the only legal choice
    r = certified_bnb_r1_4(y, x, seg, GainModel.COMPLEX,
                           allow_exact_enumeration=allow_exact_enumeration,
                           allow_exact_sweep=allow_exact_sweep,
                           max_exact_B=max_exact_B, contract=c)
    t_exact = Fraction(r.explained_exact)
    rho = rho_interval(t_exact, r.r13.y_norm2_lo, r.r13.y_norm2_hi)
    aligned, q = gauge_align(r.symbols)
    flags = list(rho["flags"])
    if r.status not in _CERTIFIED:
        flags.append(f"search_{r.status}")
    if r.r13.n_inner_uncertified:
        flags.append("inner_optimum_uncertified")
    return GLRTResult(
        T=float(t_exact), T_exact=str(t_exact),
        y_norm2=r.r13.y_norm2, y_norm2_lo=r.r13.y_norm2_lo, y_norm2_hi=r.r13.y_norm2_hi,
        rho=rho["rho"], rho_lo=rho["rho_lo"], rho_hi=rho["rho_hi"],
        k_hat=int(r.k), symbols_raw=np.asarray(r.symbols, dtype=np.complex128),
        symbols_gauge_aligned=aligned, gauge_rotation=q,
        gain=r.gain, gain_gauged=r.gain_gauged,
        certification_status=r.status, certification_reason=r.r13.status_reason,
        safety_level=r.safety_level,
        n_windows_scored=r.r13.n_windows_scored,
        n_windows_exact_solved=r.r13.n_windows_exact_solved,
        n_windows_valid_pruned=r.r13.n_windows_valid_pruned,
        n_inner_uncertified=r.r13.n_inner_uncertified,
        tied_ks=r.tied_ks,
        degenerate_flags=tuple(flags),
        environment_certifiable=c.certifiable,
        timings_s=dict(r.timings_s),
        inner_route_policy={"allow_exact_enumeration": bool(allow_exact_enumeration),
                            "allow_exact_sweep": bool(allow_exact_sweep),
                            "max_exact_B": int(max_exact_B),
                            "B": int(x.size)},
    )
