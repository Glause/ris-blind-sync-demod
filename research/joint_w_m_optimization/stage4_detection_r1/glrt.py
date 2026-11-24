"""Stage 4A-R1: the noncooperative GLRT detector, with the numeric boundaries closed.

The mathematics is unchanged from Stage 4A (see
``stage4_detection/reports/STAGE4A_MATHEMATICAL_DERIVATION.md``): samplewise
``m in Q^M``, ``T = max_k max_m |m^H c_k|^2 / E_x``, known-variance ``log Lambda = T/sigma^2``,
shared-unknown-variance ``Lambda = (1-rho)^{-N}`` monotone in ``rho = T/||y||^2``.

Two boundary defects are fixed here.

1. ``rho_interval`` overflowed on an infinite norm bound
-------------------------------------------------------
R1.3's ``norm2_interval`` deliberately returns ``(lo, +inf)`` when ``||y||^2`` exceeds
binary64, because the norm enters only a *reported* quantity and refusing the whole
optimality proof would be over-strict.  But Stage 4A's ``rho_interval`` did
``Fraction(y_hi)``, and ``Fraction(inf)`` raises.  So a record with a perfectly well-defined
optimum and an unrepresentable norm crashed the detector instead of being reported.

The fix propagates the interval conservatively through every combination of finite /
zero / infinite endpoints, keeps ``0 <= rho_lo <= rho_hi <= 1`` (the upper bound is the
Cauchy-Schwarz theorem ``T <= ||y||^2``, not an empirical clip), never produces NaN, and
marks a case UNRESOLVED when the interval cannot support a decision.

2. ``glrt_detect`` silently converted the input dtype
----------------------------------------------------
Stage 4A did ``np.ascontiguousarray(y, dtype=np.complex128)`` before any check, so an
object array, a wide float, or an out-of-range integer would be silently narrowed or
coerced *before* the certification layer ever saw it.  The certified claim is about the
original binary64 input, so an undeclared precision loss ahead of it invalidates the claim.

Here the original dtype is inspected first.  Accepted: dtypes that embed **exactly** into
binary64 (float16/32/64, complex64/128, bool, and integers whose every value is within
+-2^53, checked elementwise).  Refused: object, longdouble/clongdouble wider than binary64,
strings, datetimes, and out-of-range integers.  The actual input dtype and the conversion
performed are recorded in the result.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from fractions import Fraction
from typing import Optional

import numpy as np

from ..model import GainModel, num_legal_windows
from ..segmentation import Segmentation
from ..stage3b_r1_3.certified_bnb import CERTIFIED_TIED_MIN_K, CERTIFIED_UNIQUE, UNRESOLVED
from ..stage3b_r1_3.interval_sum import float_down_sat, float_up_sat
from ..stage3b_r1_4_1.certified import certified_bnb_r1_4_1
from ..stage3b_r1_4_1.environment import R141Contract, assert_certifiable

__all__ = [
    "DECISION_H0",
    "DECISION_H1",
    "DECISION_UNRESOLVED",
    "GLRTResult",
    "UnsupportedInputDtype",
    "gauge_align",
    "glrt_detect",
    "known_variance_decision",
    "receiver_segmentation",
    "rho_interval",
    "unknown_variance_decision",
    "validate_input_dtype",
]

DECISION_H0 = "H0"
DECISION_H1 = "H1"
DECISION_UNRESOLVED = "UNRESOLVED"
_CERTIFIED = (CERTIFIED_UNIQUE, CERTIFIED_TIED_MIN_K)

#: Stage 5C: the production default phase-sweep implementation.  Stage 5B-C proved the
#: accelerated sweep Fraction-identical to the reference (value / symbols / tie-break / BnB
#: certification path) and measured real M=320 speedups; it is now the production default.
#: The reference remains available as an EXPLICIT fallback via sweep_impl="reference".
PRODUCTION_DEFAULT_SWEEP = "accelerated"
VALID_SWEEP_IMPLS = ("reference", "accelerated")

#: Dtypes whose every value embeds exactly into binary64 by widening.
_EXACT_WIDENING_DTYPES = frozenset(
    np.dtype(t) for t in (np.float16, np.float32, np.float64, np.complex64, np.complex128))
_INT_EXACT_LIMIT = 2 ** 53


class UnsupportedInputDtype(TypeError):
    """The input dtype cannot be embedded exactly into binary64; refused, not coerced."""


def validate_input_dtype(a, name: str) -> tuple:
    """Inspect the ORIGINAL dtype before any conversion.  Returns ``(array, info)``.

    The array is returned unconverted so the caller controls when widening happens; the
    info dict records what was seen and what conversion is therefore exact.
    """
    arr = np.asarray(a)                      # deliberately no dtype= argument
    dt = arr.dtype
    info = {"name": name, "input_dtype": str(dt), "input_kind": dt.kind,
            "shape": list(arr.shape)}
    if dt in _EXACT_WIDENING_DTYPES:
        info["conversion"] = "exact widening to complex128"
        info["exact"] = True
    elif dt.kind == "b":
        info["conversion"] = "bool -> 0/1, exact"
        info["exact"] = True
    elif dt.kind in "iu":
        # integers embed exactly iff |v| <= 2^53; check in the ORIGINAL dtype so an
        # unsigned value above 2^63 is not wrapped by a cast before being examined
        too_big = bool(np.any(arr > _INT_EXACT_LIMIT))
        too_small = bool(np.any(arr < -_INT_EXACT_LIMIT)) if dt.kind == "i" else False
        if too_big or too_small:
            raise UnsupportedInputDtype(
                f"{name}: integer dtype {dt} contains values outside +-{_INT_EXACT_LIMIT}, "
                "which do not embed exactly into binary64. Refusing rather than silently "
                "rounding the input before certification.")
        info["conversion"] = f"integer {dt} -> binary64, verified |v| <= 2^53 elementwise"
        info["exact"] = True
    else:
        raise UnsupportedInputDtype(
            f"{name}: dtype {dt} (kind {dt.kind!r}) is not accepted. Only dtypes that embed "
            "exactly into binary64 are allowed (float16/32/64, complex64/128, bool, and "
            "integers within +-2^53). object, wide longdouble/clongdouble, string and "
            "datetime inputs are refused, because a silent narrowing before the "
            "certification layer would invalidate the claim about the original input.")
    finite = np.all(np.isfinite(arr.view(np.float64))) if dt.kind in "fc" else np.all(np.isfinite(arr))
    if not finite:
        raise ValueError(f"{name}: contains NaN or Inf; no certified statistic exists")
    info["all_finite"] = True
    return arr, info


def receiver_segmentation(M: int) -> Segmentation:
    """The **only** segmentation a receiver may use: ``S = I_M``, ``B = M``."""
    if M < 1:
        raise ValueError("M must be positive")
    return Segmentation.from_lengths([1] * M)


def gauge_align(symbols: np.ndarray) -> tuple:
    """Rotate so the first symbol is 1; return ``(aligned, q)`` with ``aligned = conj(q)*s``.

    Absolute phase is not identifiable (the four-fold gauge ``m -> q m, g -> g/q``), so
    every recovery metric must compare gauge-aligned sequences.
    """
    s = np.asarray(symbols, dtype=np.complex128).ravel()
    if s.size == 0:
        raise ValueError("empty symbol sequence")
    from ..model import QPSK_ALPHABET
    q = complex(s[0])
    if q not in QPSK_ALPHABET:
        raise ValueError(f"first symbol {q!r} is not in the QPSK alphabet")
    return np.conj(q) * s, q


def rho_interval(t_exact: Fraction, y_lo: float, y_hi: float) -> dict:
    """Conservative certified interval for ``rho = T/||y||^2``, total over all endpoints.

    ``T`` is an exact rational; ``||y||^2`` is known only within ``[y_lo, y_hi]``, which
    R1.3 may return with ``y_hi = +inf`` on overflow.  ``rho`` decreases in the norm, so
    the corners are ``T/y_hi`` (lower) and ``T/y_lo`` (upper).  Every combination of
    finite / zero / infinite endpoints is handled explicitly:

    * ``y_hi == 0``: the record is exactly zero, ``rho = 0/0``; reported as 0 with a flag.
    * ``y_hi == +inf``: ``rho_lo = 0`` (dividing by an unbounded denominator).
    * ``y_lo == 0`` and ``T > 0``: ``rho_hi`` would be ``+inf``; clipped to 1, which is
      valid because ``T <= ||y||^2`` is a theorem, not an empirical bound.
    * ``y_lo == +inf``: the norm's lower bound itself overflowed, so only the trivial
      ``[0, 1]`` is defensible; flagged as such.
    * ``T == 0``: ``rho = 0`` for any positive norm, so the interval collapses to 0.
    * ``T > y_hi`` (finite): contradicts ``T <= ||y||^2``; the interval is inconsistent and
      the result is marked not certifiable rather than silently clipped.

    Huge finite rationals are converted with the saturating directed helpers, so no
    ``OverflowError`` escapes and no NaN is produced.
    """
    if not isinstance(t_exact, Fraction):
        t_exact = Fraction(t_exact)
    if t_exact < 0:
        raise ValueError("T must be non-negative")
    for v, nm in ((y_lo, "y_norm2_lo"), (y_hi, "y_norm2_hi")):
        if math.isnan(v):
            raise ValueError(f"{nm} is NaN; no rho interval exists")
    if y_lo < 0:
        raise ValueError("||y||^2 lower bound must be non-negative")
    if y_hi < y_lo:
        raise ValueError(f"invalid norm interval: lo={y_lo} > hi={y_hi}")

    flags: list = []
    out = {"rho_lo": 0.0, "rho_hi": 0.0, "rho": 0.0, "flags": (),
           "zero_residual_possible": False, "y_is_zero": False,
           "norm_upper_infinite": bool(math.isinf(y_hi)),
           "norm_lower_infinite": bool(math.isinf(y_lo)),
           "certifiable": True}

    # --- exactly zero record -------------------------------------------------
    if y_hi == 0.0:
        flags.append("y_is_zero_rho_undefined_set_to_zero")
        out.update({"flags": tuple(flags), "y_is_zero": True})
        return out

    # --- T == 0: rho is 0 for every positive norm ----------------------------
    if t_exact == 0:
        flags.append("T_is_zero_rho_is_zero")
        out.update({"flags": tuple(flags)})
        return out

    # --- norm lower bound itself overflowed ----------------------------------
    if math.isinf(y_lo):
        flags.append("norm_lower_bound_infinite_only_trivial_rho_bounds_defensible")
        out.update({"rho_lo": 0.0, "rho_hi": 1.0, "rho": 0.5, "flags": tuple(flags)})
        return out

    # --- consistency with the theorem T <= ||y||^2 ---------------------------
    if math.isfinite(y_hi) and t_exact > Fraction(y_hi):
        flags.append("inconsistent_T_exceeds_certified_norm_upper_bound")
        out.update({"rho_lo": 0.0, "rho_hi": 1.0, "rho": 0.5,
                    "flags": tuple(flags), "certifiable": False})
        return out

    zero_residual_possible = math.isfinite(y_lo) and t_exact >= Fraction(y_lo)
    if zero_residual_possible:
        flags.append("zero_residual_possible_lambda_may_be_infinite")

    # --- lower end: T / y_hi -------------------------------------------------
    if math.isinf(y_hi):
        rho_lo = 0.0
        flags.append("norm_upper_infinite_rho_lower_is_zero")
    else:
        rho_lo = float_down_sat(t_exact / Fraction(y_hi))
        rho_lo = max(0.0, min(1.0, rho_lo))
        rho_lo = max(0.0, math.nextafter(rho_lo, -math.inf))

    # --- upper end: T / y_lo -------------------------------------------------
    if y_lo == 0.0:
        rho_hi = 1.0                      # theorem T <= ||y||^2, not an empirical clip
        flags.append("norm_lower_zero_rho_upper_clipped_to_one_by_theorem")
    else:
        rho_hi = float_up_sat(t_exact / Fraction(y_lo))
        rho_hi = max(0.0, min(1.0, rho_hi))
        rho_hi = min(1.0, math.nextafter(rho_hi, math.inf)) if math.isfinite(rho_hi) else 1.0

    if rho_hi < rho_lo:
        rho_hi = rho_lo
    out.update({"rho_lo": float(rho_lo), "rho_hi": float(rho_hi),
                "rho": float((rho_lo + rho_hi) / 2.0),
                "flags": tuple(flags),
                "zero_residual_possible": bool(zero_residual_possible)})
    return out


def known_variance_decision(t_exact: Fraction, sigma2: float, eta: float) -> dict:
    """``T > eta`` compared exactly, with ``eta`` lifted to ``Fraction``."""
    if not (sigma2 > 0) or not math.isfinite(sigma2):
        raise ValueError("sigma^2 must be positive and finite")
    eta_fr = Fraction(eta)
    decision = DECISION_H1 if t_exact > eta_fr else DECISION_H0
    return {"decision": decision,
            "log_lambda": float(t_exact / Fraction(sigma2)),
            "T_exact": str(t_exact), "eta": eta,
            "exact_equality_with_threshold": t_exact == eta_fr}


def unknown_variance_decision(rho_lo: float, rho_hi: float, eta_rho: float,
                              certification_status: str, *,
                              rho_certifiable: bool = True) -> dict:
    """Decide on the interval; refuse when it straddles the threshold or is uncertified."""
    if certification_status not in _CERTIFIED:
        return {"decision": DECISION_UNRESOLVED,
                "reason": f"search status is {certification_status}, not certified; an "
                          "uncertified statistic cannot support a certified decision"}
    if not rho_certifiable:
        return {"decision": DECISION_UNRESOLVED,
                "reason": "the rho interval is not certifiable (inconsistent or "
                          "unbounded norm); refusing to decide"}
    if math.isnan(rho_lo) or math.isnan(rho_hi):
        return {"decision": DECISION_UNRESOLVED, "reason": "rho interval contains NaN"}
    if rho_lo > eta_rho:
        return {"decision": DECISION_H1, "reason": "rho_lo > eta_rho"}
    if rho_hi <= eta_rho:
        return {"decision": DECISION_H0, "reason": "rho_hi <= eta_rho"}
    return {"decision": DECISION_UNRESOLVED,
            "reason": f"rho interval [{rho_lo}, {rho_hi}] straddles eta_rho={eta_rho}"}


@dataclass
class GLRTResult:
    """Everything the detection interface reports, including what it could not prove."""

    T: float
    T_exact: str
    y_norm2: float
    y_norm2_lo: float
    y_norm2_hi: float
    rho: float
    rho_lo: float
    rho_hi: float
    rho_certifiable: bool
    k_hat: int
    symbols_raw: np.ndarray
    symbols_gauge_aligned: np.ndarray
    gauge_rotation: complex
    gain: complex
    gain_gauged: complex
    certification_status: str
    certification_reason: str
    safety_level: str
    n_windows_scored: int
    n_windows_exact_solved: int
    n_windows_valid_pruned: int
    n_inner_uncertified: int
    tied_ks: tuple
    known_variance: Optional[dict] = None
    unknown_variance: Optional[dict] = None
    degenerate_flags: tuple = ()
    environment_certifiable: bool = True
    timings_s: dict = field(default_factory=dict)
    receiver_model: str = "samplewise_S_is_I_M_B_equals_M"
    inner_route_policy: dict = field(default_factory=dict)
    input_dtypes: dict = field(default_factory=dict)

    def decide(self, *, sigma2: Optional[float] = None, eta: Optional[float] = None,
               eta_rho: Optional[float] = None) -> "GLRTResult":
        t_exact = Fraction(self.T_exact)
        if sigma2 is not None and eta is not None:
            if self.certification_status not in _CERTIFIED:
                self.known_variance = {
                    "decision": DECISION_UNRESOLVED,
                    "reason": f"search status is {self.certification_status}"}
            else:
                self.known_variance = known_variance_decision(t_exact, sigma2, eta)
        if eta_rho is not None:
            self.unknown_variance = unknown_variance_decision(
                self.rho_lo, self.rho_hi, eta_rho, self.certification_status,
                rho_certifiable=self.rho_certifiable)
        return self


def glrt_detect(y, x, *, contract: Optional[R141Contract] = None,
                allow_exact_sweep: bool = True, max_exact_B: int = 8,
                allow_exact_enumeration: bool = False,
                sweep_impl: str = PRODUCTION_DEFAULT_SWEEP,
                sweep_counters: Optional[dict] = None) -> GLRTResult:
    """Exact GLRT statistic and joint estimates, samplewise, dtype-checked.

    Calls R1.4.1's certified solver (which wraps R1.4 -> R1.3 -> R1.2's rational sweep).
    No new phase sweep or B1 is implemented.  The receiver segmentation is built from
    ``M = len(x)`` alone, so the generator's true boundaries cannot leak in.

    ``allow_exact_enumeration`` defaults to False for the measured cost reason recorded in
    Stage 4A (4^B enumeration is 3028x slower than the exact rational sweep at B=8 with an
    identical statistic).  Disabling the sweep instead still yields UNRESOLVED.
    """
    y_arr, y_info = validate_input_dtype(y, "y")
    x_arr, x_info = validate_input_dtype(x, "x")
    if sweep_impl not in VALID_SWEEP_IMPLS:
        raise ValueError(f"illegal sweep_impl {sweep_impl!r}; choose from {VALID_SWEEP_IMPLS}. "
                         "Refusing to silently fall back.")
    if x_arr.size == 0:
        raise ValueError("empty reference")
    if y_arr.size < x_arr.size:
        raise ValueError("record shorter than the reference pulse")
    # widening happens only AFTER the original dtype has been validated and recorded
    y_c = np.ascontiguousarray(y_arr, dtype=np.complex128).ravel()
    x_c = np.ascontiguousarray(x_arr, dtype=np.complex128).ravel()

    c = assert_certifiable(contract)
    seg = receiver_segmentation(x_c.size)
    r = certified_bnb_r1_4_1(y_c, x_c, seg, GainModel.COMPLEX,
                             allow_exact_enumeration=allow_exact_enumeration,
                             allow_exact_sweep=allow_exact_sweep,
                             max_exact_B=max_exact_B,
                             sweep_impl=sweep_impl, sweep_counters=sweep_counters,
                             contract=c)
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
        rho_certifiable=bool(rho["certifiable"]),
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
                            "max_exact_B": int(max_exact_B), "B": int(x_c.size),
                            "sweep_impl_requested": sweep_impl,
                            "sweep_impl_used": r.sweep_impl,
                            "sweep_counters": dict(r.sweep_counters)},
        input_dtypes={"y": y_info, "x": x_info},
    )