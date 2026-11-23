"""Stage 3B-R1.4: a safe wrapper over R1.3, plus the two field-level corrections.

R1.3 is not modified.  This module wraps it, adds the environment gate R1.3 lacked, and
corrects two things that are wrong in R1.3's *reported fields* rather than in its search.

Correction 1 -- ``explained_abs_err`` must be an upper bound (task book 2.4)
---------------------------------------------------------------------------
R1.3 computed

    explained_err = abs(Fraction(j_float) - j_star_exact)      # exact rational
    "explained_abs_err": float(explained_err)                  # nearest rounding

``float()`` rounds to nearest, so the reported value can be **below** the exact error it
claims to bound.  A field named ``_abs_err`` and documented as an error bound must be an
upper bound; a nearest-rounded value is not one.  Fixed here by converting with
``float_up``.  The difference is at most one ulp of the error, but the *direction* is the
whole claim, and R1.3's own audit standard forbids getting it wrong.

Correction 2 -- ``float_down_sat`` documentation (task book 2.5)
---------------------------------------------------------------
R1.3's docstring says that an exact ``J*`` exceeding the largest finite binary64 is
saturated to ``+inf``.  Measured, that is imprecise.  With ``F = Fraction(DBL_MAX)`` and
``ulp = 2^971`` (the spacing at the top of the range):

    q = F + ulp/4   -> float(q) = DBL_MAX (finite!), float_down_sat = DBL_MAX
    q = F + ulp/2   -> float(q) raises OverflowError, float_down_sat = +inf

So the switch happens at the **overflow threshold** ``DBL_MAX + ulp/2``, not at
``DBL_MAX``.  In the interval ``(DBL_MAX, DBL_MAX + ulp/2)`` the correctly rounded
conversion is still ``DBL_MAX``, which is a *legal lower bound* on ``q`` -- so the
algorithm is correct and unchanged.  Only the mathematical description was wrong.
:func:`describe_saturation` records the accurate three-regime statement, and the test
suite pins all three regimes so the description cannot drift from the behaviour again.

The wrapper also refuses to certify when the environment contract fails, which R1.3
could not do because it never checked the rounding mode or gated ``float(Fraction)``.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from fractions import Fraction
from typing import Optional

import numpy as np

from ..stage3b_r1_3.certified_bnb import (
    CERTIFIED_TIED_MIN_K,
    CERTIFIED_UNIQUE,
    UNRESOLVED,
    CertificationError,
    R13Result,
    certified_bnb_r1_3,
)
from ..stage3b_r1_3.interval_sum import float_up, float_up_sat
from .environment import (
    EnvironmentContract,
    EnvironmentError,
    assert_certifiable,
    run_environment_contract,
)

__all__ = [
    "CERTIFIED_TIED_MIN_K",
    "CERTIFIED_UNIQUE",
    "UNRESOLVED",
    "CertificationError",
    "R14Result",
    "certified_bnb_r1_4",
    "describe_saturation",
    "explained_abs_err_upper",
]


def explained_abs_err_upper(j_star_exact: Fraction, j_float: float) -> float:
    """``|float(J*) - J*|`` converted **upward**, so it really is an upper bound.

    R1.3 used ``float(explained_err)``, which rounds to nearest and can therefore land
    below the exact error.  When ``J*`` itself is unrepresentable the bound is ``+inf``:
    no finite error bound exists for a value that has no finite float image.
    """
    if not math.isfinite(j_float):
        return math.inf
    exact = abs(Fraction(j_float) - j_star_exact)
    return float_up(exact)


def describe_saturation() -> dict:
    """The accurate three-regime description of ``float_down_sat`` above ``DBL_MAX``.

    Returned as data so the report and the test suite quote the same statement, and so
    the description is checked against the behaviour rather than asserted in prose.
    """
    from ..stage3b_r1_3.interval_sum import float_down_sat

    dbl_max = float(np.finfo(np.float64).max)
    F = Fraction(dbl_max)
    ulp = Fraction(2) ** 971                 # spacing of binary64 at the top of range
    cases = []
    for name, q in (("at_dbl_max", F),
                    ("above_dbl_max_below_overflow_threshold", F + ulp / 4),
                    ("at_overflow_threshold", F + ulp / 2),
                    ("above_overflow_threshold", F + ulp)):
        sat = float_down_sat(q)
        try:
            raw = float(q)
            conversion = "finite" if math.isfinite(raw) else "infinite"
        except OverflowError:
            conversion = "OverflowError"
        legal = (math.isinf(sat) and sat > 0) or (Fraction(sat) <= q)
        cases.append({"regime": name, "float_conversion": conversion,
                      "float_down_sat": sat, "is_plus_inf": math.isinf(sat),
                      "is_legal_lower_bound": bool(legal)})
    return {
        "dbl_max": dbl_max,
        "ulp_at_top": float(ulp),
        "overflow_threshold": "DBL_MAX + ulp/2",
        "statement": (
            "float_down_sat returns +inf only when float(q) raises OverflowError, which "
            "happens at q >= DBL_MAX + ulp/2. For DBL_MAX < q < DBL_MAX + ulp/2 the "
            "correctly rounded conversion is still DBL_MAX, and float_down_sat returns "
            "DBL_MAX -- a legal lower bound on q, not +inf. R1.3's docstring said "
            "'exceeds the largest finite binary64 -> +inf', which is imprecise in that "
            "interval. The algorithm is unchanged because both outcomes are legal lower "
            "bounds; only the description was wrong."),
        "regimes": cases,
    }


@dataclass(frozen=True)
class R14Result:
    """R1.3's result, with the corrected error field and the environment contract."""

    #: The underlying R1.3 record, unmodified.  Kept so a reader can compare fields.
    r13: R13Result
    #: Corrected: an actual upper bound on |float(J*) - J*|, rounded upward.
    explained_abs_err: float
    #: What R1.3 reported, kept for the audit trail so the correction is visible.
    explained_abs_err_r13: float
    #: True when the correction changed the value (it can differ by one ulp).
    explained_abs_err_corrected: bool
    environment: dict
    saturation_description: dict

    # -- convenience passthroughs, so callers need not reach into .r13 --
    @property
    def k(self) -> int:
        return self.r13.k

    @property
    def symbols(self):
        return self.r13.symbols

    @property
    def status(self) -> str:
        return self.r13.status

    @property
    def safety_level(self) -> str:
        return self.r13.safety_level

    @property
    def explained_exact(self) -> str:
        return self.r13.explained_exact

    @property
    def gain(self):
        return self.r13.gain

    @property
    def gain_gauged(self):
        return self.r13.gain_gauged

    @property
    def solved_windows(self):
        return self.r13.solved_windows

    @property
    def timings_s(self) -> dict:
        return self.r13.timings_s

    @property
    def tied_ks(self):
        return self.r13.tied_ks

    @property
    def residual_lo(self) -> float:
        return self.r13.residual_lo

    @property
    def residual_hi(self) -> float:
        return self.r13.residual_hi


def certified_bnb_r1_4(y, x, seg, gain_model, *,
                       allow_exact_enumeration: bool = True,
                       max_exact_B: int = 8,
                       allow_exact_sweep: bool = True,
                       sweep_impl: str = "reference",
                       sweep_counters: Optional[dict] = None,
                       contract: Optional[EnvironmentContract] = None) -> R14Result:
    """R1.3's certified search, gated by the full environment contract.

    The contract is run once per call unless a pre-computed one is supplied (the
    detection path computes it once per batch and passes it in, since the probes are
    deterministic and cost ~10 ms).

    Raises :class:`EnvironmentError` if the machine does not satisfy the assumptions,
    and :class:`CertificationError` if the input does.  Neither is downgraded to a
    result labelled certified.
    """
    c = assert_certifiable(contract)
    r13 = certified_bnb_r1_3(y, x, seg, gain_model,
                             allow_exact_enumeration=allow_exact_enumeration,
                             max_exact_B=max_exact_B,
                             allow_exact_sweep=allow_exact_sweep,
                             sweep_impl=sweep_impl, sweep_counters=sweep_counters)
    j_exact = Fraction(r13.explained_exact)
    corrected = explained_abs_err_upper(j_exact, r13.explained)
    return R14Result(
        r13=r13,
        explained_abs_err=corrected,
        explained_abs_err_r13=r13.explained_abs_err,
        explained_abs_err_corrected=(corrected != r13.explained_abs_err),
        environment=c.as_dict(),
        saturation_description=describe_saturation(),
    )
