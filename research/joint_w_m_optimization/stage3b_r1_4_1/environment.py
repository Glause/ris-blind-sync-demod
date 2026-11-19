"""Stage 3B-R1.4.1: platform, subtract/divide and tie-direction gates.

See the package docstring for why each gap matters.  Every expectation in this module is
derived from an **independent exact-rational rounding oracle** (:func:`_round_exact`) that
uses only ``Fraction`` comparisons, ``math.nextafter`` and the stored significand parity.
It never asks NumPy what the answer should be, so the probes cannot validate themselves.

The oracle is also used to *prove the probe set discriminates*: each of the four wrong
IEEE-754 modes is simulated exactly and must disagree with at least one probe.  Without
that step, "all probes passed" would not distinguish a correct environment from a probe
set that every mode satisfies.
"""
from __future__ import annotations

import math
import platform
import struct
import sys
from dataclasses import dataclass, field
from fractions import Fraction
from typing import Optional

import numpy as np

from ..stage3b_r1_4 import environment as r14env
from ..stage3b_r1_4.environment import EnvironmentError

__all__ = [
    "R141Contract",
    "SUPPORTED_MACHINES",
    "SUPPORTED_NUMPY_MAJOR",
    "SUPPORTED_PYTHON",
    "SUPPORTED_SYSTEMS",
    "assert_certifiable",
    "check_fraction_tie_directions",
    "check_platform",
    "check_subtract_divide_rounding",
    "run_environment_contract",
]

# ----------------------------------------------------------------------
# the verified platform set -- deliberately NOT widened
# ----------------------------------------------------------------------
#: x86-64.  SSE2 is architecturally mandatory here, which is the second half of the
#: ``np.sqrt`` guarantee (IEEE-754 clause 5.4.1 is the first).  ARM64, POWER, RISC-V and
#: 32-bit x86 are **not** in this set: a few numeric probes passing there is not evidence
#: that every sqrt and every outward path satisfies the assumption, so they are refused.
SUPPORTED_MACHINES = frozenset({"AMD64", "x86_64"})
#: Only Windows has actually been verified end to end.  x86-64 Linux/macOS are plausible
#: but unverified, and "plausible" is not a certification basis, so they are refused too.
SUPPORTED_SYSTEMS = frozenset({"Windows"})
SUPPORTED_PYTHON = ((3, 12), (3, 13))
SUPPORTED_NUMPY_MAJOR = (2,)

ETA = 2.0 ** -1074
_WRONG_MODES = ("toward_pos_inf", "toward_neg_inf", "toward_zero", "nearest_ties_away")


# ----------------------------------------------------------------------
# independent exact rounding oracle
# ----------------------------------------------------------------------
def _sig_is_even(f: float) -> bool:
    """Parity of the stored significand's last bit (works for subnormals and zeros)."""
    return (struct.unpack(">Q", struct.pack(">d", float(f)))[0] & 1) == 0


def _bits(f: float) -> int:
    return struct.unpack(">Q", struct.pack(">d", float(f)))[0]


def _same_float(a: float, b: float) -> bool:
    """Bit-exact equality, so ``-0.0`` is not silently accepted for ``+0.0``."""
    return _bits(a) == _bits(b)


def _bracket(q: Fraction) -> tuple:
    """``(lo, hi)``: the adjacent floats with ``lo <= q <= hi``, found by exact comparison.

    ``float(q)`` is used only as a *starting point*; its rounding direction is never
    assumed.  The walks below correct it using exact ``Fraction`` comparisons and
    ``math.nextafter``, so the result does not depend on the machine's rounding mode.
    """
    if q == 0:
        return 0.0, 0.0
    f = float(q)
    if not math.isfinite(f):
        raise ValueError("exact value outside the finite binary64 range")
    lo = f
    while Fraction(lo) > q:
        lo = math.nextafter(lo, -math.inf)
    hi = f
    while Fraction(hi) < q:
        hi = math.nextafter(hi, math.inf)
    while Fraction(math.nextafter(lo, math.inf)) <= q:
        lo = math.nextafter(lo, math.inf)
    while Fraction(math.nextafter(hi, -math.inf)) >= q:
        hi = math.nextafter(hi, -math.inf)
    # Signed zero: the walk can land on -0.0 as the lower neighbour of a POSITIVE q (and
    # on +0.0 as the upper neighbour of a negative q).  Fraction cannot tell them apart,
    # but IEEE-754 rounding keeps the sign of the exact result, so the bracket must use
    # the zero with the matching sign or the tie rule would return -0.0 for +2^-1075.
    if lo == 0.0 and q > 0:
        lo = 0.0
    if hi == 0.0 and q < 0:
        hi = -0.0
    return lo, hi


def _round_exact(q: Fraction, mode: str) -> float:
    """Round the exact rational ``q`` under ``mode``, independently of NumPy."""
    lo, hi = _bracket(q)
    if _same_float(lo, hi):
        return lo
    if mode == "toward_pos_inf":
        return hi
    if mode == "toward_neg_inf":
        return lo
    if mode == "toward_zero":
        return hi if q < 0 else lo
    d_lo, d_hi = q - Fraction(lo), Fraction(hi) - q
    if d_lo < d_hi:
        return lo
    if d_hi < d_lo:
        return hi
    if mode == "nearest_ties_away":
        return hi if abs(Fraction(hi)) > abs(Fraction(lo)) else lo
    if mode == "nearest_ties_even":
        return lo if _sig_is_even(lo) else hi
    raise ValueError(f"unknown rounding mode {mode!r}")


# ----------------------------------------------------------------------
# 2.1  platform gate
# ----------------------------------------------------------------------
def check_platform() -> dict:
    """Refuse certification on any platform outside the verified set.

    This is a *refusal condition*, not a recorded observation.  R1.4 recorded
    ``platform.machine()`` but never let it make ``certifiable`` false, so an ARM64 box
    whose probes happened to pass would have been certified on the strength of samples.
    """
    machine = platform.machine()
    system = platform.system()
    impl = platform.python_implementation()
    ver = tuple(sys.version_info[:2])
    np_major = int(np.__version__.split(".")[0])
    checks = {
        "machine_supported": machine in SUPPORTED_MACHINES,
        "system_supported": system in SUPPORTED_SYSTEMS,
        "python_implementation_supported": impl == "CPython",
        "python_version_supported": ver in SUPPORTED_PYTHON,
        "numpy_major_supported": np_major in SUPPORTED_NUMPY_MAJOR,
    }
    out = {
        "machine": machine, "system": system, "platform": platform.platform(),
        "python_implementation": impl, "python_version": list(ver),
        "numpy": np.__version__,
        "supported_machines": sorted(SUPPORTED_MACHINES),
        "supported_systems": sorted(SUPPORTED_SYSTEMS),
        "supported_python_versions": [list(v) for v in SUPPORTED_PYTHON],
        "supported_numpy_major": list(SUPPORTED_NUMPY_MAJOR),
        "checks": checks,
        "sqrt_basis": (
            "IEEE-754 clause 5.4.1 requires correctly rounded sqrt; on x86-64 SSE2 is "
            "architecturally mandatory and sqrtsd implements it. Both halves hold only "
            "on the verified machine set. Numeric probes passing elsewhere are samples, "
            "not a proof for all inputs, so other architectures are refused."),
        "all_supported": all(checks.values()),
    }
    if not out["all_supported"]:
        bad = [k for k, v in checks.items() if not v]
        raise EnvironmentError(
            f"platform is outside the verified set, so certification is refused: {bad}. "
            f"Got machine={machine!r} system={system!r} {impl} {ver} numpy {np.__version__}; "
            f"verified machines={sorted(SUPPORTED_MACHINES)}, "
            f"systems={sorted(SUPPORTED_SYSTEMS)}. Passing numeric probes on an "
            "unverified architecture is not evidence that every np.sqrt and every "
            "outward path satisfies the assumption; support is deliberately not widened.")
    return out


# ----------------------------------------------------------------------
# 2.2  subtract / divide probes
# ----------------------------------------------------------------------
def _subtract_divide_cases() -> list:
    """``(name, op, a, b)`` with ``a, b`` binary64 inputs.

    Subtraction midpoints are placed so that BOTH tie directions occur: at
    ``1 - 2^-54`` the even neighbour is the upper one, while at
    ``(1 + 2^-52) - 2^-53 = 1 + 2^-53`` the even neighbour is the *lower* one.  Only the
    second kind separates ties-to-even from ties-to-away for positive operands, because
    ties-to-away always picks the larger magnitude.

    Division has no exact midpoint in the normal range (see the package docstring), so
    the normal-range cases are near-midpoint and the exact midpoints are subnormal.
    """
    tiny = ETA
    below_one = math.nextafter(1.0, 0.0)          # 1 - 2^-53
    cases = [
        # --- subtraction: exact midpoints, both parities, both signs ---
        ("sub_pos_midpoint_upper_even", "subtract", 1.0, 2.0 ** -54),
        ("sub_neg_midpoint_upper_even", "subtract", -1.0, -(2.0 ** -54)),
        ("sub_pos_midpoint_lower_even", "subtract", 1.0 + 2.0 ** -52, 2.0 ** -53),
        ("sub_neg_midpoint_lower_even", "subtract", -(1.0 + 2.0 ** -52), -(2.0 ** -53)),
        ("sub_pos_midpoint_odd_up", "subtract", below_one, 2.0 ** -54),
        ("sub_neg_midpoint_odd_up", "subtract", -below_one, -(2.0 ** -54)),
        # --- subtraction: strictly off the midpoint ---
        ("sub_pos_below_midpoint", "subtract", 1.0, 2.0 ** -54 + 2.0 ** -60),
        ("sub_pos_above_midpoint", "subtract", 1.0, 2.0 ** -54 - 2.0 ** -60),
        ("sub_neg_below_midpoint", "subtract", -1.0, -(2.0 ** -54 + 2.0 ** -60)),
        ("sub_neg_above_midpoint", "subtract", -1.0, -(2.0 ** -54 - 2.0 ** -60)),
        # --- subtraction in the subnormal range (exact, no rounding) ---
        ("sub_subnormal_exact", "subtract", 3 * tiny, tiny),
        ("sub_subnormal_to_zero", "subtract", tiny, tiny),
        # --- division: near-midpoint in the normal range ---
        ("div_pos_near_midpoint_above", "divide", 1.0, below_one),
        ("div_neg_near_midpoint_above", "divide", -1.0, below_one),
        ("div_pos_reciprocal_above_one", "divide", 1.0, 1.0 + 2.0 ** -52),
        ("div_neg_reciprocal_above_one", "divide", -1.0, 1.0 + 2.0 ** -52),
        ("div_pos_one_third", "divide", 1.0, 3.0),
        ("div_neg_one_third", "divide", -1.0, 3.0),
        ("div_pos_two_thirds", "divide", 2.0, 3.0),
        ("div_neg_two_thirds", "divide", -2.0, 3.0),
        ("div_exact_power_of_two", "divide", 1.0, 2.0),
        # --- division: EXACT midpoints, only possible where spacing is clamped ---
        ("div_subnormal_midpoint_ties_up", "divide", 3 * tiny, 2.0),
        ("div_subnormal_midpoint_ties_to_zero", "divide", tiny, 2.0),
        ("div_subnormal_neg_midpoint_ties_up", "divide", -3 * tiny, 2.0),
        ("div_subnormal_neg_midpoint_ties_to_zero", "divide", -tiny, 2.0),
    ]
    return cases


def check_subtract_divide_rounding() -> dict:
    """Probe ``np.subtract`` and ``np.divide`` on arrays, both signs, at/around midpoints.

    Expectations come from :func:`_round_exact` on the exact rational ``a-b`` or ``a/b``.
    The discrimination table is computed here and returned, so the claim "these probes
    separate nearest-even from every directed mode" is measured rather than asserted.
    """
    probes = []
    n_failed = 0
    for name, op, a, b in _subtract_divide_cases():
        fa, fb = Fraction(a), Fraction(b)
        q = fa - fb if op == "subtract" else fa / fb
        expected = _round_exact(q, "nearest_ties_even")
        arr_a = np.array([a], dtype=np.float64)
        arr_b = np.array([b], dtype=np.float64)
        ufunc = np.subtract if op == "subtract" else np.divide
        with np.errstate(under="ignore", over="ignore", divide="ignore", invalid="ignore"):
            got_arr = float(ufunc(arr_a, arr_b)[0])
        got_scalar = (a - b) if op == "subtract" else (a / b)
        ok = _same_float(got_arr, expected) and _same_float(got_scalar, expected)
        n_failed += (not ok)
        probes.append({
            "name": name, "op": op, "a": a, "b": b,
            "exact_rational": str(q), "expected": expected,
            "expected_bits": _bits(expected),
            "numpy_array": got_arr, "numpy_array_bits": _bits(got_arr),
            "python_scalar": got_scalar, "ok": bool(ok),
            "is_exact_midpoint": _bracket(q)[0] != _bracket(q)[1]
                                 and (q - Fraction(_bracket(q)[0])) == (Fraction(_bracket(q)[1]) - q),
        })

    # discrimination: every wrong mode must be caught by at least one probe
    discrimination = {}
    for mode in _WRONG_MODES + ("nearest_ties_even",):
        caught = []
        for (name, op, a, b), p in zip(_subtract_divide_cases(), probes):
            fa, fb = Fraction(a), Fraction(b)
            q = fa - fb if op == "subtract" else fa / fb
            if not _same_float(_round_exact(q, mode), p["expected"]):
                caught.append(name)
        discrimination[mode] = caught

    out = {
        "probes": probes, "n_probes": len(probes), "n_failed": int(n_failed),
        "tested_on_numpy_arrays": True, "tested_both_signs": True,
        "tested_ops": ["subtract", "divide"],
        "discrimination": discrimination,
        "n_discriminated_wrong_modes": sum(1 for m in _WRONG_MODES if discrimination[m]),
        "positive_control_disagreements": len(discrimination["nearest_ties_even"]),
        "expectations_derived_from": "independent exact Fraction oracle, not NumPy",
        "signed_zero_compared_bitwise": True,
        "normal_range_division_has_no_exact_midpoint": (
            "a/b = m with m a midpoint would need a 54-bit significand in a, which is not "
            "representable; exact division midpoints exist only in the subnormal range"),
    }
    if n_failed:
        raise EnvironmentError(
            f"np.subtract/np.divide are NOT round-to-nearest/ties-to-even: "
            f"{n_failed} probe(s) failed: {[p['name'] for p in probes if not p['ok']]}. "
            "R1.3's outward bounds use subtraction and division, so certification is refused.")
    if out["n_discriminated_wrong_modes"] != len(_WRONG_MODES):
        raise EnvironmentError(
            "the subtract/divide probe set does not discriminate every wrong rounding "
            f"mode: { {m: discrimination[m] for m in _WRONG_MODES} }. A probe set that "
            "some wrong mode satisfies cannot gate that mode; certification is refused.")
    if out["positive_control_disagreements"]:
        raise EnvironmentError(
            "the exact oracle disagrees with the recorded expectations under "
            "nearest-ties-even, so the probe expectations themselves are wrong: "
            f"{discrimination['nearest_ties_even']}")
    return out


# ----------------------------------------------------------------------
# 2.3  Fraction tie DIRECTIONS (nearest-ness alone cannot pin these)
# ----------------------------------------------------------------------
def _tie_direction_cases() -> list:
    """``(name, q, expected_float)`` at even/odd significand midpoints, both signs.

    For a normal ``base = 2^e`` the stored significand is ``2^52`` (EVEN), so ``base+ulp``
    is ODD and ``base+2ulp`` is EVEN.  Hence ``base + ulp/2`` must round DOWN to ``base``
    and ``base + 3ulp/2`` must round UP to ``base + 2ulp``.  A distance-only test passes
    both under ties-to-away; asserting the direction does not.

    At the subnormal floor the spacing is clamped to ``2^-1074`` and the parity pattern
    reverses: ``1.5*floor`` has an ODD lower neighbour so it ties UP, while ``2.5*floor``
    has an EVEN lower neighbour so it ties DOWN.
    """
    cases = []
    for e in (-1022, -100, -53, -1, 0, 1, 52, 100, 1023):
        base = Fraction(2) ** e
        ulp = Fraction(2) ** max(e - 52, -1074)
        lower_even = base                       # significand 2^52, even
        upper_odd = base + ulp                  # significand 2^52+1, odd
        upper_even = base + 2 * ulp             # significand 2^52+2, even
        cases.append((f"pos_even_sig_midpoint_e{e}_down", base + ulp / 2, lower_even))
        cases.append((f"pos_odd_sig_midpoint_e{e}_up", base + 3 * ulp / 2, upper_even))
        cases.append((f"neg_even_sig_midpoint_e{e}_down", -(base + ulp / 2), -lower_even))
        cases.append((f"neg_odd_sig_midpoint_e{e}_up", -(base + 3 * ulp / 2), -upper_even))
        # strictly off the midpoint, to separate nearest from directed rounding
        cases.append((f"pos_above_midpoint_e{e}", base + ulp / 2 + ulp / 2 ** 8, upper_odd))
        cases.append((f"pos_below_midpoint_e{e}", base + ulp / 2 - ulp / 2 ** 8, lower_even))
    floor = Fraction(1, 2) ** 1074
    cases += [
        ("subnormal_floor_1p5_ties_up", 3 * floor / 2, 2 * floor),
        ("subnormal_floor_2p5_ties_down", 5 * floor / 2, 2 * floor),
        ("subnormal_floor_neg_1p5_ties_up", -3 * floor / 2, -2 * floor),
        ("subnormal_floor_neg_2p5_ties_down", -5 * floor / 2, -2 * floor),
        ("subnormal_half_floor_ties_to_zero", floor / 2, Fraction(0)),
        ("subnormal_neg_half_floor_ties_to_zero", -floor / 2, Fraction(0)),
        # Across the subnormal/normal boundary the spacing is continuous (both sides are
        # 2^-1074 apart).  The largest subnormal has significand 2^52-1 (ODD) and the
        # smallest normal has 2^52 (EVEN), so their midpoint ties UP to the smallest normal.
        ("smallest_normal_boundary_ties_up", Fraction(2) ** -1022 - floor / 2,
         Fraction(2) ** -1022),
    ]
    return cases


def check_fraction_tie_directions() -> dict:
    """Gate ``float(Fraction)`` on the tie DIRECTION, not merely on nearest-ness.

    R1.4's check asked "is no adjacent float strictly closer?", which is satisfied by
    ties-to-away as well as ties-to-even because both neighbours are equidistant at a
    midpoint.  This asserts the exact expected neighbour instead, so a ties-to-away
    conversion is refused.
    """
    cases = _tie_direction_cases()
    details = []
    n_bad = 0
    n_away_would_differ = 0
    for name, q, expected in cases:
        got = float(q)
        ok = Fraction(got) == expected
        n_bad += (not ok)
        away = _round_exact(q, "nearest_ties_away")
        differs_from_away = Fraction(away) != expected
        n_away_would_differ += differs_from_away
        details.append({
            "name": name, "expected": float(expected), "got": got, "ok": bool(ok),
            "ties_to_away_would_give": away,
            "discriminates_ties_to_away": bool(differs_from_away),
        })
    impl = platform.python_implementation()
    ver = tuple(sys.version_info[:2])
    out = {
        "n_cases": len(cases), "n_wrong_direction": int(n_bad),
        "n_cases_that_discriminate_ties_to_away": int(n_away_would_differ),
        "python_implementation": impl, "python_version": list(ver),
        "covers_positive_and_negative": True,
        "covers_normal_and_subnormal_boundary": True,
        "covers_even_and_odd_significand_midpoints": True,
        "basis": (
            "At an exact midpoint both neighbours are equidistant, so a nearest-ness "
            "test cannot separate ties-to-even from ties-to-away. These cases assert the "
            "exact expected neighbour, derived from significand parity, for both signs "
            "and at the subnormal boundary where the parity pattern reverses."),
        "details": details,
    }
    if n_bad:
        raise EnvironmentError(
            f"float(Fraction) tie DIRECTION gate failed on {n_bad} case(s): "
            f"{[d['name'] for d in details if not d['ok']]}. Nearest-ness alone would "
            "not have caught this; float_down/float_up/gamma_up are unsound here, so "
            "certification is refused.")
    if n_away_would_differ == 0:
        raise EnvironmentError(
            "the tie-direction case set does not discriminate ties-to-away from "
            "ties-to-even, so it cannot gate the tie rule; certification is refused.")
    if impl != "CPython" or ver not in SUPPORTED_PYTHON:
        raise EnvironmentError(
            f"float(Fraction) tie directions verified only for CPython "
            f"{SUPPORTED_PYTHON}; got {impl} {ver}. Certification is refused.")
    return out


# ----------------------------------------------------------------------
# the combined contract
# ----------------------------------------------------------------------
@dataclass
class R141Contract:
    """R1.4's contract plus the three new gates.  Carried into each detection result."""

    r14: object = None
    platform_gate: dict = field(default_factory=dict)
    subtract_divide: dict = field(default_factory=dict)
    fraction_ties: dict = field(default_factory=dict)
    certifiable: bool = False
    failures: tuple = ()

    def as_dict(self) -> dict:
        return {
            "r1_4": self.r14.as_dict() if self.r14 is not None else None,
            "platform_gate": self.platform_gate,
            "subtract_divide": self.subtract_divide,
            "fraction_tie_directions": self.fraction_ties,
            "certifiable": self.certifiable,
            "failures": list(self.failures),
        }


def run_environment_contract(*, strict: bool = True) -> R141Contract:
    """Run R1.4's contract unchanged, then the three R1.4.1 gates.

    ``strict=False`` records failures instead of raising, so an audit can report what an
    unsupported platform got wrong.  The detection path always uses ``strict=True``.
    """
    c = R141Contract()
    failures = []
    try:
        c.r14 = r14env.run_environment_contract(strict=False)
        if not c.r14.certifiable:
            failures.extend(f"r1_4.{f}" for f in c.r14.failures)
    except Exception as exc:
        failures.append(f"r1_4: {type(exc).__name__}: {exc}")
    for name, fn in (("platform_gate", check_platform),
                     ("subtract_divide", check_subtract_divide_rounding),
                     ("fraction_ties", check_fraction_tie_directions)):
        try:
            setattr(c, name, fn())
        except Exception as exc:
            setattr(c, name, {"error": f"{type(exc).__name__}: {exc}"})
            failures.append(f"{name}: {exc}")
    c.failures = tuple(failures)
    c.certifiable = not failures
    if strict and failures:
        raise EnvironmentError(
            "the R1.4.1 numerical environment contract is not satisfied, so certification "
            "is refused: " + "; ".join(failures))
    return c


def assert_certifiable(contract: Optional[R141Contract] = None) -> R141Contract:
    """Return a satisfied contract, running it if not supplied.  Raises otherwise."""
    c = contract if contract is not None else run_environment_contract(strict=True)
    if not c.certifiable:
        raise EnvironmentError("certification refused: " + "; ".join(c.failures))
    return c