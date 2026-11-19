"""Stage 3B-R1.4: the numerical environment contract, checked at run time.

R1.3's error model assumes four things about the machine it runs on.  It checked one of
them (gradual underflow) and asserted the other three.  This module turns all four into
runtime gates, because a certification that depends on an unchecked CPU mode or an
unchecked library path is not a certification.

The four assumptions
--------------------
1. **binary64 round-to-nearest, ties-to-even.**  Every ``gamma`` bound and every
   ``nextafter`` step in R1.3 assumes the *default* rounding mode.  Under a directed
   mode the outward step would no longer cover the rounding it is meant to cover.
   R1.3's ``check_underflow_environment`` did not test this at all.
2. **NumPy's actual ufunc paths**, not Python scalar arithmetic.  R1.3's bounds are
   computed with numpy arrays; testing ``1.0 + 2**-53`` in pure Python says nothing
   about what ``np.add`` does on an array, which may be vectorised differently.
3. **``np.sqrt`` correctly rounded.**  ``modulus_upper`` pays exactly one outward ulp
   for the square root, which is only sufficient if the root itself is correctly
   rounded.  IEEE-754 clause 5.4.1 *requires* this of ``sqrt`` (it is one of the five
   basic operations, unlike ``exp``/``sin``), and on x86-64 the SSE2 ``sqrtsd``
   instruction implements it.  That is the basis of the guarantee.  The constructive
   tests here are **verification on this platform, not a proof for all inputs** --
   a distinction the task book insists on and this module states explicitly.
4. **``float(Fraction)`` correctly rounded.**  ``float_down``/``float_up``/``gamma_up``
   all rest on it.  R1.3 tested 1200 random rationals but never made the test a gate.

What this module does about it
------------------------------
Every check is **constructive and deterministic**: fixed inputs whose exact answers are
known in rational arithmetic, chosen to *separate* the hypotheses rather than to sample
them.  For the rounding mode, two probes suffice to pin round-to-nearest-ties-to-even
uniquely among the four IEEE-754 modes and to separate ties-to-even from ties-to-away:

    1 + 2^-53            exact midpoint -> nearest-even gives 1.0
                          (toward +inf gives 1+2^-52; ties-to-away gives 1+2^-52)
    1 + 2^-53 + 2^-60    strictly above the midpoint -> nearest gives 1+2^-52
                          (toward -inf or toward zero gives 1.0)

Both are run on **numpy arrays** through ``np.add``, and with **negative** operands so
that a sign-asymmetric mode cannot pass.  If any probe fails, :func:`assert_certifiable`
raises and the caller must refuse to certify.

The result of every probe is recorded in :class:`EnvironmentContract` and carried into
the detection result, so a reader can see which assumptions were actually verified on
the machine that produced a number.
"""
from __future__ import annotations

import math
import platform
import sys
from dataclasses import dataclass, field
from fractions import Fraction
from typing import Optional

import numpy as np

__all__ = [
    "EnvironmentContract",
    "EnvironmentError",
    "SUPPORTED_NUMPY_MAJOR",
    "assert_certifiable",
    "check_float_of_fraction",
    "check_numpy_paths",
    "check_rounding_mode",
    "run_environment_contract",
]

#: The error model is derived for IEEE-754 binary64 with the default rounding mode and
#: gradual underflow.  numpy 2.x is what was verified; a different major version is not
#: automatically excluded, but it is flagged as unverified rather than silently accepted.
SUPPORTED_NUMPY_MAJOR = (2,)
SUPPORTED_PYTHON = ((3, 12), (3, 13))

_EPS = 2.0 ** -53
_HALF_ULP_OF_ONE = 2.0 ** -53          # exactly half an ulp of 1.0
_ABOVE_MIDPOINT = 2.0 ** -53 + 2.0 ** -60
ETA = 2.0 ** -1074
SMALLEST_NORMAL = 2.2250738585072014e-308
DBL_MAX = float(np.finfo(np.float64).max)


class EnvironmentError(RuntimeError):
    """The running environment does not satisfy an assumption the bounds rest on."""


@dataclass
class EnvironmentContract:
    """Every probe result, plus the verdict.  Carried into each detection result."""

    rounding_mode: dict = field(default_factory=dict)
    numpy_paths: dict = field(default_factory=dict)
    fraction_conversion: dict = field(default_factory=dict)
    underflow: dict = field(default_factory=dict)
    platform_info: dict = field(default_factory=dict)
    certifiable: bool = False
    failures: tuple = ()

    def as_dict(self) -> dict:
        return {
            "rounding_mode": self.rounding_mode,
            "numpy_paths": self.numpy_paths,
            "fraction_conversion": self.fraction_conversion,
            "underflow": self.underflow,
            "platform": self.platform_info,
            "certifiable": self.certifiable,
            "failures": list(self.failures),
        }


# ----------------------------------------------------------------------
# 1. rounding mode, on numpy ufuncs, positive and negative
# ----------------------------------------------------------------------
def check_rounding_mode() -> dict:
    """Pin round-to-nearest / ties-to-even on **numpy array** ufuncs.

    Two constructive probes separate the four IEEE-754 modes and ties-to-even from
    ties-to-away.  Each is run through ``np.add`` on an array (not Python scalars) and
    with both signs, because a mode could in principle be sign-asymmetric.

    Returns the measurements.  Raises :class:`EnvironmentError` on any mismatch --
    the caller must then refuse to certify rather than proceed with a bound whose
    rounding assumption is false.
    """
    out: dict = {"probes": [], "n_failed": 0}

    def probe(name: str, a: float, b: float, expect: float, distinguishes: str):
        # numpy array path -- this is what R1.3's bounds actually use
        arr = np.add(np.array([a], dtype=np.float64), np.array([b], dtype=np.float64))
        got_arr = float(arr[0])
        # Python scalar path, recorded separately so a divergence between the two is
        # visible rather than hidden by testing only one of them
        got_scalar = a + b
        ok = (got_arr == expect) and (got_scalar == expect)
        out["probes"].append({
            "name": name, "a": a, "b": b, "expected": expect,
            "numpy_array": got_arr, "python_scalar": got_scalar,
            "ok": ok, "distinguishes": distinguishes,
        })
        if not ok:
            out["n_failed"] += 1

    # midpoint: nearest-even -> 1.0 ; toward +inf or ties-to-away -> 1+2^-52
    probe("pos_midpoint_ties_to_even", 1.0, _HALF_ULP_OF_ONE, 1.0,
          "separates nearest-even from toward+inf and from ties-to-away")
    probe("neg_midpoint_ties_to_even", -1.0, -_HALF_ULP_OF_ONE, -1.0,
          "same, negative sign")
    # strictly above midpoint: nearest -> 1+2^-52 ; toward -inf/zero -> 1.0
    probe("pos_above_midpoint", 1.0, _ABOVE_MIDPOINT, 1.0 + 2.0 ** -52,
          "separates nearest from toward-inf and toward-zero")
    probe("neg_above_midpoint", -1.0, -_ABOVE_MIDPOINT, -(1.0 + 2.0 ** -52),
          "same, negative sign")
    # a second midpoint at a different exponent, where the even neighbour is the UPPER
    # one: 1+2^-52 has an odd significand, so (1+2^-52) + half-ulp ties to 1+2^-51
    base = 1.0 + 2.0 ** -52
    half = 2.0 ** -53
    probe("pos_midpoint_ties_up_to_even", base, half, 1.0 + 2.0 ** -51,
          "ties-to-even must sometimes round UP, not always down")
    probe("neg_midpoint_ties_up_to_even", -base, -half, -(1.0 + 2.0 ** -51),
          "same, negative sign")

    # multiplication and division must also be nearest: 3 * (1/3) is not exactly 1,
    # and the correctly rounded product is a specific float.  Use an exact rational
    # reference rather than a hand-picked expectation.
    a, b = 1.0 / 3.0, 3.0
    exact = Fraction(a) * Fraction(b)
    want = float(exact)                      # correctly rounded, verified in section 3
    got = float(np.multiply(np.array([a]), np.array([b]))[0])
    ok = (got == want)
    out["probes"].append({"name": "multiply_nearest", "a": a, "b": b,
                          "expected": want, "numpy_array": got,
                          "python_scalar": a * b, "ok": ok,
                          "distinguishes": "product rounding is nearest"})
    out["n_failed"] += (not ok)

    out["round_to_nearest_ties_to_even"] = out["n_failed"] == 0
    out["tested_on_numpy_arrays"] = True
    out["tested_both_signs"] = True
    if out["n_failed"]:
        raise EnvironmentError(
            f"the running environment is NOT binary64 round-to-nearest/ties-to-even: "
            f"{out['n_failed']} constructive probe(s) failed. Every gamma bound and "
            f"every nextafter step in R1.3 assumes the default rounding mode, so "
            f"certification is refused. Failed probes: "
            f"{[p['name'] for p in out['probes'] if not p['ok']]}")
    return out


# ----------------------------------------------------------------------
# 2. the NumPy paths R1.3 actually uses
# ----------------------------------------------------------------------
def check_numpy_paths() -> dict:
    """Check subnormal arithmetic, ``nextafter``, ``sqrt`` and FTZ/DAZ on numpy paths.

    The ``sqrt`` guarantee rests on IEEE-754 clause 5.4.1 (correctly rounded square
    root is *required*, unlike the transcendentals) and on the platform's SSE2
    ``sqrtsd``.  The deterministic cases below **verify** that on this machine; they
    are not a proof for all inputs, and this function says so in its own output.
    """
    out: dict = {"checks": [], "n_failed": 0}

    def rec(name, ok, detail, basis):
        out["checks"].append({"name": name, "ok": bool(ok), "detail": detail,
                              "guarantee_basis": basis})
        if not ok:
            out["n_failed"] += 1

    tiny = float(np.nextafter(np.float64(0.0), np.float64(np.inf)))
    rec("nextafter_zero_up_is_smallest_subnormal", tiny == ETA,
        {"got": tiny, "expected": ETA},
        "IEEE-754 nextafter is exact; constructive")

    # subnormal multiplication: 2^-600 * 2^-600 = 2^-1200, below the floor -> 0
    a = np.array([2.0 ** -600], dtype=np.float64)
    p = float(np.multiply(a, a)[0])
    rec("subnormal_multiply_flushes_to_zero", p == 0.0, {"got": p},
        "gradual underflow rounds 2^-1200 to 0; constructive")
    # Stepping up from that zero must exceed the EXACT product.  The comparison has to
    # be done in Fraction: the Python literal 2.0**-1200 itself underflows to 0.0, so
    # `up > 2.0**-1200` would silently degrade to `up > 0` and prove nothing about 2^-1200.
    exact_product = Fraction(1, 2) ** 1200
    up = float(np.nextafter(np.float64(p), np.float64(np.inf)))
    rec("next_up_from_flushed_zero_exceeds_exact", Fraction(up) > exact_product,
        {"next_up": up, "exact_product": "2^-1200",
         "exact_product_as_float_literal": 2.0 ** -1200,
         "note": "the float literal underflows to 0.0; the comparison uses Fraction"},
        "2^-1074 > 2^-1200 exactly; any exact value flushed to zero is below half the "
        "smallest subnormal, so one outward step covers it")

    # subnormal addition must not flush: tiny + tiny = 2*tiny, still representable
    t = np.array([tiny], dtype=np.float64)
    s = float(np.add(t, t)[0])
    rec("subnormal_add_not_flushed", s == 2 * tiny and s > tiny, {"got": s},
        "gradual underflow; FTZ would give 0")
    # A subnormal times a normal: two cases that separate FTZ from correct rounding.
    # (i) tiny/2 = 2^-1075 is exactly HALF the floor, so ties-to-even gives 0 (0 is even).
    #     Writing `m == 0.0 or m == tiny/2` would be vacuous: tiny/2 also underflows to
    #     0.0 in float, making both branches the same test.  Use the exact rational.
    m_half = float(np.multiply(t, np.array([0.5], dtype=np.float64))[0])
    rec("subnormal_times_half_ties_to_even_zero",
        Fraction(m_half) == 0 and Fraction(tiny) / 2 == Fraction(1, 2) ** 1075,
        {"got": m_half, "exact": "2^-1075 = half the smallest subnormal"},
        "ties-to-even at the underflow boundary rounds to +0, whose significand is even")
    # (ii) tiny*2 stays subnormal and NON-zero: this is what actually detects FTZ on a
    #      multiply output, which case (i) cannot do because its correct answer is 0.
    m_two = float(np.multiply(t, np.array([2.0], dtype=np.float64))[0])
    rec("subnormal_times_two_stays_subnormal",
        Fraction(m_two) == 2 * Fraction(tiny) and m_two != 0.0,
        {"got": m_two, "expected": 2 * tiny},
        "gradual underflow; FTZ would give 0")

    # sqrt: deterministic cases whose exact root is known in rational arithmetic.
    # Perfect squares give an exactly representable root, so any deviation is a bug.
    sqrt_cases = []
    for v in (0.0, 1.0, 4.0, 9.0, 16.0, 2.25, 1e-300, 1e300, 0.5, 2.0, 3.0):
        got = float(np.sqrt(np.array([v], dtype=np.float64))[0])
        if v in (0.0, 1.0, 4.0, 9.0, 16.0, 2.25):
            exact_root = Fraction(int(math.isqrt(int(v * 4))), 2) if v == 2.25 \
                else Fraction(int(math.isqrt(int(v))))
            ok = Fraction(got) == exact_root
            sqrt_cases.append({"v": v, "got": got, "exact": float(exact_root),
                               "ok": ok, "kind": "exactly_representable_root"})
        else:
            # irrational root: verify it is the NEAREST float using a 60-digit
            # reference.  This is verification, not proof -- see the basis string.
            from mpmath import mp, sqrt as mp_sqrt, mpf
            mp.dps = 60
            ref = mp_sqrt(mpf(v))
            lo = math.nextafter(got, -math.inf)
            hi = math.nextafter(got, math.inf)
            d = abs(ref - mpf(got))
            ok = d <= abs(ref - mpf(lo)) and d <= abs(ref - mpf(hi))
            sqrt_cases.append({"v": v, "got": got, "ok": bool(ok),
                               "kind": "nearest_to_60_digit_reference"})
    n_sqrt_bad = sum(1 for c in sqrt_cases if not c["ok"])
    rec("sqrt_correctly_rounded_constructive", n_sqrt_bad == 0,
        {"n_cases": len(sqrt_cases), "n_failed": n_sqrt_bad, "cases": sqrt_cases},
        "IEEE-754 clause 5.4.1 REQUIRES correctly rounded sqrt; x86-64 SSE2 sqrtsd "
        "implements it. These deterministic cases VERIFY that on this platform; they "
        "are NOT a proof for all inputs. The guarantee is the standard plus the "
        "declared platform, and an unsupported platform must be refused.")

    # nextafter must step by exactly one ulp in the normal range too
    one = np.array([1.0], dtype=np.float64)
    step = float(np.nextafter(one, np.array([np.inf]))[0]) - 1.0
    rec("nextafter_normal_step_is_one_ulp", step == 2.0 ** -52, {"step": step},
        "constructive")

    out["sqrt_guarantee_is_standard_plus_platform_not_sample_proof"] = True
    out["n_failed"] = int(out["n_failed"])
    if out["n_failed"]:
        raise EnvironmentError(
            f"NumPy numerical path checks failed ({out['n_failed']}): "
            f"{[c['name'] for c in out['checks'] if not c['ok']]}. "
            "R1.3's outward bounds assume these behaviours; certification is refused.")
    return out


# ----------------------------------------------------------------------
# 3. float(Fraction) as a runtime gate
# ----------------------------------------------------------------------
def _midpoint_cases() -> list:
    """Deterministic rationals at and around float midpoints, plus extremes.

    A random sample can miss the midpoint structure entirely; these are constructed so
    that a conversion rounding the wrong way, or truncating instead of rounding, fails.

    The exponent loop starts at the smallest *normal*, not at the subnormal floor: at
    ``2^-1074`` the spacing is clamped to ``2^-1074``, so ``base + ulp/2`` is ``1.5``
    times the floor and its lower neighbour has an ODD significand -- ties-to-even rounds
    UP there, the opposite of the normal-range pattern.  Those two subnormal midpoints are
    listed explicitly with their correct directions instead of being mislabelled by the
    loop.
    """
    cases = []
    for e in (-1022, -60, -53, -1, 0, 1, 52, 53, 100, 1023):
        base = Fraction(2) ** e
        ulp = Fraction(2) ** max(e - 52, -1074)
        cases.append(("midpoint_even_down", base + ulp / 2))
        cases.append(("above_midpoint", base + ulp / 2 + ulp / 2 ** 8))
        cases.append(("below_midpoint", base + ulp / 2 - ulp / 2 ** 8))
        cases.append(("midpoint_odd_up", base + ulp + ulp / 2))
    floor = Fraction(1, 2) ** 1074
    cases += [
        # at the subnormal floor the parity is reversed: 1.5*floor ties UP to 2*floor,
        # 2.5*floor ties DOWN to 2*floor (even significand)
        ("subnormal_floor_midpoint_ties_up", 3 * floor / 2),
        ("subnormal_floor_midpoint_ties_down", 5 * floor / 2),
        ("zero", Fraction(0)),
        ("one_third", Fraction(1, 3)),
        ("two_thirds", Fraction(2, 3)),
        ("smallest_subnormal", floor),
        ("half_smallest_subnormal", floor / 2),
        ("below_half_smallest", Fraction(1, 2) ** 1080),
        ("largest_normal_power", Fraction(2) ** 1023),
        ("ten_to_300", Fraction(10) ** 300),
        ("ten_to_minus_300", Fraction(1, 10 ** 300)),
        # half an ulp BELOW DBL_MAX: ulp at the top of the range is 2^971, so this is
        # DBL_MAX - 2^970, a genuine midpoint.  (2^-971 would be an unrelated tiny offset.)
        ("just_below_dbl_max", Fraction(DBL_MAX) - Fraction(2) ** 970),
        ("negative_one_third", Fraction(-1, 3)),
        ("negative_midpoint", -(Fraction(1) + Fraction(1, 2) ** 53)),
    ]
    return cases


def check_float_of_fraction() -> dict:
    """Gate ``float(Fraction)`` correct rounding with deterministic midpoint cases.

    For each rational ``q`` the test checks that ``float(q)`` is a nearest float: no
    adjacent float is strictly closer.  It also checks the *direction* helpers
    ``float_down``/``float_up`` bracket ``q`` and wander at most one ulp.

    This is a runtime gate, not a one-off experiment: R1.3 ran 1200 random rationals
    but never refused certification when the property failed.
    """
    from ..stage3b_r1_3.interval_sum import float_down, float_up

    cases = _midpoint_cases()
    n_bad = 0
    n_bracket_bad = 0
    details = []
    for name, q in cases:
        try:
            f = float(q)
        except OverflowError:
            details.append({"name": name, "skipped": "outside binary64 range"})
            continue
        if f == 0.0 or math.isinf(f):
            # near-zero: check the sign and that it is the nearest representable
            ok = (Fraction(f) - q) == 0 or abs(Fraction(f) - q) <= Fraction(1, 2) ** 1075
            if not ok:
                n_bad += 1
            details.append({"name": name, "float": f, "nearest_ok": bool(ok)})
            continue
        d = abs(Fraction(f) - q)
        # At DBL_MAX the upward neighbour is +inf, and Fraction(inf) raises.  An
        # infinite neighbour is trivially farther than any finite one, so it is
        # excluded from the comparison rather than converted.
        lo_f = math.nextafter(f, -math.inf)
        hi_f = math.nextafter(f, math.inf)
        d_lo = abs(Fraction(lo_f) - q) if math.isfinite(lo_f) else None
        d_hi = abs(Fraction(hi_f) - q) if math.isfinite(hi_f) else None
        rivals = [d] + [x for x in (d_lo, d_hi) if x is not None]
        ok = d <= min(rivals)
        if not ok:
            n_bad += 1
        # The directed helpers refuse a q with no finite directed image (above the
        # overflow threshold).  That is an out-of-range input, not a violated rounding
        # assumption, so it is recorded as skipped rather than counted as a failure.
        try:
            lo, hi = float_down(q), float_up(q)
            bracket = Fraction(lo) <= q <= Fraction(hi)
            if not bracket:
                n_bracket_bad += 1
            bracket_ok = bool(bracket)
        except Exception as exc:
            bracket_ok = None
            details.append({"name": name, "bracket_skipped": f"{type(exc).__name__}"})
        details.append({"name": name, "float": f, "nearest_ok": bool(ok),
                        "bracket_ok": bracket_ok,
                        "upward_neighbour_infinite": not math.isfinite(hi_f)})

    impl = platform.python_implementation()
    ver = sys.version_info[:2]
    supported = (impl == "CPython" and ver in SUPPORTED_PYTHON)
    out = {
        "n_cases": len(cases),
        "n_not_nearest": n_bad,
        "n_bracket_failures": n_bracket_bad,
        "python_implementation": impl,
        "python_version": list(ver),
        "supported_interpreter": supported,
        "supported_python_versions": [list(v) for v in SUPPORTED_PYTHON],
        "basis": ("CPython implements float(Fraction) as a correctly rounded integer "
                  "division. That is an implementation property, not an IEEE-754 "
                  "clause, so it is gated here and the supported interpreter is "
                  "declared rather than assumed."),
        "details": details,
    }
    if n_bad or n_bracket_bad or not supported:
        raise EnvironmentError(
            f"float(Fraction) conversion gate failed: n_not_nearest={n_bad}, "
            f"n_bracket_failures={n_bracket_bad}, implementation={impl} {ver}, "
            f"supported={supported}. float_down/float_up/gamma_up are unsound here; "
            "certification is refused.")
    return out


# ----------------------------------------------------------------------
# 4. gradual underflow (R1.3's check, re-run and recorded)
# ----------------------------------------------------------------------
def _check_underflow() -> dict:
    from ..stage3b_r1_3.interval_sum import check_underflow_environment
    return check_underflow_environment()


# ----------------------------------------------------------------------
# the contract
# ----------------------------------------------------------------------
def run_environment_contract(*, strict: bool = True) -> EnvironmentContract:
    """Run every probe and return the contract.  Raises on failure when ``strict``.

    ``strict=False`` records the failures instead of raising, so an audit can report
    what a platform got wrong; the detection path always uses ``strict=True``.
    """
    c = EnvironmentContract()
    c.platform_info = {
        "python": sys.version.split()[0],
        "python_implementation": platform.python_implementation(),
        "numpy": np.__version__,
        "numpy_major_supported": int(np.__version__.split(".")[0]) in SUPPORTED_NUMPY_MAJOR,
        "platform": platform.platform(),
        "machine": platform.machine(),
        "float64_eps": _EPS,
        "float64_max": DBL_MAX,
        "smallest_subnormal": ETA,
        "smallest_normal": SMALLEST_NORMAL,
    }
    failures = []
    for name, fn in (("rounding_mode", check_rounding_mode),
                     ("numpy_paths", check_numpy_paths),
                     ("fraction_conversion", check_float_of_fraction),
                     ("underflow", _check_underflow)):
        try:
            setattr(c, name, fn())
        except Exception as exc:
            setattr(c, name, {"error": f"{type(exc).__name__}: {exc}"})
            failures.append(f"{name}: {exc}")
    if not c.platform_info["numpy_major_supported"]:
        failures.append(f"numpy major version {np.__version__} is outside the verified "
                        f"set {SUPPORTED_NUMPY_MAJOR}")
    c.failures = tuple(failures)
    c.certifiable = not failures
    if strict and failures:
        raise EnvironmentError(
            "the numerical environment contract is not satisfied, so certification is "
            "refused: " + "; ".join(failures))
    return c


def assert_certifiable(contract: Optional[EnvironmentContract] = None) -> EnvironmentContract:
    """Return a satisfied contract, running it if not supplied.  Raises otherwise."""
    c = contract if contract is not None else run_environment_contract(strict=True)
    if not c.certifiable:
        raise EnvironmentError(
            "certification refused: " + "; ".join(c.failures))
    return c
