"""Stage 3B-R1.4 tests: the numerical environment contract, as a gate rather than a report.

R1.3 asserted three of its four environment assumptions and checked one.  These tests do
not merely re-run R1.4's probes and assert they passed -- that would only prove the probes
agree with themselves.  They establish three things the probes alone cannot:

1. **The probe set discriminates.**  For the rounding mode, every alternative IEEE-754
   mode (toward +inf, toward -inf, toward zero, nearest-ties-to-away) is *simulated in
   exact rational arithmetic* and shown to disagree with at least one probe.  A probe set
   that all five modes satisfy would be worthless, and "it passed" would not detect that.
2. **The gates actually refuse.**  Each gate is exercised against a deliberately broken
   environment (a directed-mode ``np.add``, an FTZ ``np.add``, an unsupported interpreter)
   and must raise.  A check that cannot fail is not a gate.
3. **The corrections are real.**  ``explained_abs_err`` is shown to be violated by R1.3 on
   an actual record, not only on a hand-built rational; the saturation description is
   pinned against measured behaviour in all three regimes.

R1.3 is never modified.  One test asserts that its source still contains the
nearest-rounded line, which is what proves R1.4 wrapped the defect instead of patching
history.
"""
from __future__ import annotations

import ast
import inspect
import json
import math
import struct
import sys
from fractions import Fraction
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

import research.joint_w_m_optimization.stage3b_r1_4.environment as env
from research.joint_w_m_optimization.model import GainModel, lfm_reference
from research.joint_w_m_optimization.segmentation import Segmentation
from research.joint_w_m_optimization.stage3b_r1_1.certified_bnb import certified_bnb_r1_1
from research.joint_w_m_optimization.stage3b_r1_3.interval_sum import (
    float_down, float_down_sat, float_up,
)
from research.joint_w_m_optimization.stage3b_r1_4 import certified as r14cert
from research.joint_w_m_optimization.stage3b_r1_4.benchmark_audit import winner_candidate
from research.joint_w_m_optimization.stage3b_r1_4.certified import (
    certified_bnb_r1_4, describe_saturation, explained_abs_err_upper,
)
from research.joint_w_m_optimization.stage3b_r1_4.environment import (
    EnvironmentContract, EnvironmentError, assert_certifiable, check_float_of_fraction,
    check_numpy_paths, check_rounding_mode, run_environment_contract,
)
from research.joint_w_m_optimization.stage4_detection.simulation import h0_record, h1_record

R14_DIR = Path(env.__file__).resolve().parent
R13_DIR = R14_DIR.parent / "stage3b_r1_3"
SEEDS = {"h0": 20261801, "h1": 20261802, "err": 20261803, "weak": 20261804}


@pytest.fixture(scope="module")
def contract():
    return run_environment_contract()


# ----------------------------------------------------------------------
# an independent exact-arithmetic rounding oracle, used to test the probes
# ----------------------------------------------------------------------
def _mantissa_is_even(f: float) -> bool:
    """Parity of the stored significand's last bit -- the ties-to-even criterion."""
    return (struct.unpack(">Q", struct.pack(">d", f))[0] & 1) == 0


def _directed(q: Fraction, mode: str) -> float:
    """Round the exact rational ``q`` under ``mode``, independently of R1.3/R1.4.

    Only used for values near 1.0, so both neighbours are finite and normal.
    """
    f = float(q)
    if Fraction(f) == q:
        return f
    lo = f if Fraction(f) < q else math.nextafter(f, -math.inf)
    hi = f if Fraction(f) > q else math.nextafter(f, math.inf)
    assert Fraction(lo) < q < Fraction(hi)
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
        return hi if abs(hi) > abs(lo) else lo
    if mode == "nearest_ties_even":
        return lo if _mantissa_is_even(lo) else hi
    raise ValueError(mode)


# ======================================================================
# 2.1  round-to-nearest / ties-to-even, on numpy ufuncs, both signs
# ======================================================================
def test_2_1_probes_run_on_numpy_arrays_and_cover_both_signs():
    rep = check_rounding_mode()
    assert rep["round_to_nearest_ties_to_even"] is True
    assert rep["tested_on_numpy_arrays"] is True
    assert rep["tested_both_signs"] is True
    assert rep["n_failed"] == 0
    names = [p["name"] for p in rep["probes"]]
    assert "pos_midpoint_ties_to_even" in names
    assert "neg_midpoint_ties_to_even" in names
    # a midpoint that must round UP: without it, toward-zero would pass every probe
    assert "pos_midpoint_ties_up_to_even" in names
    assert "neg_midpoint_ties_up_to_even" in names
    assert "multiply_nearest" in names
    for p in rep["probes"]:
        assert p["numpy_array"] == p["expected"], p["name"]
        assert p["python_scalar"] == p["expected"], p["name"]
    # the array path and the scalar path must not silently diverge
    assert all(p["numpy_array"] == p["python_scalar"] for p in rep["probes"])


def test_2_1_probe_set_separates_every_alternative_rounding_mode():
    """The discrimination proof: simulate each wrong mode exactly and require a failure.

    This is the test that makes "the probes passed" meaningful.  If some alternative mode
    satisfied every probe, the gate would accept a machine whose gamma bounds are unsound.
    """
    rep = check_rounding_mode()
    exacts = []
    for p in rep["probes"]:
        a, b = Fraction(p["a"]), Fraction(p["b"])
        exacts.append(a * b if p["name"] == "multiply_nearest" else a + b)
    # positive control: nearest-ties-even reproduces every expected value
    for p, q in zip(rep["probes"], exacts):
        assert _directed(q, "nearest_ties_even") == p["expected"], p["name"]
    # each alternative mode must be caught by at least one probe
    for mode in ("toward_pos_inf", "toward_neg_inf", "toward_zero", "nearest_ties_away"):
        caught = [p["name"] for p, q in zip(rep["probes"], exacts)
                  if _directed(q, mode) != p["expected"]]
        assert caught, f"probe set does NOT distinguish nearest-even from {mode}"


def test_2_1_gate_refuses_a_directed_rounding_environment(monkeypatch):
    """A gate that cannot fail is not a gate: emulate toward-zero and require refusal."""
    real_add = np.add

    def toward_zero_add(a, b, *args, **kwargs):
        aa = np.asarray(a, dtype=np.float64).ravel()
        bb = np.asarray(b, dtype=np.float64).ravel()
        vals = [_directed(Fraction(float(u)) + Fraction(float(v)), "toward_zero")
                for u, v in zip(aa, bb)]
        return np.array(vals, dtype=np.float64)

    monkeypatch.setattr(env.np, "add", toward_zero_add)
    with pytest.raises(EnvironmentError) as ei:
        check_rounding_mode()
    assert "round-to-nearest" in str(ei.value)
    assert "refused" in str(ei.value)


# ======================================================================
# 2.2  the NumPy paths R1.3 actually uses
# ======================================================================
def test_2_2_all_numpy_path_checks_pass_and_are_named():
    rep = check_numpy_paths()
    assert rep["n_failed"] == 0
    names = {c["name"] for c in rep["checks"]}
    required = {"nextafter_zero_up_is_smallest_subnormal",
                "subnormal_multiply_flushes_to_zero",
                "next_up_from_flushed_zero_exceeds_exact",
                "subnormal_add_not_flushed",
                "subnormal_times_half_ties_to_even_zero",
                "subnormal_times_two_stays_subnormal",
                "sqrt_correctly_rounded_constructive",
                "nextafter_normal_step_is_one_ulp"}
    assert required <= names, f"missing checks: {required - names}"
    for c in rep["checks"]:
        assert c["guarantee_basis"], f"{c['name']} has no stated guarantee basis"


def test_2_2_underflow_evidence_is_not_itself_underflowed():
    """The recorded evidence must support the claim, not silently degrade to `> 0`.

    ``2.0**-1200`` underflows to ``0.0`` as a Python float literal, so an earlier draft's
    ``up > 2.0**-1200`` was really ``up > 0`` and proved nothing about ``2^-1200``.  The
    check must compare in ``Fraction`` and must say so in its recorded detail.  Likewise
    ``m == 0.0 or m == tiny/2`` was a vacuous disjunction because ``tiny/2`` is also
    ``0.0``; it is replaced by an exact tie-to-even check plus a NON-zero subnormal
    product, which is the case that can actually detect FTZ on a multiply output.
    """
    assert 2.0 ** -1200 == 0.0, "precondition: the literal really does underflow"
    rep = check_numpy_paths()
    by = {c["name"]: c for c in rep["checks"]}
    d = by["next_up_from_flushed_zero_exceeds_exact"]["detail"]
    assert d["exact_product"] == "2^-1200"
    assert d["exact_product_as_float_literal"] == 0.0
    assert "Fraction" in d["note"]
    assert Fraction(d["next_up"]) > Fraction(1, 2) ** 1200
    half = by["subnormal_times_half_ties_to_even_zero"]["detail"]
    assert half["got"] == 0.0 and "2^-1075" in half["exact"]
    two = by["subnormal_times_two_stays_subnormal"]["detail"]
    assert two["got"] != 0.0, "a zero product here could not distinguish FTZ"
    assert Fraction(two["got"]) == 2 * Fraction(1, 2) ** 1074


def test_2_2_sqrt_guarantee_is_the_standard_plus_platform_not_a_sample_proof():
    rep = check_numpy_paths()
    assert rep["sqrt_guarantee_is_standard_plus_platform_not_sample_proof"] is True
    sc = next(c for c in rep["checks"] if c["name"] == "sqrt_correctly_rounded_constructive")
    basis = sc["guarantee_basis"]
    assert "IEEE-754" in basis and "5.4.1" in basis
    assert "NOT a proof for all inputs" in basis
    assert "unsupported platform must be refused" in basis
    # the exactly-representable cases are checked against an exact rational root
    for case in sc["detail"]["cases"]:
        if case["kind"] == "exactly_representable_root":
            assert Fraction(case["got"]) == Fraction(case["exact"])


def test_2_2_subnormal_and_nextafter_behaviour_measured_independently():
    """Re-derive the four subnormal facts without calling R1.4's check."""
    tiny = float(np.nextafter(np.float64(0.0), np.float64(np.inf)))
    assert Fraction(tiny) == Fraction(1, 2) ** 1074
    # 2^-600 * 2^-600 = 2^-1200 is below half the smallest subnormal -> rounds to 0
    prod = float(np.multiply(np.array([2.0 ** -600]), np.array([2.0 ** -600]))[0])
    assert prod == 0.0
    assert Fraction(1, 2) ** 1200 < Fraction(tiny) / 2
    # stepping up from that zero must exceed the exact product: this is what makes the
    # outward construction sound in the underflow regime
    up = float(np.nextafter(np.float64(prod), np.float64(np.inf)))
    assert Fraction(up) > Fraction(1, 2) ** 1200
    # addition must NOT flush (FTZ would give 0 here)
    s = float(np.add(np.array([tiny]), np.array([tiny]))[0])
    assert Fraction(s) == 2 * Fraction(tiny)
    # one ulp in the normal range
    assert float(np.nextafter(np.array([1.0]), np.array([np.inf]))[0]) - 1.0 == 2.0 ** -52


def test_2_2_gate_refuses_an_ftz_environment(monkeypatch):
    real_add = np.add
    smallest_normal = 2.2250738585072014e-308

    def ftz_add(a, b, *args, **kwargs):
        out = np.asarray(real_add(a, b, *args, **kwargs), dtype=np.float64)
        mag = np.abs(out)
        return np.where((mag > 0.0) & (mag < smallest_normal), 0.0, out)

    monkeypatch.setattr(env.np, "add", ftz_add)
    with pytest.raises(EnvironmentError) as ei:
        check_numpy_paths()
    assert "subnormal_add_not_flushed" in str(ei.value)


# ======================================================================
# 2.3  float(Fraction) as a runtime gate
# ======================================================================
def test_2_3_gate_is_deterministic_and_declares_the_interpreter():
    rep = check_float_of_fraction()
    assert rep["n_not_nearest"] == 0
    assert rep["n_bracket_failures"] == 0
    assert rep["python_implementation"] == "CPython"
    assert rep["supported_interpreter"] is True
    assert [3, 12] in rep["supported_python_versions"]
    assert "implementation property" in rep["basis"]
    assert "not an IEEE-754" in rep["basis"]
    names = [d["name"] for d in rep["details"]]
    assert rep["n_cases"] >= 50
    assert len(names) >= 50            # names repeat across exponents; count cases, not labels
    assert "smallest_subnormal" in names and "ten_to_300" in names
    assert "ten_to_minus_300" in names and "just_below_dbl_max" in names
    assert "subnormal_floor_midpoint_ties_up" in names
    assert "subnormal_floor_midpoint_ties_down" in names
    assert sum("midpoint" in n for n in names) >= 20


def test_2_3_midpoint_directions_are_correct_not_merely_nearest():
    """Assert the *direction* at constructed midpoints, which "a nearest" would not pin.

    For a normal ``base = 2^e`` the stored significand is ``2^52`` (EVEN), so ``base+ulp``
    is ODD and ``base+2ulp`` is EVEN.  Hence:

    * ``base + ulp/2`` lies between an even and an odd neighbour -> ties DOWN to ``base``;
    * ``base + 3ulp/2`` lies between an odd and an even neighbour -> ties UP to
      ``base + 2ulp`` (NOT to ``base + ulp`` -- that neighbour is the odd one).

    A truncating conversion passes the first and fails the second, which is why both are
    needed.  The same parity argument is what ``check_rounding_mode``'s
    ``pos_midpoint_ties_up_to_even`` probe relies on.
    """
    from research.joint_w_m_optimization.stage3b_r1_4.environment import _midpoint_cases
    cases = dict(_midpoint_cases())
    n_down = n_up = 0
    for e in (-1022, -60, -53, -1, 0, 1, 52, 100, 1023):
        base = Fraction(2) ** e
        ulp = Fraction(2) ** max(e - 52, -1074)
        q_down = base + ulp / 2
        q_up = base + ulp + ulp / 2
        assert Fraction(float(q_down)) == base, f"e={e}: ties-to-even must round down"
        assert Fraction(float(q_up)) == base + 2 * ulp, f"e={e}: ties-to-even must round up"
        # strictly off the midpoint, nearest must follow the closer neighbour
        assert Fraction(float(base + ulp / 2 + ulp / 2 ** 8)) == base + ulp
        assert Fraction(float(base + ulp / 2 - ulp / 2 ** 8)) == base
        n_down += 1
        n_up += 1
    assert n_down == n_up == 9
    assert "midpoint_even_down" in cases and "midpoint_odd_up" in cases
    # extremes
    assert float(Fraction(1, 2) ** 1074) == 2.0 ** -1074
    assert float(Fraction(1, 2) ** 1075) == 0.0          # half the floor ties to even 0
    assert float(Fraction(1, 2) ** 1080) == 0.0
    assert Fraction(float(Fraction(1, 3))) == Fraction(float(1.0 / 3.0))
    # at the subnormal floor the tie direction is REVERSED relative to the normal range
    floor = Fraction(1, 2) ** 1074
    assert Fraction(float(3 * floor / 2)) == 2 * floor    # lower neighbour odd -> up
    assert Fraction(float(5 * floor / 2)) == 2 * floor    # lower neighbour even -> down
    # half an ulp below DBL_MAX is a genuine midpoint and must still convert finitely
    dbl_max = float(np.finfo(np.float64).max)
    q = Fraction(dbl_max) - Fraction(2) ** 970
    assert math.isfinite(float(q))
    assert Fraction(float(q)) <= q
    assert Fraction(float_up(q)) >= q


def test_2_3_direction_helpers_bracket_and_wander_at_most_one_ulp():
    from research.joint_w_m_optimization.stage3b_r1_4.environment import _midpoint_cases
    for name, q in _midpoint_cases():
        try:
            lo, hi = float_down(q), float_up(q)
        except Exception:
            continue                      # outside binary64 range: refused, not rounded
        assert Fraction(lo) <= q <= Fraction(hi), name
        assert lo == float(q) or math.nextafter(float(q), -math.inf) == lo, name
        assert hi == float(q) or math.nextafter(float(q), math.inf) == hi, name


def test_2_3_gate_refuses_an_unsupported_interpreter(monkeypatch):
    monkeypatch.setattr(env.platform, "python_implementation", lambda: "PyPy")
    with pytest.raises(EnvironmentError) as ei:
        check_float_of_fraction()
    assert "PyPy" in str(ei.value) and "refused" in str(ei.value)


def test_2_3_contract_records_failure_when_not_strict_and_raises_when_strict(monkeypatch):
    monkeypatch.setattr(env.platform, "python_implementation", lambda: "PyPy")
    c = run_environment_contract(strict=False)
    assert c.certifiable is False
    assert any("fraction_conversion" in f for f in c.failures)
    assert "error" in c.fraction_conversion
    with pytest.raises(EnvironmentError):
        run_environment_contract(strict=True)
    with pytest.raises(EnvironmentError):
        assert_certifiable(c)


# ======================================================================
# 2.4  explained_abs_err must be an UPPER bound
# ======================================================================
def test_2_4_hand_built_case_where_nearest_rounding_is_below_the_exact_error():
    """``float(err)`` can land strictly below ``err``; ``float_up(err)`` cannot.

    Construction.  ``err`` must be the distance from an exact ``J*`` to its own float
    image, so ``err <= ulp(j_float)/2``.  Take ``j_float = 1.0`` (half-ulp ``2^-53``) and
    ``err = 2^-54 + 2^-108``.  Near ``2^-54`` the spacing is ``2^-106``, so ``2^-108`` is a
    QUARTER ulp: ``err`` is strictly below the midpoint and nearest rounds DOWN to
    ``2^-54 < err``.  ``float_up`` steps to ``2^-54 + 2^-106 > err``.

    An earlier draft used ``err = 2^-53 + 2^-60``, which is exactly representable
    (``2^-60 = 2^45 * ulp(2^-53)``) and therefore exposes nothing -- the precondition
    assertion below is what caught that.
    """
    j_float = 1.0
    for offset in (Fraction(1, 2) ** 108, Fraction(1, 2) ** 107):
        j_exact = Fraction(1) + Fraction(1, 2) ** 54 + offset
        assert float(j_exact) == j_float, "precondition: J* must round to 1.0"
        err = abs(Fraction(j_float) - j_exact)
        nearest = float(err)
        assert Fraction(nearest) < err, "precondition: this case must expose the defect"
        up = explained_abs_err_upper(j_exact, j_float)
        assert Fraction(up) >= err
        assert up == float_up(err)
        assert up > nearest
    # the tie case (offset = half an ulp of 2^-54) also rounds down, to the even neighbour
    j_exact = Fraction(1) + Fraction(1, 2) ** 54 + Fraction(1, 2) ** 107
    err = abs(Fraction(j_float) - j_exact)
    assert float(err) == 2.0 ** -54 and Fraction(float(err)) < err
    assert Fraction(explained_abs_err_upper(j_exact, j_float)) >= err
    # an unrepresentable J* has no finite error bound
    assert math.isinf(explained_abs_err_upper(j_exact, math.inf))


def test_2_4_r13_field_is_violated_on_a_real_record_and_r14_repairs_it(contract):
    """The defect is not hypothetical: find an actual record where R1.3's bound is low."""
    seg = Segmentation.from_lengths([1] * 16)
    x = lfm_reference(16, 8e-6, 10e6)
    violations = []
    for i in range(6):
        y, _, _ = h1_record(16, 160, snr_db=6.0, mode="samplewise", seed=SEEDS["err"] + i)
        r = certified_bnb_r1_4(y, x, seg, GainModel.COMPLEX, contract=contract)
        exact_err = abs(Fraction(r.r13.explained) - Fraction(r.explained_exact))
        assert Fraction(r.explained_abs_err) >= exact_err, f"record {i}: R1.4 not an upper bound"
        assert r.explained_abs_err_r13 == r.r13.explained_abs_err
        assert r.explained_abs_err >= r.explained_abs_err_r13
        if Fraction(r.explained_abs_err_r13) < exact_err:
            violations.append({"i": i, "r13": r.explained_abs_err_r13,
                               "r14": r.explained_abs_err,
                               "exact_err": float(exact_err)})
    assert violations, ("expected at least one record where R1.3's nearest-rounded "
                        "explained_abs_err sits below the exact error")
    for v in violations:
        assert v["r14"] >= v["exact_err"] >= v["r13"]


def test_2_4_r13_source_still_contains_the_nearest_rounded_line():
    """R1.4 must WRAP the defect, not patch history (task book: R1.3 stays unchanged)."""
    src = (R13_DIR / "exact_rational.py").read_text(encoding="utf-8")
    assert '"explained_abs_err": float(explained_err)' in src, (
        "R1.3's exact_rational.py appears to have been modified; R1.4 must not patch it")
    r14src = (R14_DIR / "certified.py").read_text(encoding="utf-8")
    assert "float_up(exact)" in r14src


# ======================================================================
# 2.5  float_down_sat: three regimes, measured
# ======================================================================
def test_2_5_saturation_switches_at_the_overflow_threshold_not_at_dbl_max():
    d = describe_saturation()
    by = {g["regime"]: g for g in d["regimes"]}
    assert by["at_dbl_max"]["is_plus_inf"] is False
    assert by["at_dbl_max"]["float_conversion"] == "finite"
    # the regime R1.3's docstring got wrong
    mid = by["above_dbl_max_below_overflow_threshold"]
    assert mid["float_conversion"] == "finite"
    assert mid["is_plus_inf"] is False
    assert mid["float_down_sat"] == d["dbl_max"]
    assert by["at_overflow_threshold"]["float_conversion"] == "OverflowError"
    assert by["at_overflow_threshold"]["is_plus_inf"] is True
    assert by["above_overflow_threshold"]["is_plus_inf"] is True
    assert d["overflow_threshold"] == "DBL_MAX + ulp/2"
    assert d["ulp_at_top"] == 2.0 ** 971


def test_2_5_every_regime_is_still_a_legal_lower_bound():
    """The algorithm need not change: both outcomes are valid lower bounds on q."""
    d = describe_saturation()
    F = Fraction(d["dbl_max"])
    ulp = Fraction(2) ** 971
    qs = {"at_dbl_max": F,
          "above_dbl_max_below_overflow_threshold": F + ulp / 4,
          "at_overflow_threshold": F + ulp / 2,
          "above_overflow_threshold": F + ulp}
    for g in d["regimes"]:
        q = qs[g["regime"]]
        sat = g["float_down_sat"]
        assert g["is_legal_lower_bound"] is True
        if math.isinf(sat):
            assert sat > 0
        else:
            assert Fraction(sat) <= q, g["regime"]
        assert float_down_sat(q) == sat
    # and the finite regime really is finite, not a saturating +inf in disguise
    assert math.isfinite(float_down_sat(F + ulp / 4))
    assert float_down_sat(F + ulp / 4) < float_down_sat(F + ulp / 2)


# ======================================================================
# 2.6  the historical benchmark statistic
# ======================================================================
def test_2_6_winner_candidate_selects_by_k_not_by_position():
    c_first = SimpleNamespace(k=7, j_exact_is_optimum=False)
    c_win = SimpleNamespace(k=3, j_exact_is_optimum=True)
    r = SimpleNamespace(k=3, candidates=(c_first, c_win))
    assert winner_candidate(r) is c_win
    assert r.candidates[0] is c_first
    assert bool(r.candidates[0].j_exact_is_optimum) is False
    assert bool(winner_candidate(r).j_exact_is_optimum) is True
    # no solved candidate matches the returned k -> None, which is itself a defect
    assert winner_candidate(SimpleNamespace(k=99, candidates=(c_first, c_win))) is None
    assert winner_candidate(SimpleNamespace(k=3, candidates=())) is None


def test_2_6_on_real_r11_results_the_two_extractions_can_differ():
    seg = Segmentation.from_lengths([2] * 4)
    x = lfm_reference(8, 8e-6, 10e6)
    n_multi = 0
    for i in range(4):
        y, _, _ = h1_record(8, 60, snr_db=-4.0, mode="samplewise", seed=SEEDS["weak"] + i)
        r = certified_bnb_r1_1(y, x, seg, GainModel.COMPLEX)
        w = winner_candidate(r)
        assert w is not None, "the returned window must have been solved"
        assert int(w.k) == int(r.k)
        assert int(r.k) in {int(c.k) for c in r.candidates}
        if len(r.candidates) > 1:
            n_multi += 1
            assert int(r.candidates[0].k) in {int(c.k) for c in r.candidates}
    # the audit below measures how often this happens on the frozen benchmark cells


def test_2_6_audit_json_is_self_consistent_and_history_is_untouched():
    p = R14_DIR / "results" / "r11_statistic_audit.json"
    assert p.exists(), "run stage3b_r1_4.benchmark_audit first"
    a = json.loads(p.read_text(encoding="utf-8"))
    rows = a["rows"]
    assert len(rows) == a["n_records"]
    assert sum(r["inner_certified_candidates0"] for r in rows) == a["inner_certified_by_candidates0"]
    assert sum(r["inner_certified_winner"] for r in rows) == a["inner_certified_by_winner"]
    assert sum(r["first_is_winner"] for r in rows) == a["n_first_is_winner"]
    assert sum(r["n_solved"] > 1 for r in rows) == a["n_multi_solved"]
    disagree = [r for r in rows
                if r["inner_certified_candidates0"] != r["inner_certified_winner"]]
    assert len(disagree) == a["n_disagreements"]
    assert a["statistic_was_wrong"] == (
        a["inner_certified_by_candidates0"] != a["inner_certified_by_winner"])
    # the historical file must be byte-for-byte what the audit hashed
    hist = R13_DIR / "results" / "r1_3_benchmark.json"
    import hashlib
    assert hashlib.sha256(hist.read_bytes()).hexdigest() == a["historical_r13_benchmark_sha256"]
    assert a["historical_r13_reported_r11_inner_certified"] == a["inner_certified_by_candidates0"]


# ======================================================================
# the contract gates the solver, and is recorded in the result
# ======================================================================
def test_contract_is_recorded_in_the_result_and_is_json_serialisable(contract):
    seg = Segmentation.from_lengths([1] * 8)
    x = lfm_reference(8, 8e-6, 10e6)
    y, _ = h0_record(40, seed=SEEDS["h0"])
    r = certified_bnb_r1_4(y, x, seg, GainModel.COMPLEX, contract=contract)
    assert r.environment["certifiable"] is True
    assert r.environment["rounding_mode"]["round_to_nearest_ties_to_even"] is True
    assert r.environment["numpy_paths"]["n_failed"] == 0
    assert r.environment["fraction_conversion"]["supported_interpreter"] is True
    assert r.environment["platform"]["python_implementation"] == "CPython"
    json.dumps(r.environment)                     # must survive serialisation
    json.dumps(r.saturation_description)
    assert r.saturation_description["regimes"]


def test_solver_refuses_a_failed_contract_without_falling_back_to_r13(monkeypatch, contract):
    """No silent downgrade: an unsatisfied contract must raise before R1.3 is called."""
    bad = EnvironmentContract(certifiable=False, failures=("rounding_mode: simulated",))
    called = []

    def spy(*a, **k):
        called.append(True)
        raise AssertionError("R1.3 must not be reached when the contract failed")

    monkeypatch.setattr(r14cert, "certified_bnb_r1_3", spy)
    seg = Segmentation.from_lengths([1] * 8)
    x = lfm_reference(8, 8e-6, 10e6)
    y, _ = h0_record(40, seed=SEEDS["h0"])
    with pytest.raises(EnvironmentError):
        certified_bnb_r1_4(y, x, seg, GainModel.COMPLEX, contract=bad)
    assert not called, "the wrapper fell through to R1.3 despite a failed contract"
    with pytest.raises(EnvironmentError):
        assert_certifiable(bad)


def test_r14_does_not_modify_r13_result_fields(contract):
    seg = Segmentation.from_lengths([1] * 8)
    x = lfm_reference(8, 8e-6, 10e6)
    y, _, _ = h1_record(8, 40, snr_db=8.0, mode="nonuniform", seed=SEEDS["h1"])
    r = certified_bnb_r1_4(y, x, seg, GainModel.COMPLEX, contract=contract)
    from research.joint_w_m_optimization.stage3b_r1_3.certified_bnb import certified_bnb_r1_3
    ref = certified_bnb_r1_3(y, x, seg, GainModel.COMPLEX)
    assert r.k == ref.k
    assert r.explained_exact == ref.explained_exact
    assert r.status == ref.status
    assert r.safety_level == ref.safety_level
    assert np.array_equal(r.symbols, ref.symbols)
    assert r.residual_lo == ref.residual_lo and r.residual_hi == ref.residual_hi
    # only the error field is corrected
    assert r.explained_abs_err >= ref.explained_abs_err


def test_no_tautologies_and_no_hash_seeds():
    tree = ast.parse(inspect.getsource(sys.modules[__name__]))
    hashes = [n.lineno for n in ast.walk(tree)
              if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)
              and n.func.id == "hash"]
    assert not hashes, f"hash-derived seed at {hashes}"

    def taut(node):
        if isinstance(node, ast.Constant) and node.value is True:
            return True
        if isinstance(node, ast.BoolOp):
            return any(isinstance(v, ast.Constant) and v.value is True for v in node.values)
        if isinstance(node, ast.Compare) and isinstance(node.left, ast.Name):
            return any(isinstance(c, ast.Name) and c.id == node.left.id
                       for c in node.comparators)
        return False

    bad = [n.lineno for n in ast.walk(tree) if isinstance(n, ast.Assert) and taut(n.test)]
    assert not bad, f"tautological assertion at {bad}"
    assert all(isinstance(v, int) for v in SEEDS.values())
    assert len(set(SEEDS.values())) == len(SEEDS)