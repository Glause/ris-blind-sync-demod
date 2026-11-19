"""Stage 3B-R1.4.1 tests: the three gates R1.4 left open, and the history protection.

These tests do not merely re-run the probes and assert they passed.  They establish:

1. **The platform gate actually refuses.**  An unverified architecture (ARM64) or OS is
   simulated and must make ``certifiable`` false, even though every numeric probe would
   still pass there.  Passing samples is not a certification basis.
2. **The subtract/divide expectations are derived independently.**  Several are pinned by
   hand from exact rational arithmetic and significand parity, not by calling the module's
   own oracle; and the probe set is shown to catch all four wrong rounding modes.
3. **The tie-direction gate is stronger than nearest-ness.**  The case set must contain
   cases where ties-to-away gives a *different* answer, otherwise it could not gate the
   tie rule at all.
4. **R1.4's numbers are preserved exactly** and R1.4's files are untouched.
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

import numpy as np
import pytest

import research.joint_w_m_optimization.stage3b_r1_4_1.environment as env
from research.joint_w_m_optimization.model import GainModel, lfm_reference
from research.joint_w_m_optimization.segmentation import Segmentation
from research.joint_w_m_optimization.stage3b_r1_4 import certified as r14cert
from research.joint_w_m_optimization.stage3b_r1_4 import environment as r14env
from research.joint_w_m_optimization.stage3b_r1_4.certified import certified_bnb_r1_4
from research.joint_w_m_optimization.stage3b_r1_4_1 import certified as r141cert
from research.joint_w_m_optimization.stage3b_r1_4_1.certified import certified_bnb_r1_4_1
from research.joint_w_m_optimization.stage3b_r1_4_1.environment import (
    SUPPORTED_MACHINES, SUPPORTED_SYSTEMS, EnvironmentError, assert_certifiable,
    check_fraction_tie_directions, check_platform, check_subtract_divide_rounding,
    run_environment_contract,
)
from research.joint_w_m_optimization.stage4_detection_r1.simulation import h1_record

R141_DIR = Path(env.__file__).resolve().parent
R14_DIR = R141_DIR.parent / "stage3b_r1_4"
SEEDS = {"a": 20261901, "b": 20261902, "c": 20261903}


@pytest.fixture(scope="module")
def contract():
    return run_environment_contract()


def _bits(f: float) -> int:
    return struct.unpack(">Q", struct.pack(">d", float(f)))[0]


# ======================================================================
# 2.1  platform / architecture gate
# ======================================================================
def test_platform_gate_declares_a_narrow_verified_set():
    rep = check_platform()
    assert rep["all_supported"] is True
    assert rep["machine"] in SUPPORTED_MACHINES
    assert rep["system"] in SUPPORTED_SYSTEMS
    # deliberately narrow: only x86-64 and only the OS actually verified end to end
    assert SUPPORTED_MACHINES == frozenset({"AMD64", "x86_64"})
    assert SUPPORTED_SYSTEMS == frozenset({"Windows"})
    assert "ARM64" not in SUPPORTED_MACHINES and "aarch64" not in SUPPORTED_MACHINES
    assert "5.4.1" in rep["sqrt_basis"] and "SSE2" in rep["sqrt_basis"]
    assert "refused" in rep["sqrt_basis"]


@pytest.mark.parametrize("machine", ["ARM64", "aarch64", "arm64", "ppc64le", "riscv64", "i386"])
def test_platform_gate_refuses_unverified_architectures(monkeypatch, machine):
    """Numeric probes passing on ARM64 must NOT yield certifiable=True."""
    monkeypatch.setattr(env.platform, "machine", lambda: machine)
    with pytest.raises(EnvironmentError) as ei:
        check_platform()
    assert "outside the verified set" in str(ei.value)
    assert machine in str(ei.value)
    c = run_environment_contract(strict=False)
    assert c.certifiable is False
    assert any("platform_gate" in f for f in c.failures)
    with pytest.raises(EnvironmentError):
        assert_certifiable(c)


def test_platform_gate_refuses_unverified_os_even_on_x86_64(monkeypatch):
    monkeypatch.setattr(env.platform, "system", lambda: "Linux")
    with pytest.raises(EnvironmentError):
        check_platform()
    c = run_environment_contract(strict=False)
    assert c.certifiable is False


def test_platform_gate_refuses_unsupported_interpreter_and_numpy(monkeypatch):
    monkeypatch.setattr(env.platform, "python_implementation", lambda: "PyPy")
    with pytest.raises(EnvironmentError):
        check_platform()
    monkeypatch.undo()
    monkeypatch.setattr(env.np, "__version__", "1.26.4")
    with pytest.raises(EnvironmentError):
        check_platform()


def test_r14_alone_would_have_accepted_an_unverified_architecture(monkeypatch):
    """Documents the gap being closed: R1.4's contract does not gate on machine.

    R1.4 records the platform but never lets it make ``certifiable`` false, so on an
    unverified architecture whose probes pass it would still certify.  R1.4.1 must not.
    This test asserts the *difference* between the two contracts, which is the point of
    the revision; it does not modify R1.4.
    """
    monkeypatch.setattr(env.platform, "machine", lambda: "ARM64")
    monkeypatch.setattr(r14env.platform, "machine", lambda: "ARM64")
    r14 = r14env.run_environment_contract(strict=False)
    r141 = run_environment_contract(strict=False)
    assert r14.certifiable is True, "precondition: R1.4 does not gate on architecture"
    assert r141.certifiable is False, "R1.4.1 must refuse what R1.4 accepted"
    assert any("platform_gate" in f for f in r141.failures)


# ======================================================================
# 2.2  subtract / divide probes
# ======================================================================
def test_subtract_divide_probes_pass_and_cover_both_ops_and_signs():
    rep = check_subtract_divide_rounding()
    assert rep["n_failed"] == 0
    assert rep["n_probes"] >= 20
    assert set(rep["tested_ops"]) == {"subtract", "divide"}
    assert rep["tested_on_numpy_arrays"] and rep["tested_both_signs"]
    assert rep["signed_zero_compared_bitwise"] is True
    for p in rep["probes"]:
        assert p["ok"], p["name"]
        assert _bits(p["numpy_array"]) == _bits(p["expected"]), p["name"]
        assert _bits(p["python_scalar"]) == _bits(p["expected"]), p["name"]
    names = {p["name"] for p in rep["probes"]}
    assert any("midpoint" in n for n in names)
    assert any("below_midpoint" in n for n in names)
    assert any("above_midpoint" in n for n in names)
    assert any(n.startswith("sub_neg") for n in names)
    assert any(n.startswith("div_neg") for n in names)


def test_subtract_divide_expectations_pinned_by_hand_not_by_the_oracle():
    """Independent hand derivations from exact rationals and significand parity.

    These do not call the module's oracle, so they cannot validate it against itself.
    """
    rep = check_subtract_divide_rounding()
    by = {p["name"]: p for p in rep["probes"]}
    tiny = 2.0 ** -1074
    hand = {
        # 1 - 2^-54 is the midpoint of [1-2^-53, 1]; 1.0 has significand 2^52 (EVEN)
        "sub_pos_midpoint_upper_even": 1.0,
        "sub_neg_midpoint_upper_even": -1.0,
        # (1+2^-52) - 2^-53 = 1 + 2^-53, midpoint of [1, 1+2^-52]; lower is EVEN.
        # This is the case that separates ties-to-even from ties-to-away for q > 0.
        "sub_pos_midpoint_lower_even": 1.0,
        "sub_neg_midpoint_lower_even": -1.0,
        # (1-2^-53) - 2^-54 = 1 - 1.5*2^-53; lower neighbour odd -> ties UP to 1-2^-52
        "sub_pos_midpoint_odd_up": 1.0 - 2.0 ** -52,
        "sub_neg_midpoint_odd_up": -(1.0 - 2.0 ** -52),
        # strictly below the midpoint -> the lower neighbour
        "sub_pos_below_midpoint": 1.0 - 2.0 ** -53,
        "sub_pos_above_midpoint": 1.0,
        # 1/(1-2^-53) = 1 + 2^-53 + 2^-106 + ... strictly ABOVE the midpoint -> 1+2^-52
        "div_pos_near_midpoint_above": 1.0 + 2.0 ** -52,
        "div_neg_near_midpoint_above": -(1.0 + 2.0 ** -52),
        "div_pos_one_third": float(Fraction(1, 3)),
        "div_neg_one_third": float(Fraction(-1, 3)),
        "div_exact_power_of_two": 0.5,
        # subnormal exact midpoints: 1.5*floor -> 2*floor (lower odd); 0.5*floor -> +0
        "div_subnormal_midpoint_ties_up": 2 * tiny,
        "div_subnormal_midpoint_ties_to_zero": 0.0,
        "div_subnormal_neg_midpoint_ties_up": -2 * tiny,
        "div_subnormal_neg_midpoint_ties_to_zero": -0.0,
    }
    for name, want in hand.items():
        assert name in by, f"missing probe {name}"
        assert _bits(by[name]["expected"]) == _bits(want), (
            f"{name}: expected {want!r} (bits {_bits(want)}), "
            f"got {by[name]['expected']!r}")
        assert _bits(by[name]["numpy_array"]) == _bits(want), name
    # the signed-zero cases must really distinguish +0.0 from -0.0
    assert _bits(by["div_subnormal_midpoint_ties_to_zero"]["numpy_array"]) == 0
    assert _bits(by["div_subnormal_neg_midpoint_ties_to_zero"]["numpy_array"]) == (1 << 63)


def test_normal_range_division_has_no_exact_midpoint_but_subnormal_does():
    """A derived structural fact, checked against the probe metadata.

    If a/b were an exact midpoint in the normal range, a = m*b would need a 54-bit
    significand and would not be representable.  Exact division midpoints therefore exist
    only where the spacing is clamped, i.e. in the subnormal range.
    """
    rep = check_subtract_divide_rounding()
    for p in rep["probes"]:
        if p["op"] != "divide":
            continue
        subnormal_inputs = (abs(p["a"]) < 2.2250738585072014e-308
                            or abs(p["b"]) < 2.2250738585072014e-308)
        if p["is_exact_midpoint"]:
            assert subnormal_inputs, f"{p['name']}: normal-range division midpoint is impossible"
        if "subnormal_midpoint" in p["name"]:
            assert p["is_exact_midpoint"] is True
    assert "54-bit" in rep["normal_range_division_has_no_exact_midpoint"]


def test_subtract_divide_probe_set_discriminates_every_wrong_mode():
    rep = check_subtract_divide_rounding()
    assert rep["n_discriminated_wrong_modes"] == 4
    for mode in ("toward_pos_inf", "toward_neg_inf", "toward_zero", "nearest_ties_away"):
        assert rep["discrimination"][mode], f"probe set does not catch {mode}"
    assert rep["positive_control_disagreements"] == 0
    # ties-to-away is the subtle one: it needs a midpoint whose LOWER neighbour is even
    away = rep["discrimination"]["nearest_ties_away"]
    assert any("lower_even" in n or "odd_up" in n or "ties_to_zero" in n for n in away)


def test_subtract_divide_gate_refuses_a_directed_environment(monkeypatch):
    def toward_zero(a, b, *args, **kwargs):
        aa = np.asarray(a, dtype=np.float64).ravel()
        bb = np.asarray(b, dtype=np.float64).ravel()
        vals = []
        for u, v in zip(aa, bb):
            q = Fraction(float(u)) - Fraction(float(v))
            f = float(q)
            if Fraction(f) == q:
                vals.append(f)
            elif q > 0:
                vals.append(f if Fraction(f) < q else math.nextafter(f, -math.inf))
            else:
                vals.append(f if Fraction(f) > q else math.nextafter(f, math.inf))
        return np.array(vals, dtype=np.float64)

    monkeypatch.setattr(env.np, "subtract", toward_zero)
    with pytest.raises(EnvironmentError) as ei:
        check_subtract_divide_rounding()
    assert "np.subtract/np.divide" in str(ei.value) and "refused" in str(ei.value)


def test_subtract_divide_gate_refuses_ties_to_away(monkeypatch):
    """A ties-to-away machine passes every nearest-ness test but must fail here."""
    real_sub, real_div = np.subtract, np.divide

    def away(a, b, *args, **kwargs):
        aa = np.asarray(a, dtype=np.float64).ravel()
        bb = np.asarray(b, dtype=np.float64).ravel()
        op = kwargs.pop("_op", None)
        vals = []
        for u, v in zip(aa, bb):
            q = Fraction(float(u)) - Fraction(float(v)) if op == "sub" else Fraction(float(u)) / Fraction(float(v))
            f = float(q)
            if Fraction(f) == q:
                vals.append(f)
                continue
            lo = f if Fraction(f) < q else math.nextafter(f, -math.inf)
            hi = f if Fraction(f) > q else math.nextafter(f, math.inf)
            if (q - Fraction(lo)) == (Fraction(hi) - q):
                vals.append(hi if abs(Fraction(hi)) > abs(Fraction(lo)) else lo)
            else:
                vals.append(lo if (q - Fraction(lo)) < (Fraction(hi) - q) else hi)
        return np.array(vals, dtype=np.float64)

    monkeypatch.setattr(env.np, "subtract", lambda a, b, *a_, **k: away(a, b, _op="sub"))
    monkeypatch.setattr(env.np, "divide", lambda a, b, *a_, **k: away(a, b, _op="div"))
    with pytest.raises(EnvironmentError):
        check_subtract_divide_rounding()


# ======================================================================
# 2.3  Fraction tie directions
# ======================================================================
def test_fraction_tie_directions_gate_passes_and_is_a_real_gate():
    rep = check_fraction_tie_directions()
    assert rep["n_wrong_direction"] == 0
    assert rep["n_cases"] >= 50
    assert rep["covers_positive_and_negative"]
    assert rep["covers_normal_and_subnormal_boundary"]
    assert rep["covers_even_and_odd_significand_midpoints"]
    assert rep["n_cases_that_discriminate_ties_to_away"] > 0, (
        "a case set that ties-to-away also satisfies cannot gate the tie rule")
    assert "equidistant" in rep["basis"]
    names = {d["name"] for d in rep["details"]}
    assert any("even_sig" in n for n in names)
    assert any("odd_sig" in n for n in names)
    assert any(n.startswith("neg_") for n in names)
    assert any("subnormal" in n for n in names)
    assert "smallest_normal_boundary_ties_up" in names


def test_fraction_tie_directions_pinned_by_hand():
    """Hand-derived directions, including the reversed parity at the subnormal floor."""
    rep = check_fraction_tie_directions()
    by = {d["name"]: d for d in rep["details"]}
    floor = 2.0 ** -1074
    # normal range: base = 2^e has significand 2^52 (even), base+ulp odd, base+2ulp even
    for e in (0, 1, 52, -53):
        base = 2.0 ** e
        ulp = 2.0 ** max(e - 52, -1074)
        assert by[f"pos_even_sig_midpoint_e{e}_down"]["got"] == base
        assert by[f"pos_odd_sig_midpoint_e{e}_up"]["got"] == base + 2 * ulp
        assert by[f"neg_even_sig_midpoint_e{e}_down"]["got"] == -base
        assert by[f"neg_odd_sig_midpoint_e{e}_up"]["got"] == -(base + 2 * ulp)
    # at the floor the parity reverses: 1.5*floor ties UP, 2.5*floor ties DOWN
    assert by["subnormal_floor_1p5_ties_up"]["got"] == 2 * floor
    assert by["subnormal_floor_2p5_ties_down"]["got"] == 2 * floor
    assert by["subnormal_floor_neg_1p5_ties_up"]["got"] == -2 * floor
    assert by["subnormal_floor_neg_2p5_ties_down"]["got"] == -2 * floor
    assert by["subnormal_half_floor_ties_to_zero"]["got"] == 0.0
    # across the subnormal/normal boundary the largest subnormal is ODD, smallest normal
    # EVEN, so their midpoint ties UP to the smallest normal
    assert by["smallest_normal_boundary_ties_up"]["got"] == 2.2250738585072014e-308
    # Which cases actually separate ties-to-even from ties-to-away?  For a POSITIVE q,
    # ties-to-away always picks the larger magnitude.  At an "odd_sig" midpoint the even
    # neighbour IS the larger one, so the two rules AGREE there; they differ only at an
    # "even_sig" midpoint, where ties-to-even picks the smaller magnitude.  Asserting that
    # odd_sig discriminates would be wrong -- an earlier draft of this test did.
    assert by["pos_even_sig_midpoint_e0_down"]["discriminates_ties_to_away"] is True
    assert by["pos_odd_sig_midpoint_e0_up"]["discriminates_ties_to_away"] is False
    assert by["neg_even_sig_midpoint_e0_down"]["discriminates_ties_to_away"] is True
    assert by["neg_odd_sig_midpoint_e0_up"]["discriminates_ties_to_away"] is False
    # the subnormal floor cases: 1.5*floor ties UP (away agrees), 2.5*floor ties DOWN
    # (away disagrees), and half-floor ties to zero (away disagrees)
    assert by["subnormal_floor_2p5_ties_down"]["discriminates_ties_to_away"] is True
    assert by["subnormal_half_floor_ties_to_zero"]["discriminates_ties_to_away"] is True


def test_fraction_tie_gate_would_reject_a_ties_to_away_conversion():
    """Show the gate is discriminating by evaluating the away rule on every case."""
    from research.joint_w_m_optimization.stage3b_r1_4_1.environment import (
        _round_exact, _tie_direction_cases,
    )
    n_differ = 0
    for name, q, expected in _tie_direction_cases():
        away = _round_exact(q, "nearest_ties_away")
        if Fraction(away) != expected:
            n_differ += 1
    assert n_differ > 0
    rep = check_fraction_tie_directions()
    assert rep["n_cases_that_discriminate_ties_to_away"] == n_differ


# ======================================================================
# the combined contract, and history protection
# ======================================================================
def test_contract_embeds_r14_and_is_json_serialisable(contract):
    assert contract.certifiable is True
    assert contract.failures == ()
    assert contract.r14 is not None and contract.r14.certifiable is True
    d = contract.as_dict()
    assert d["r1_4"]["certifiable"] is True
    assert d["platform_gate"]["all_supported"] is True
    assert d["subtract_divide"]["n_failed"] == 0
    assert d["fraction_tie_directions"]["n_wrong_direction"] == 0
    json.dumps(d)


def test_r141_preserves_r14_numbers_exactly(contract):
    """R1.4.1 adds refusals, never new arithmetic.  Every numeric field must match.

    The inner route must be aligned explicitly.  R1.4 defaults to
    ``allow_exact_enumeration=True`` while R1.4.1 defaults to ``False`` (the measured
    3028x cost decision).  At B <= 8 both routes are exact and give the SAME ``J*``, but
    when the optimum is tied they can return DIFFERENT equally-optimal sequences -- the
    enumeration picks the first in product order, the sweep picks by its own
    parametrisation.  Comparing symbols across different routes would therefore be
    testing tie-breaking, not numeric preservation.
    """
    seg = Segmentation.from_lengths([1] * 8)
    x = lfm_reference(8, 8e-6, 10e6)
    for seed in SEEDS.values():
        y, _, _ = h1_record(8, 40, snr_db=6.0, mode="samplewise", seed=seed)
        a = certified_bnb_r1_4(y, x, seg, GainModel.COMPLEX,
                               allow_exact_enumeration=False, contract=contract.r14)
        b = certified_bnb_r1_4_1(y, x, seg, GainModel.COMPLEX,
                                 allow_exact_enumeration=False, contract=contract)
        assert b.k == a.k
        assert b.explained_exact == a.explained_exact
        assert b.explained == a.r13.explained
        assert b.explained_abs_err == a.explained_abs_err
        assert b.status == a.status and b.safety_level == a.safety_level
        assert np.array_equal(b.symbols, a.symbols)
        assert b.gain == a.gain and b.gain_gauged == a.gain_gauged
        assert b.residual_lo == a.residual_lo and b.residual_hi == a.residual_hi
        assert b.r13.y_norm2_lo == a.r13.y_norm2_lo
        assert b.r13.y_norm2_hi == a.r13.y_norm2_hi
        assert b.tied_ks == a.tied_ks
        # and across routes the STATISTIC is still identical, even if the sequence is not
        c = certified_bnb_r1_4(y, x, seg, GainModel.COMPLEX,
                               allow_exact_enumeration=True, contract=contract.r14)
        assert c.explained_exact == b.explained_exact
        assert c.k == b.k


def test_r141_refuses_a_failed_contract_without_reaching_r14(monkeypatch, contract):
    bad = run_environment_contract(strict=False)
    bad.certifiable = False
    bad.failures = ("platform_gate: simulated ARM64",)
    called = []

    def spy(*a, **k):
        called.append(True)
        raise AssertionError("R1.4 must not be reached when the R1.4.1 contract failed")

    monkeypatch.setattr(r141cert, "certified_bnb_r1_4", spy)
    seg = Segmentation.from_lengths([1] * 8)
    x = lfm_reference(8, 8e-6, 10e6)
    y, _, _ = h1_record(8, 40, snr_db=6.0, mode="samplewise", seed=SEEDS["a"])
    with pytest.raises(EnvironmentError):
        certified_bnb_r1_4_1(y, x, seg, GainModel.COMPLEX, contract=bad)
    assert not called


def test_r14_and_earlier_files_are_untouched():
    """R1.4.1 must wrap, not patch.  Check the R1.4 sources still say what they said."""
    src = (R14_DIR / "environment.py").read_text(encoding="utf-8")
    # R1.4 recorded the machine but did NOT gate on it -- that is the gap R1.4.1 closes
    assert "SUPPORTED_MACHINES" not in src
    assert '"machine": platform.machine()' in src
    assert "np.subtract" not in src and "np.divide" not in src
    r141 = (R141_DIR / "environment.py").read_text(encoding="utf-8")
    assert "SUPPORTED_MACHINES" in r141 and "np.subtract" in r141
    # R1.3's nearest-rounded explained_abs_err must still be there (R1.4 wrapped it)
    r13 = (R14_DIR.parent / "stage3b_r1_3" / "exact_rational.py").read_text(encoding="utf-8")
    assert '"explained_abs_err": float(explained_err)' in r13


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