"""Stage 4B-R1-Fix tests: Newcombe Method 10 mathematical correctness, continuity
correction, degenerate handling, coverage, joint-72 Holm, and checkpoint integrity.

These are INDEPENDENT mathematical tests (not merely re-running the existing suite):
* Table III of Newcombe (1998) is reproduced to 4-decimal rounding for both Method 8
  (uncorrected) and Method 10 (continuity-corrected);
* the continuity correction is unit-tested directly against its count-scale definition;
* degenerate / boundary tables are checked for finiteness, [-1,1] bounds and point-estimate
  containment;
* a fast coverage simulation confirms Method 10 >= Method 8 and Wald's boundary failure;
* the joint 72-item Holm sensitivity analysis is checked;
* the checkpoint SHA256 audit confirms the frozen Stage 4B artefacts are unmodified.
"""
from __future__ import annotations

import math

import numpy as np
import pytest

from research.joint_w_m_optimization.stage4b_detection_r1 import paired_stats as PS
from research.joint_w_m_optimization.stage4b_detection_r1 import comparisons as CP
from research.joint_w_m_optimization.stage4b_detection_r1 import coverage_simulation as CS

# (e, f, g, h, M8_lo, M8_hi, M10_lo, M10_hi) -- Newcombe 1998 Table III (4 dp)
TABLE_III = [
    (36, 12, 2, 0, 0.0569, 0.3404, 0.0569, 0.3404),
    (20, 12, 2, 16, 0.0618, 0.3242, 0.0562, 0.3292),
    (18, 12, 2, 18, 0.0618, 0.3239, 0.0562, 0.3290),
    (36, 14, 0, 0, 0.1528, 0.4167, 0.1528, 0.4167),
    (35, 14, 0, 1, 0.1573, 0.4149, 0.1461, 0.4175),
    (18, 14, 0, 18, 0.1504, 0.3910, 0.1441, 0.3963),
    (2, 97, 1, 0, 0.8721, 0.9854, 0.8721, 0.9854),
    (0, 29, 1, 0, 0.6666, 0.9882, 0.6666, 0.9882),
    (2, 98, 0, 0, 0.9178, 0.9945, 0.9178, 0.9945),
    (1, 98, 0, 1, 0.9174, 0.9916, 0.9171, 0.9916),
    (0, 30, 0, 0, 0.8395, 1.0, 0.8395, 1.0),
    (54, 0, 0, 0, -0.0664, 0.0664, -0.0664, 0.0664),
    (53, 0, 0, 1, -0.0640, 0.0640, -0.0729, 0.0729),
    (30, 0, 0, 24, -0.0074, 0.0074, -0.0358, 0.0358),
    (29, 0, 0, 25, -0.0049, 0.0049, -0.0354, 0.0354),
    (28, 0, 0, 26, -0.0025, 0.0025, -0.0352, 0.0352),
    (27, 0, 0, 27, 0.0, 0.0, -0.0351, 0.0351),   # M8 zero-width; M10 finite
]
TOL = 5e-4   # paper rounds to 4 decimal places


@pytest.mark.parametrize("e,f,g,h,m8l,m8h,m10l,m10h", TABLE_III)
def test_table_iii_method8(e, f, g, h, m8l, m8h, m10l, m10h):
    r = PS.newcombe_paired_score_ci(e, f, g, h, continuity_correction=False)
    assert r["lo"] == pytest.approx(m8l, abs=TOL)
    assert r["hi"] == pytest.approx(m8h, abs=TOL)


@pytest.mark.parametrize("e,f,g,h,m8l,m8h,m10l,m10h", TABLE_III)
def test_table_iii_method10(e, f, g, h, m8l, m8h, m10l, m10h):
    r = PS.newcombe_paired_score_ci(e, f, g, h, continuity_correction=True)
    assert r["lo"] == pytest.approx(m10l, abs=TOL)
    assert r["hi"] == pytest.approx(m10h, abs=TOL)


# ----------------------------------------------------------------------
# continuity correction: direct unit tests (guard against future regression)
# ----------------------------------------------------------------------
def _phi_expected(e, f, g, h, corrected):
    n = e + f + g + h
    den = math.sqrt((e + f) * (g + h) * (e + g) * (f + h))
    if den == 0:
        return 0.0
    num = e * h - f * g
    if corrected and num > 0:
        num = max(num - n / 2.0, 0.0)
    return num / den


@pytest.mark.parametrize("e,f,g,h", [
    (20, 12, 2, 16), (27, 0, 0, 27), (35, 14, 0, 1), (36, 12, 2, 0),
    (10, 5, 5, 80), (5, 20, 20, 5), (50, 0, 0, 50), (1, 98, 0, 1),
])
def test_phi_correction_formula(e, f, g, h):
    r10 = PS.newcombe_paired_score_ci(e, f, g, h, continuity_correction=True)
    r8 = PS.newcombe_paired_score_ci(e, f, g, h, continuity_correction=False)
    assert r10["phi"] == pytest.approx(_phi_expected(e, f, g, h, True), abs=1e-12)
    assert r8["phi"] == pytest.approx(_phi_expected(e, f, g, h, False), abs=1e-12)
    assert r10["phi_raw"] == pytest.approx(r8["phi"], abs=1e-12)


def test_correction_applied_only_when_eh_gt_fg():
    # eh > fg -> correction applied, phi reduced
    r = PS.newcombe_paired_score_ci(20, 12, 2, 16)   # eh=320 > fg=24
    assert r["phi_correction_applied"] is True
    assert r["phi"] < r["phi_raw"]
    # eh < fg -> NO correction, phi unchanged
    r = PS.newcombe_paired_score_ci(36, 12, 2, 0)    # eh=0 < fg=24
    assert r["phi_correction_applied"] is False
    assert r["phi"] == r["phi_raw"]
    # eh == fg -> NO correction (strict >)
    r = PS.newcombe_paired_score_ci(10, 5, 5, 10)    # eh=100 == fg=25? no: 10*10=100, 5*5=25
    # use a genuine eh==fg case: e=4,f=2,g=2,h=1 -> eh=4, fg=4
    r = PS.newcombe_paired_score_ci(4, 2, 2, 1)
    assert r["phi_correction_applied"] is False
    assert r["phi"] == r["phi_raw"]


def test_correction_is_count_scale_n_over_2():
    # n=50, eh-fg=296 -> corrected numerator 296-25=271 (NOT a probability-scale subtraction)
    e, f, g, h = 20, 12, 2, 16
    n = e + f + g + h
    den = math.sqrt((e + f) * (g + h) * (e + g) * (f + h))
    r = PS.newcombe_paired_score_ci(e, f, g, h)
    assert r["phi"] == pytest.approx((e * h - f * g - n / 2.0) / den, abs=1e-12)
    assert n / 2.0 == 25.0


def test_method10_wider_than_method8_when_corrected():
    # positive association: correction lowers phi -> wider interval
    for cells in [(20, 12, 2, 16), (27, 0, 0, 27), (35, 14, 0, 1), (53, 0, 0, 1)]:
        r10 = PS.newcombe_paired_score_ci(*cells, continuity_correction=True)
        r8 = PS.newcombe_paired_score_ci(*cells, continuity_correction=False)
        assert (r10["hi"] - r10["lo"]) >= (r8["hi"] - r8["lo"]) - 1e-12


def test_method10_equals_method8_when_no_correction():
    for cells in [(36, 12, 2, 0), (2, 97, 1, 0), (0, 29, 1, 0), (20, 20, 20, 20)]:
        r10 = PS.newcombe_paired_score_ci(*cells, continuity_correction=True)
        r8 = PS.newcombe_paired_score_ci(*cells, continuity_correction=False)
        assert r10["lo"] == pytest.approx(r8["lo"], abs=1e-12)
        assert r10["hi"] == pytest.approx(r8["hi"], abs=1e-12)


# ----------------------------------------------------------------------
# degenerate / boundary cases
# ----------------------------------------------------------------------
def test_key_zwi_case_27_0_0_27():
    r8 = PS.newcombe_paired_score_ci(27, 0, 0, 27, continuity_correction=False)
    r10 = PS.newcombe_paired_score_ci(27, 0, 0, 27, continuity_correction=True)
    assert r8["hi"] - r8["lo"] == pytest.approx(0.0, abs=1e-9)   # Method 8 ZWI
    assert r10["hi"] - r10["lo"] > 0.05                          # Method 10 finite
    assert r10["lo"] == pytest.approx(-0.0351, abs=TOL)
    assert r10["hi"] == pytest.approx(0.0351, abs=TOL)


def test_all_detect():
    r = PS.newcombe_paired_score_ci(100, 0, 0, 0)
    assert math.isfinite(r["lo"]) and math.isfinite(r["hi"])
    assert r["lo"] <= 0.0 <= r["hi"]
    assert -1.0 <= r["lo"] and r["hi"] <= 1.0
    assert r["degenerate"] is True   # zero marginals -> phi=0


def test_all_miss():
    r = PS.newcombe_paired_score_ci(0, 0, 0, 100)
    assert math.isfinite(r["lo"]) and math.isfinite(r["hi"])
    assert r["lo"] <= 0.0 <= r["hi"]
    assert r["degenerate"] is True


def test_identical_all_detect_and_all_miss_no_nan():
    for cells in [(100, 0, 0, 0), (0, 0, 0, 100), (50, 0, 0, 50), (0, 50, 50, 0)]:
        r = PS.newcombe_paired_score_ci(*cells)
        assert math.isfinite(r["lo"]) and math.isfinite(r["hi"])
        assert not math.isnan(r["phi"])
        assert r["lo"] <= r["diff"] <= r["hi"]


def test_only_A_only_discordant():
    r = PS.newcombe_paired_score_ci(80, 15, 0, 5)   # g=0, f>0
    assert r["diff"] == pytest.approx(15 / 100)
    assert r["lo"] <= r["diff"] <= r["hi"]
    assert math.isfinite(r["lo"]) and math.isfinite(r["hi"])


def test_only_B_only_discordant():
    r = PS.newcombe_paired_score_ci(80, 0, 15, 5)   # f=0, g>0
    assert r["diff"] == pytest.approx(-15 / 100)
    assert r["lo"] <= r["diff"] <= r["hi"]


def test_zero_marginal_phi_zero():
    # g+h=0 -> denominator zero -> phi=0
    r = PS.newcombe_paired_score_ci(36, 14, 0, 0)
    assert r["phi"] == 0.0 and r["degenerate"] is True
    assert math.isfinite(r["lo"]) and math.isfinite(r["hi"])


def test_correlation_sign():
    pos = PS.newcombe_paired_score_ci(60, 5, 5, 30)    # eh=1800 > fg=25
    neg = PS.newcombe_paired_score_ci(20, 30, 30, 20)  # eh=400 < fg=900
    zero = PS.newcombe_paired_score_ci(25, 25, 25, 25)  # eh=625 == fg=625
    assert pos["phi_raw"] > 0
    assert neg["phi_raw"] < 0
    assert zero["phi_raw"] == pytest.approx(0.0, abs=1e-12)


def test_ci_properties_random_tables():
    rng = np.random.default_rng(42)
    for _ in range(300):
        probs = rng.dirichlet([2, 1, 1, 2])
        e, f, g, h = rng.multinomial(80, probs)
        r = PS.newcombe_paired_score_ci(int(e), int(f), int(g), int(h))
        assert math.isfinite(r["lo"]) and math.isfinite(r["hi"])
        assert -1.0 <= r["lo"] <= r["hi"] <= 1.0
        assert r["lo"] - 1e-12 <= r["diff"] <= r["hi"] + 1e-12
        assert -1.0 <= r["phi"] <= 1.0


def test_n_zero_trivial():
    r = PS.newcombe_paired_score_ci(0, 0, 0, 0)
    assert r["lo"] == -1.0 and r["hi"] == 1.0 and r["degenerate"] is True


# ----------------------------------------------------------------------
# fast coverage sanity (independent of the full simulation script)
# ----------------------------------------------------------------------
def test_coverage_method10_ge_method8_and_wald_boundary_failure():
    rng = np.random.default_rng(7)
    # near-saturation, small n: Wald collapses, score methods hold
    probs = np.array([0.99, 0.005, 0.004, 0.001])
    delta = probs[1] - probs[2]
    n, trials = 60, 3000
    cov = {"m10": 0, "m8": 0, "wald": 0}
    for _ in range(trials):
        e, f, g, h = (int(x) for x in rng.multinomial(n, probs))
        m10 = PS.newcombe_paired_score_ci(e, f, g, h, continuity_correction=True)
        m8 = PS.newcombe_paired_score_ci(e, f, g, h, continuity_correction=False)
        wd = PS.wald_paired_ci(f, g, n)
        for k, ci in (("m10", m10), ("m8", m8), ("wald", wd)):
            cov[k] += ci["lo"] <= delta <= ci["hi"]
    assert cov["m10"] >= cov["m8"]
    assert cov["m10"] / trials > 0.95
    assert cov["wald"] / trials < 0.70   # Wald catastrophic at this boundary


# ----------------------------------------------------------------------
# joint 72-item Holm sensitivity analysis
# ----------------------------------------------------------------------
@pytest.fixture(scope="module")
def comp():
    from research.joint_w_m_optimization.stage4b_detection import protocol as P
    import json
    proto = P.load_frozen_protocol()
    stored = json.loads((P.RESULTS_DIR / "stage4b_analysis.json").read_text(encoding="utf-8"))
    return CP.build_comparisons(proto, stored, target="0.05")


def test_joint72_present_and_counts(comp):
    j = comp["joint_72"]
    assert j["n_comparisons"] == 72
    assert j["n_significant_raw"] == 25
    assert j["n_significant_holm_joint72"] == 21
    # joint correction is at least as stringent as the per-family corrections
    assert j["n_significant_holm_joint72"] <= j["per_family"]["glrt_T_vs_matched_filter"]["n_significant_holm_36"]


def test_joint72_adjusted_ge_family_adjusted(comp):
    for key, fam in comp["families"].items():
        for r in fam["rows"]:
            assert r["holm_adjusted_p_joint72"] >= r["holm_adjusted_p"] - 1e-12
            assert r["holm_adjusted_p"] >= r["mcnemar_exact_p"] - 1e-12
            if r["significant_joint72"]:
                assert r["significant_holm"]   # joint rejection implies family rejection


def test_energy_all_ci_span_zero_after_fix(comp):
    fam = comp["families"]["glrt_T_vs_energy_detector"]
    assert fam["n_significant_raw"] == 0 and fam["n_significant_holm"] == 0
    # the continuity correction resolves the former M16_N80/+2dB boundary disagreement
    for r in fam["rows"]:
        assert r["ci_newcombe"][0] <= 0 <= r["ci_newcombe"][1]


# ----------------------------------------------------------------------
# checkpoint SHA256 audit (frozen Stage 4B artefacts unmodified)
# ----------------------------------------------------------------------
def test_checkpoint_audit_all_unmodified():
    from research.joint_w_m_optimization.stage4b_detection_r1 import checkpoint_audit as CA
    r = CA.audit_checkpoints(write=False)
    assert r["n_files"] == 363
    assert r["n_modified"] == 0
    assert r["n_missing_in_baseline"] == 0
    assert r["all_unmodified"] is True
    # binary checkpoints are never line-ending normalized
    for e in r["entries"]:
        if e["category"] != "frozen_artifact":
            assert e["crlf_checkout"] is False
            assert e["sha256"] == e["sha256_compared"]