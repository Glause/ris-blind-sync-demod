"""Stage 4B-R1 tests: stratification integrity, paired statistics, Holm, frozen thresholds,
and deterministic rebuild from the existing checkpoints.

These tests read the frozen Stage 4B checkpoints / analysis (no re-running of the
experiment).  The statistical helpers (Newcombe score CI, Holm, exact McNemar, Wilson) are
additionally validated by simulation and closed-form examples.
"""
from __future__ import annotations

import json
import math

import numpy as np
import pytest

from research.joint_w_m_optimization.stage4_detection_r1.baselines import DETECTOR_NAMES
from research.joint_w_m_optimization.stage4_detection_r1.threshold_calibration import (
    calibrate_threshold,
)
from research.joint_w_m_optimization.stage4b_detection import protocol as P
from research.joint_w_m_optimization.stage4b_detection_r1 import comparisons as CP
from research.joint_w_m_optimization.stage4b_detection_r1 import paired_stats as PS
from research.joint_w_m_optimization.stage4b_detection_r1 import stratified as ST

MODES = ST.MODES
GLRT = "glrt_T"


@pytest.fixture(scope="module")
def proto():
    return P.load_frozen_protocol()


@pytest.fixture(scope="module")
def stored():
    return json.loads((P.RESULTS_DIR / "stage4b_analysis.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def strat(proto, stored):
    return ST.stratified_analysis(proto, stored)


@pytest.fixture(scope="module")
def comp(proto, stored):
    return CP.build_comparisons(proto, stored, target="0.05")


# ----------------------------------------------------------------------
# paired statistics: closed-form + simulation
# ----------------------------------------------------------------------
def test_wilson_interval_endpoints():
    lo, hi = PS.wilson_score_interval(0, 100)
    assert lo == 0.0 and 0.0 < hi < 0.05
    lo, hi = PS.wilson_score_interval(100, 100)
    assert hi == 1.0 and 0.95 < lo < 1.0
    lo, hi = PS.wilson_score_interval(50, 100)
    assert lo < 0.5 < hi


def test_mcnemar_exact_known():
    assert PS.mcnemar_exact_p(0, 0) == 1.0
    assert PS.mcnemar_exact_p(13, 19) == pytest.approx(0.3771, abs=1e-3)
    assert PS.mcnemar_exact_p(588, 15) < 1e-6
    # symmetry
    assert PS.mcnemar_exact_p(10, 3) == pytest.approx(PS.mcnemar_exact_p(3, 10))


def test_newcombe_degenerate_finite_not_zero_width():
    # both detectors saturated: b=c=0 -> Wald zero-width, Newcombe finite
    nc = PS.newcombe_paired_score_ci(1500, 0, 0, 0)
    wd = PS.wald_paired_ci(0, 0, 1500)
    assert wd["lo"] == wd["hi"] == 0.0 and wd["zero_width"]
    assert nc["lo"] < 0 < nc["hi"]
    assert nc["hi"] - nc["lo"] > 0
    assert nc["diff"] == 0.0


def test_newcombe_contains_diff_and_bounded():
    for cells in [(100, 30, 10, 60), (50, 0, 0, 50), (0, 0, 0, 100), (10, 5, 5, 80)]:
        nc = PS.newcombe_paired_score_ci(*cells)
        assert -1.0 <= nc["lo"] <= nc["diff"] <= nc["hi"] <= 1.0


def test_newcombe_coverage_simulation():
    rng = np.random.default_rng(20261121)
    probs = np.array([0.66, 0.04, 0.02, 0.28])
    delta = probs[1] - probs[2]
    n, trials = 360, 1500
    cov_nc = cov_wd = 0
    for _ in range(trials):
        n11, n10, n01, n00 = rng.multinomial(n, probs)
        nc = PS.newcombe_paired_score_ci(n11, n10, n01, n00)
        wd = PS.wald_paired_ci(n10, n01, n)
        cov_nc += nc["lo"] <= delta <= nc["hi"]
        cov_wd += wd["lo"] <= delta <= wd["hi"]
    # Newcombe coverage near nominal 0.95 (allow Monte Carlo slack)
    assert 0.92 <= cov_nc / trials <= 0.99
    assert cov_nc >= cov_wd - 30   # not materially worse than Wald


def test_paired_comparison_requires_same_records():
    with pytest.raises(ValueError):
        PS.paired_comparison(np.ones(10, bool), np.ones(9, bool))


def test_paired_comparison_counts():
    a = np.array([1, 1, 1, 1, 0, 0], bool)
    b = np.array([1, 1, 0, 0, 1, 0], bool)
    r = PS.paired_comparison(a, b)
    assert r["b_A_only"] == 2 and r["c_B_only"] == 1
    assert r["n_both_detect"] == 2 and r["n_both_miss"] == 1
    assert r["p_d_diff"] == pytest.approx((2 - 1) / 6)
    assert r["ci_method_recommended"].startswith("newcombe")


# ----------------------------------------------------------------------
# Holm correction
# ----------------------------------------------------------------------
def test_holm_classic_example():
    h = PS.holm_correction([0.01, 0.04, 0.03, 0.002], 0.05)
    assert h["adjusted"] == pytest.approx([0.03, 0.06, 0.06, 0.008])
    assert h["reject"] == [True, False, False, True]
    assert h["n_reject_raw"] == 4 and h["n_reject_holm"] == 2


def test_holm_adjusted_ge_raw_and_bounded():
    rng = np.random.default_rng(7)
    p = rng.uniform(0, 1, 50).tolist()
    h = PS.holm_correction(p, 0.05)
    for raw, adj in zip(p, h["adjusted"]):
        assert adj >= raw - 1e-12 and adj <= 1.0
    # adjusted p-values monotone non-decreasing in sorted raw order
    order = np.argsort(p)
    adj_sorted = np.array(h["adjusted"])[order]
    assert np.all(np.diff(adj_sorted) >= -1e-12)


def test_holm_never_more_rejections_than_raw():
    rng = np.random.default_rng(11)
    for _ in range(20):
        p = rng.uniform(0, 0.2, 30).tolist()
        h = PS.holm_correction(p, 0.05)
        assert h["n_reject_holm"] <= h["n_reject_raw"]


# ----------------------------------------------------------------------
# stratification integrity (Task B / F)
# ----------------------------------------------------------------------
def test_stratified_all_modes_present_every_cell(strat, proto):
    for gk, per_snr in strat["strata"].items():
        for snr in proto["snrs_db"]:
            cell = per_snr[str(snr)]
            assert set(cell.keys()) == set(MODES), f"{gk}/{snr} missing modes"


def test_stratified_sample_conservation(strat):
    assert strat["sample_conservation_all_ok"] is True
    for c in strat["sample_conservation"]:
        assert c["ok"], c


def test_stratified_per_mode_sample_counts(strat, proto):
    for gk, per_snr in strat["strata"].items():
        M = int(gk.split("_")[0][1:])
        expect = 250 if M == 32 else 60
        for snr in proto["snrs_db"]:
            for mode in MODES:
                assert per_snr[str(snr)][mode]["n"] == expect


def test_stratified_pd_sums_to_aggregate(strat, stored, proto):
    """Sum of per-mode detection counts must equal the aggregate (same data/thresholds)."""
    for gk, per_snr in strat["strata"].items():
        g = stored["geometries"][gk]
        for snr in proto["snrs_db"]:
            for det in DETECTOR_NAMES:
                mode_sum = sum(per_snr[str(snr)][m]["detection"][det]["n_detections"]
                               for m in MODES)
                agg = g["p_d"][det]["0.05"][str(snr)]["n_detections"]
                assert mode_sum == agg, f"{gk}/{snr}/{det}: {mode_sum} != {agg}"


def test_stratified_uses_frozen_thresholds_not_recalibrated(strat, stored, proto):
    """The stratified detection must reproduce the aggregate exactly, which is only true
    if it uses the SAME frozen H0-calibrated thresholds (no per-mode recalibration)."""
    assert "NOT recalibrated per mode" in strat["threshold_source"]
    # re-derive each detector threshold from H0 calib and confirm it equals the stored eta
    from research.joint_w_m_optimization.stage4b_detection_r1.stratified import load_h1
    from research.joint_w_m_optimization.stage4b_detection.campaign import CKPT_DIR, block_specs
    # calib stats per geometry
    calib = {}
    for bid, kind, M, N, recs in block_specs(proto):
        if kind != "h0calib":
            continue
        gk = P.geom_key(M, N)
        with np.load(CKPT_DIR / f"{bid}.npz", allow_pickle=False) as z:
            calib.setdefault(gk, []).append(z["stats"])
    for gk, parts in calib.items():
        cs = np.concatenate(parts, axis=0)
        for di, det in enumerate(DETECTOR_NAMES):
            cal = calibrate_threshold(cs[:, di], 0.05, confidence=proto["confidence"])
            assert cal["eta"] == stored["geometries"][gk]["calibration"][det]["0.05"]["per_cell"]["eta"]


def test_stratified_recovery_fields_present(strat, proto):
    for gk, per_snr in strat["strata"].items():
        for snr in proto["snrs_db"]:
            for mode in MODES:
                r = per_snr[str(snr)][mode]["recovery_glrt_T"]
                for key in ("delay_accuracy", "delay_mae", "mean_ser_gauge_aligned",
                            "whole_frame_recovery_rate", "joint_success_rate",
                            "conditional_on_detection"):
                    assert key in r
                # joint <= whole-frame and <= detection rate
                assert r["joint_success_rate"] <= r["whole_frame_recovery_rate"] + 1e-12


# ----------------------------------------------------------------------
# comparisons + Holm (Task C / F)
# ----------------------------------------------------------------------
def test_comparisons_holm_not_more_than_raw(comp):
    for key, fam in comp["families"].items():
        assert fam["n_significant_holm"] <= fam["n_significant_raw"]
        assert fam["n_comparisons"] == 36
        for r in fam["rows"]:
            assert r["holm_adjusted_p"] >= r["mcnemar_exact_p"] - 1e-12
            assert r["ci_newcombe"][0] <= r["p_d_diff"] <= r["ci_newcombe"][1]


def test_comparisons_energy_no_significance(comp):
    fam = comp["families"]["glrt_T_vs_energy_detector"]
    assert fam["n_significant_raw"] == 0
    assert fam["n_significant_holm"] == 0
    # The exact McNemar test (the reported significance criterion) rejects nowhere.
    # The Newcombe score CI need not agree with the exact test at the boundary when
    # discordant pairs are few: exactly one cell (M16_N80/+2dB, b/c=7/1) has a score CI
    # that barely excludes 0 while McNemar p=0.070 does not reject.  This is a known
    # score-CI vs exact-test boundary effect, not a significant detection difference.
    exclude = [r for r in fam["rows"] if not (r["ci_newcombe"][0] <= 0 <= r["ci_newcombe"][1])]
    assert len(exclude) <= 1
    for r in exclude:
        assert r["mcnemar_exact_p"] > 0.05      # CI excludes 0 but test does not reject
        assert r["significant_holm"] is False
    # the vast majority of CIs span 0
    assert len(exclude) <= 1


def test_comparisons_mf_holm_reduces(comp):
    fam = comp["families"]["glrt_T_vs_matched_filter"]
    assert fam["n_significant_raw"] == 25
    assert fam["n_significant_holm"] == 23


# ----------------------------------------------------------------------
# deterministic rebuild (Task F)
# ----------------------------------------------------------------------
def test_stratified_deterministic(proto, stored, strat):
    again = ST.stratified_analysis(proto, stored)
    assert json.dumps(again, sort_keys=True) == json.dumps(strat, sort_keys=True)


def test_comparisons_deterministic(proto, stored, comp):
    again = CP.build_comparisons(proto, stored, target="0.05")
    assert json.dumps(again, sort_keys=True) == json.dumps(comp, sort_keys=True)


def test_audit_rebuild_matches_stored(stored):
    from research.joint_w_m_optimization.stage4b_detection import analysis as A
    rebuilt = A.run_analysis(write=False)
    assert json.dumps(rebuilt, sort_keys=True) == json.dumps(stored, sort_keys=True)