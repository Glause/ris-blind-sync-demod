"""Stage 4B tests: protocol freezing, checkpoint/resume, calibration ranks, paired
comparison, and a tiny end-to-end campaign + analysis.

The end-to-end tests run a **tiny** pre-registered protocol in a temporary directory (via
monkeypatch), so they never touch the real frozen protocol or the real campaign
checkpoints.  The real M=320 solve is exercised only by the benchmark script, not here;
the benchmark harness is tested at small M.
"""
from __future__ import annotations

import ast
import inspect
import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest

from research.joint_w_m_optimization.stage4_detection_r1.baselines import DETECTOR_NAMES
from research.joint_w_m_optimization.stage4_detection_r1.threshold_calibration import (
    INSUFFICIENT_CALIBRATION, VALID, choose_tolerance_rank, minimum_calibration_n,
)
from research.joint_w_m_optimization.stage4b_detection import analysis as A
from research.joint_w_m_optimization.stage4b_detection import benchmark_m320 as BM
from research.joint_w_m_optimization.stage4b_detection import campaign as C
from research.joint_w_m_optimization.stage4b_detection import protocol as P


# ----------------------------------------------------------------------
# protocol
# ----------------------------------------------------------------------
def test_real_protocol_seeds_unique_and_disjoint():
    seeds = P.all_seeds_flat()
    assert len(seeds) == len(set(seeds)), "62640+ seeds must be globally unique"
    assert len(seeds) == 62652
    assert all(0 <= s < 2 ** 63 for s in seeds), "seeds must fit int64"
    for M, N in P.GEOMETRIES:
        cal = {s for s, _ in P.iter_h0(M, N, "h0calib")}
        test = {s for s, _ in P.iter_h0(M, N, "h0test")}
        h1 = {s for s, _, _, _ in P.iter_h1(M, N)}
        assert not (cal & test) and not (cal & h1) and not (test & h1)


def test_seed_derivation_is_deterministic_and_not_hash():
    a = P.seed_for("stage4b", "h1", 8, 24, "samplewise", 0.0, 3)
    b = P.seed_for("stage4b", "h1", 8, 24, "samplewise", 0.0, 3)
    assert a == b
    assert a != P.seed_for("stage4b", "h1", 8, 24, "samplewise", 0.0, 4)
    # AST guard: no builtin hash() call (hashlib.sha256 is an Attribute call, not Name).
    tree = ast.parse(inspect.getsource(P))
    hash_calls = [n.lineno for n in ast.walk(tree)
                  if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)
                  and n.func.id == "hash"]
    assert not hash_calls, f"builtin hash() used for seeds at {hash_calls}"


def test_protocol_counts_and_sample_size_facts():
    proto = P.build_protocol()
    assert proto["counts"]["n_h1_total"] == 26640
    assert proto["counts"]["n_records_total"] == 62640
    assert proto["counts"]["h1_per_geom_snr"]["M32_N96"] == 1500
    assert proto["counts"]["h1_per_geom_snr"]["M8_N24"] == 360
    f = proto["sample_size_facts"]["targets"]
    assert f["0.05"]["per_cell_rank_at_n_calib"] == 2870
    assert f["0.05"]["family_wise_status_at_n_calib"] == VALID
    assert f["0.001"]["per_cell_rank_at_n_calib"] == 3000
    assert f["0.001"]["per_cell_status_at_n_calib"] == VALID
    assert f["0.001"]["family_wise_status_at_n_calib"] == INSUFFICIENT_CALIBRATION
    assert f["0.001"]["family_wise_min_n"] == 6394


def test_freeze_hash_stable_and_tamper_refused(tmp_path):
    p1 = P.freeze_protocol(tmp_path)
    p2 = P.freeze_protocol(tmp_path)
    assert p1["protocol_sha256"] == p2["protocol_sha256"]
    loaded = P.load_frozen_protocol(tmp_path)
    assert loaded["protocol_sha256"] == p1["protocol_sha256"]
    # tamper with the frozen file -> hash check must refuse
    path = tmp_path / "stage4b_protocol.json"
    body = json.loads(path.read_text(encoding="utf-8"))
    body["n_h0_calibration_per_geometry"] = 999999
    path.write_text(json.dumps(body), encoding="utf-8")
    with pytest.raises(ValueError, match="hash mismatch"):
        P.load_frozen_protocol(tmp_path)


def test_calibration_rank_facts_at_n3000():
    assert choose_tolerance_rank(3000, 0.05, 0.05) == 2870
    assert choose_tolerance_rank(3000, 0.001, 0.05) == 3000
    assert choose_tolerance_rank(3000, 0.001, 0.05 / 30) is None
    assert minimum_calibration_n(0.05, 0.05) == 59
    assert minimum_calibration_n(0.001, 0.05) == 2995
    assert minimum_calibration_n(0.001, 0.05 / 30) == 6394


# ----------------------------------------------------------------------
# paired comparison
# ----------------------------------------------------------------------
def test_paired_difference_synthetic():
    # A detects 8/10, B detects 5/10; construct discordant pairs explicitly
    a = np.array([1, 1, 1, 1, 1, 1, 1, 1, 0, 0], dtype=bool)
    b = np.array([1, 1, 1, 1, 1, 0, 0, 0, 1, 0], dtype=bool)
    r = A.paired_difference(a, b)
    assert r["n"] == 10
    assert r["b_A_only"] == 3      # a=1,b=0 at indices 5,6,7
    assert r["c_B_only"] == 1      # a=0,b=1 at index 8
    assert r["p_d_A"] == pytest.approx(0.8)
    assert r["p_d_B"] == pytest.approx(0.6)
    assert r["p_d_diff"] == pytest.approx(0.2)
    assert r["ci95_diff"][0] < 0.2 < r["ci95_diff"][1]
    assert 0.0 <= r["mcnemar_exact_p"] <= 1.0
    # identical detectors -> no discordance, diff 0, p=1
    z = A.paired_difference(a, a)
    assert z["b_A_only"] == 0 and z["c_B_only"] == 0
    assert z["p_d_diff"] == 0.0 and z["mcnemar_exact_p"] == 1.0


def test_paired_difference_all_concordant():
    a = np.ones(20, dtype=bool)
    r = A.paired_difference(a, a)
    assert r["n_both_detect"] == 20 and r["p_d_diff"] == 0.0
    assert r["se_diff"] == 0.0


# ----------------------------------------------------------------------
# tiny end-to-end campaign + analysis (temporary protocol)
# ----------------------------------------------------------------------
@pytest.fixture
def tiny(tmp_path, monkeypatch):
    res = tmp_path / "results"
    ckpt = res / "checkpoints"
    monkeypatch.setattr(P, "RESULTS_DIR", res)
    monkeypatch.setattr(P, "GEOMETRIES", ((8, 24),))
    monkeypatch.setattr(P, "SNRS", (0.0, 8.0))
    monkeypatch.setattr(P, "N_CALIB", 60)
    monkeypatch.setattr(P, "N_TEST", 60)
    monkeypatch.setattr(P, "h1_replicates", lambda M: 5)
    monkeypatch.setattr(C, "CKPT_DIR", ckpt)
    monkeypatch.setattr(C, "PROGRESS_PATH", ckpt / "_progress.json")
    monkeypatch.setattr(A, "CKPT_DIR", ckpt)
    P.freeze_protocol(res)
    return res


def test_tiny_campaign_completes_and_resumes(tiny):
    summary = C.run_campaign(resume=False, verbose=False)
    assert summary["complete"] is True
    n_blocks = summary["n_blocks_complete"]
    assert n_blocks == summary["n_blocks_total"] > 0
    # resume: nothing new runs
    again = C.run_campaign(resume=True, verbose=False)
    assert again["n_blocks_run_this_call"] == 0
    assert again["n_blocks_complete"] == n_blocks


def test_tiny_checkpoints_load_without_pickle(tiny):
    C.run_campaign(resume=False, verbose=False)
    files = list((tiny / "checkpoints").glob("*.npz"))
    assert files
    with np.load(files[0], allow_pickle=False) as z:
        assert "stats" in z.files and z["stats"].shape[1] == len(DETECTOR_NAMES)
        assert z["seeds"].dtype == np.int64
        assert z["bound_ok"].all() and z["acct_ok"].all() and z["dom_ok"].all()


def test_tiny_analysis_all_detectors_have_pd_and_withhold_insufficient(tiny):
    C.run_campaign(resume=False, verbose=False)
    res = A.run_analysis(write=True)
    g = res["geometries"]["M8_N24"]
    assert res["totals"]["n_h1"] == 6 * 2 * 5      # 6 modes x 2 snr x 5 rep
    for name in DETECTOR_NAMES:
        # p=0.05 is VALID at n=60 (min 59); every detector gets a P_D
        cal = g["calibration"][name]["0.05"]["per_cell"]
        assert cal["status"] == VALID
        for snr in ("0.0", "8.0"):
            pd = g["p_d"][name]["0.05"][snr]
            assert pd["formal_rates_withheld"] is False
            assert pd["p_d"] is not None and pd["p_d_ci"] is not None
            assert pd["p_miss"] == pytest.approx(1.0 - pd["p_d"])
        # p=0.001 is INSUFFICIENT at n=60 -> rates withheld, no formal P_D
        cal1 = g["calibration"][name]["0.001"]["per_cell"]
        assert cal1["status"] == INSUFFICIENT_CALIBRATION
        assert cal1["eta"] is None
        pd1 = g["p_d"][name]["0.001"]["0.0"]
        assert pd1["formal_rates_withheld"] is True
        assert pd1["p_d"] is None and pd1["p_fa"] is None
    # paired comparisons present at p=0.05
    paired = g["paired"]["0.05"]["0.0"]
    for other in ("matched_filter", "energy_detector", "glrt_rho", "genie_phase_aware"):
        key = f"glrt_T_vs_{other}"
        assert key in paired
        assert paired[key]["n"] == 30      # 6 modes x 5 replicates per (geom, snr)
        assert "mcnemar_exact_p" in paired[key]
    # recovery present, unconditional and conditional
    rec = g["recovery"]["0.0"]
    assert rec["n"] == 30
    assert "conditional_on_detection" in rec
    assert 0.0 <= rec["whole_frame_recovery_rate"] <= 1.0
    # P_FA measured on independent test
    pfa = g["p_fa"]["glrt_T"]["0.05"]
    assert pfa["n_h0_test"] == 60
    assert pfa["p_fa"] is not None and pfa["p_fa_ci"] is not None


def test_tiny_analysis_json_written(tiny):
    C.run_campaign(resume=False, verbose=False)
    A.run_analysis(write=True)
    path = tiny / "stage4b_analysis.json"
    assert path.exists()
    body = json.loads(path.read_text(encoding="utf-8"))
    assert body["protocol_sha256"]
    assert body["totals"]["n_h1"] == 60


# ----------------------------------------------------------------------
# benchmark harness at small M (real M=320 only in the benchmark script)
# ----------------------------------------------------------------------
def test_benchmark_harness_small_m():
    res = BM.run_benchmark(8, 24, 2, 2, verbose=False)
    assert res["n_records"] == 4
    assert res["M"] == 8 and res["N"] == 24
    for r in res["records"]:
        assert r["certification_status"].startswith("CERTIFIED")
        assert r["window_accounting_ok"] is True
        assert r["n_windows_scored"] == 24 - 8 + 1
        assert r["glrt_total_s"] >= 0.0
        assert len(r["y_sha256"]) == 64
    assert res["summary"]["n_certified"] == 4
    assert res["summary"]["n_unresolved"] == 0


# ----------------------------------------------------------------------
# guards
# ----------------------------------------------------------------------
def test_no_tautologies_in_this_file():
    tree = ast.parse(inspect.getsource(sys.modules[__name__]))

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