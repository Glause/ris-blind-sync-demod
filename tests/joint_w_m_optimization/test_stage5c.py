"""Stage 5C tests: protocol sample-size guarantee, seed integrity, default sweep switch,
illegal sweep_impl rejection, resumable checkpoint logic, and analysis structure.

No formal M=320 campaign is run here; checkpoint/resume logic is exercised with a fake
in-process executor and synthetic records, and analysis with synthetic arrays.
"""
from __future__ import annotations

import json
from fractions import Fraction

import numpy as np
import pytest

from research.joint_w_m_optimization.stage4_detection_r1.glrt import glrt_detect
from research.joint_w_m_optimization.stage4_detection_r1.threshold_calibration import (
    bonferroni_alpha, minimum_calibration_n,
)
from research.joint_w_m_optimization.stage5c_m320_detection import analysis as AN
from research.joint_w_m_optimization.stage5c_m320_detection import campaign as CM
from research.joint_w_m_optimization.stage5c_m320_detection import protocol as P


def test_protocol_sample_sizes_and_guarantee():
    assert P.N_CALIB == 4603 and P.N_TEST == 3000
    assert P.N_TOTAL == 4603 + 3000 + 6 * 6 * 250 == 16603
    afw = bonferroni_alpha(0.05, 5)
    assert afw == pytest.approx(0.01)
    assert minimum_calibration_n(0.001, afw) == 4603
    assert minimum_calibration_n(0.05, afw) <= P.N_CALIB
    j = P.calibration_n_justification()
    assert j["sufficient"] is True and j["max_required"] == 4603


def test_seed_integrity():
    h0c = [s for s, _ in P.iter_h0("h0calib")]
    h0t = [s for s, _ in P.iter_h0("h0test")]
    h1 = [s for s, _, _, _ in P.iter_h1()]
    alls = h0c + h0t + h1
    assert len(alls) == 16603
    assert len(set(alls)) == 16603
    assert not (set(h0c) & set(h0t))
    assert not ((set(h0c) | set(h0t)) & set(h1))
    from research.joint_w_m_optimization.stage4b_detection import protocol as P4
    prior = set(P4.all_seeds_flat())
    assert not (set(alls) & prior)
    # pilot seeds independent of formal
    pilot = [s for s, _ in P.iter_pilot_h0(8)]
    assert not (set(pilot) & set(alls))


def test_freeze_load_and_tamper(tmp_path):
    proto = P.freeze_protocol(results_dir=tmp_path)
    loaded = P.load_frozen_protocol(results_dir=tmp_path)
    assert loaded["protocol_sha256"] == proto["protocol_sha256"]
    bad = dict(loaded)
    bad["n_calib"] = 100
    (tmp_path / "protocol.json").write_text(json.dumps(bad), encoding="utf-8")
    with pytest.raises(ValueError):
        P.load_frozen_protocol(results_dir=tmp_path)


def test_illegal_sweep_impl_rejected():
    rng = np.random.default_rng(0)
    M, N = 8, 24
    y = (rng.normal(size=N) + 1j * rng.normal(size=N)) / np.sqrt(2)
    x = np.exp(1j * np.pi * (np.arange(M) ** 2) / M)
    with pytest.raises(ValueError):
        glrt_detect(y, x, sweep_impl="bogus")
    from research.joint_w_m_optimization.stage3b_r1_3.exact_rational import solve_inner
    from research.joint_w_m_optimization.model import GainModel
    with pytest.raises(ValueError):
        solve_inner([complex(1, 0)] * M, Fraction(1), GainModel.COMPLEX, sweep_impl="bogus")


def test_default_is_accelerated_and_reference_fallback_equal():
    rng = np.random.default_rng(1)
    M, N = 16, 48
    y = (rng.normal(size=N) + 1j * rng.normal(size=N)) / np.sqrt(2)
    x = np.exp(1j * np.pi * (np.arange(M) ** 2) / M)
    a = glrt_detect(y, x)                      # default
    r = glrt_detect(y, x, sweep_impl="reference")
    assert a.inner_route_policy["sweep_impl_used"] == "accelerated"
    assert r.inner_route_policy["sweep_impl_used"] == "reference"
    assert a.T_exact == r.T_exact
    assert a.k_hat == r.k_hat
    assert a.certification_status == r.certification_status


class _FakeExec:
    calls = 0

    def __init__(self, *a, **k):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def map(self, fn, specs):
        _FakeExec.calls += 1
        out = []
        for s in specs:
            rec = {"seed": s["seed"], "hyp": s["hyp"], "family": s["family"], "i": s["i"],
                   "M": s["M"], "N": s["N"], "snr": s["snr"], "mode": s["mode"],
                   "rep": s["rep"], "y_sha256": "a" * 64, "x_sha256": "b" * 64,
                   "T_exact": "1/2", "T": 0.5, "rho": 0.1, "k_hat": 0,
                   "certification_status": "CERTIFIED_UNIQUE",
                   "safety_level": "certified_exact_original_input",
                   "degenerate_flags": [], "n_windows_scored": 10,
                   "n_windows_exact_solved": 3, "n_windows_valid_pruned": 7,
                   "stats": {n: 0.5 for n in
                             ("matched_filter", "energy_detector", "glrt_T", "glrt_rho",
                              "genie_phase_aware")},
                   "glrt_wall_s": 0.01, "timings_s": {}, "sweep_impl_requested": "accelerated",
                   "sweep_impl_used": "accelerated", "sweep_impl_selected": "accelerated",
                   "sweep_counters": {"n_events": 3},
                   "record_status": "SUCCESS", "n_retries": 0,
                   "n_accelerated_sweep_calls": 3, "n_reference_sweep_calls": 0,
                   "n_tightness_certificate_calls": 0, "n_inner_uncertified": 0,
                   "error": None}
            out.append(rec)
        return out


def test_checkpoint_resume_atomic_and_protocol_binding(tmp_path, monkeypatch):
    monkeypatch.setattr(CM, "CKPT_DIR", tmp_path / "ckpt")
    monkeypatch.setattr(CM, "PROGRESS_PATH", tmp_path / "prog.json")
    monkeypatch.setattr(CM, "ProcessPoolExecutor", _FakeExec)
    proto = P.build_protocol()
    bid, family, recs = next(CM.block_specs(proto))
    _FakeExec.calls = 0
    prog = {"protocol_sha256": proto["protocol_sha256"], "blocks": {}}
    e1 = CM.run_block(bid, family, recs, proto["protocol_sha256"], prog, workers=2)
    assert e1["status"] == "complete" and e1["n_records"] == len(recs)
    assert (tmp_path / "ckpt" / f"{bid}.npz").exists()
    assert e1["sha256"] and e1["protocol_sha256"] == proto["protocol_sha256"]
    assert _FakeExec.calls == 1
    # resume: completed block skipped, no recompute
    e2 = CM.run_block(bid, family, recs, proto["protocol_sha256"], prog, workers=2)
    assert _FakeExec.calls == 1
    assert e2["sha256"] == e1["sha256"]
    # different protocol hash is refused (integrity), not silently recomputed
    with pytest.raises(CM.IntegrityError):
        CM.run_block(bid, family, recs, "otherhash", prog, workers=2)


def test_analysis_structure_on_synthetic():
    rng = np.random.default_rng(3)
    ncal, ntest = 200, 100
    calib = rng.normal(size=(ncal, 5)) ** 2
    test = rng.normal(size=(ntest, 5)) ** 2
    modes = list(P.MODES)
    snrs = list(P.SNRS)
    rows = []
    for mode in modes:
        for snr in snrs:
            for rep in range(2):
                rows.append((mode, snr, rep))
    n = len(rows)
    h1 = {"snr": np.array([r[1] for r in rows]), "mode": np.array([r[0] for r in rows]),
          "rep": np.array([r[2] for r in rows]),
          "stats": rng.normal(size=(n, 5)) ** 2 + np.array([r[1] for r in rows])[:, None] * 0.1,
          "delay_correct": rng.random(n) > 0.5, "delay_abs_err": rng.integers(0, 3, n),
          "ser": rng.random(n), "whole_frame": rng.random(n) > 0.8,
          "cert_status": np.array(["CERTIFIED_UNIQUE"] * n),
          "degenerate": np.array([""] * n),
          "n_scored": np.full(n, 10), "n_solved": np.full(n, 3), "n_pruned": np.full(n, 7),
          "glrt_wall_s": rng.random(n), "sweep_used": np.array(["accelerated"] * n),
          "n_accel_calls": np.full(n, 3), "n_ref_calls": np.zeros(n, np.int64),
          "n_tight_calls": np.zeros(n, np.int64),
          "sw_events": np.full(n, 3), "sw_intervals": np.full(n, 4),
          "sw_block_visits": np.full(n, 3), "sw_intervals_skipped": np.full(n, 1),
          "sw_candidates_evaluated": np.full(n, 2), "sw_fraction_comparisons": np.full(n, 5)}
    proto = P.build_protocol()
    data = {"calib": calib, "test": test, "h1": h1, "proto": proto,
            "calib_wall": rng.random(ncal), "test_wall": rng.random(ntest)}
    r = AN.run_analysis(data=data, write=False)
    assert r["n_calib"] == ncal and r["n_test"] == ntest and r["n_h1"] == n
    assert set(r["calibration"]) == set(r["detectors"])
    assert "0.05" in r["p_fa"]["glrt_T"] and "0.001" in r["p_fa"]["glrt_T"]
    assert r["p_fa"]["glrt_T"]["0.05"]["p_fa_ci"] is not None
    assert "8.0" in r["p_d"]["glrt_T"]["0.05"]
    assert "samplewise" in r["p_d_by_mode"]["glrt_T"]["0.05"]["8.0"]
    assert r["holm"]["0.05"]["glrt_T_vs_matched_filter"]["n_cells"] == 36
    assert "conditional_on_detection" in r["recovery"]["8.0"]
    assert r["accelerated_sweep_calls"] == 3 * n
    assert r["n_accounting_violations"] == 0