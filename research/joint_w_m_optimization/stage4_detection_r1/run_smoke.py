"""Stage 4A-R1 small-scale detection smoke: all five detectors at matched target P_FA.

The question this tooling must answer fairly
--------------------------------------------
    At the same false-alarm rate, is the noncooperative GLRT better at finding an
    RIS-modulated target than conventional LFM matched filtering and noncoherent energy
    detection?

Answering it requires three things Stage 4A did not do, and this runner does:

1. **Every detector gets H1 results.**  Stage 4A called ``evaluate_detector(fn, h0_test,
   [], eta)`` -- the H1 list was empty, so the baselines' P_D was never computed.  Here all
   five detectors are evaluated on the *same* H1 records.
2. **Every detector gets its own threshold**, calibrated on independent H0 calibration
   data by the distribution-free tolerance bound, then measured on a *disjoint* H0 test
   sample.  Comparing raw statistic magnitudes is not a detection comparison.
3. **The GLRT is solved once per record.**  Its ``T`` feeds both ``glrt_T`` and
   ``glrt_rho`` and every threshold; the expensive certified solve is never repeated.

Three kinds of quantity are kept apart
--------------------------------------
* statistic magnitude (``T``, ``rho``, MF, energy, genie);
* detection probability at matched target P_FA (``P_D``, ``P_Miss``);
* post-detection parameter recovery (delay accuracy, gauge-aligned SER, whole-frame
  recovery), reported both unconditionally and conditional on detection, plus the joint
  success rate.  A high conditional recovery rate on easy records is not a system result.

Scope
-----
M in {8,16,32}, N/M in {3,5}, six genuinely different modes, SNR {-6,0,+8} dB, 2 H1
replicates per cell (216 H1), 80 H0 calibration + 80 disjoint H0 test per geometry.
Targets 0.05 and 0.001; at n=80 the 0.001 target must return INSUFFICIENT_CALIBRATION and
no formal P_D is reported for it.  No statistic or threshold rule is tuned from these
results.

Run::

    python -m research.joint_w_m_optimization.stage4_detection_r1.run_smoke
"""
from __future__ import annotations

import hashlib
import json
import math
import platform
import subprocess
import sys
import time
from fractions import Fraction
from pathlib import Path

import numpy as np

from ..model import num_legal_windows
from ..stage3b_r1_3.certified_bnb import CERTIFIED_TIED_MIN_K, CERTIFIED_UNIQUE
from ..stage3b_r1_4_1.environment import run_environment_contract
from .baselines import (
    DETECTOR_NAMES, energy_detector_statistic, full_window_exact_glrt,
    genie_phase_aware_statistic, matched_filter_statistic,
)
from .glrt import DECISION_UNRESOLVED, gauge_align, glrt_detect
from .simulation import SEGMENTATION_MODES, h0_record, h1_record, seed_for
from .threshold_calibration import (
    INSUFFICIENT_CALIBRATION, VALID, binomial_ci, bonferroni_alpha, calibrate_threshold,
    evaluate_from_statistics, minimum_calibration_n,
)

STAGE_DIR = Path(__file__).resolve().parent
RESULTS_DIR = STAGE_DIR / "results"

GEOMETRIES = ((8, 24), (8, 40), (16, 48), (16, 80), (32, 96), (32, 160))
SNRS = (-6.0, 0.0, 8.0)
N_H1_PER_CELL = 2
N_CALIB = 80
N_TEST = 80
TARGET_PFAS = (0.05, 0.001)
CONFIDENCE = 0.95
SIGMA2 = 1.0
CERTIFIED = (CERTIFIED_UNIQUE, CERTIFIED_TIED_MIN_K)


def _sha(a) -> str:
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def _git(*args) -> str:
    try:
        return subprocess.run(("git",) + args, capture_output=True, text=True,
                              timeout=60).stdout.strip()
    except Exception:
        return "<unavailable>"


def _exact_norm2(y) -> Fraction:
    return sum((Fraction(float(v.real)) ** 2 + Fraction(float(v.imag)) ** 2 for v in y),
               Fraction(0))


def _ser(est, truth) -> float:
    a, _ = gauge_align(est)
    b, _ = gauge_align(truth)
    return float(np.mean(a != b))


def _whole_frame(est, truth) -> bool:
    a, _ = gauge_align(est)
    b, _ = gauge_align(truth)
    return bool(np.array_equal(a, b))


def measure_record(y, x, m_side, contract, glrt_cache):
    """All five statistics for one record.  The GLRT is solved at most once per record.

    ``m_side`` is the genie side information: the true sequence for H1, an independent
    H1-prior draw for H0.  It is passed only to the genie statistic, never to the GLRT.
    """
    key = (_sha(y), _sha(x))
    timings = {}
    if key not in glrt_cache:
        t0 = time.perf_counter()
        glrt_cache[key] = glrt_detect(y, x, contract=contract)
        timings["glrt"] = time.perf_counter() - t0
    r = glrt_cache[key]

    t0 = time.perf_counter()
    mf = matched_filter_statistic(y, x)
    timings["matched_filter"] = time.perf_counter() - t0
    t0 = time.perf_counter()
    en = energy_detector_statistic(y, x)
    timings["energy_detector"] = time.perf_counter() - t0
    t0 = time.perf_counter()
    genie = genie_phase_aware_statistic(y, x, m_side)
    timings["genie_phase_aware"] = time.perf_counter() - t0
    timings["glrt_T"] = timings.get("glrt", 0.0)
    timings["glrt_rho"] = 0.0        # reuses the same solve; no extra cost

    stats = {"matched_filter": mf, "energy_detector": en,
             "glrt_T": r.T, "glrt_rho": r.rho, "genie_phase_aware": genie}
    return stats, r, timings


def _rates(h0_stats, h1_stats, eta, status, h1_snr=None):
    """P_FA / P_D / P_Miss with intervals, overall and per SNR."""
    ev = evaluate_from_statistics(h0_stats, h1_stats, eta, confidence=CONFIDENCE,
                                  calibration_status=status)
    out = {"overall": {k: ev[k] for k in
                     ("eta", "n_h0_test", "n_false_alarms", "p_fa", "p_fa_ci",
                      "n_h1", "n_detections", "p_d", "p_d_ci", "p_miss", "n_missed",
                      "calibration_status", "formal_rates_withheld")}}
    by_snr = {}
    if h1_snr is not None and eta is not None and status == VALID:
        for s in SNRS:
            sel = [v for v, g in zip(h1_stats, h1_snr) if g == s]
            e = evaluate_from_statistics([], sel, eta, confidence=CONFIDENCE,
                                         calibration_status=status)
            by_snr[str(s)] = {k: e[k] for k in
                              ("n_h1", "n_detections", "p_d", "p_d_ci", "p_miss", "n_missed")}
    out["by_snr"] = by_snr
    return out


def run_geometry(M: int, N: int, contract, verbose: bool = True) -> dict:
    L = num_legal_windows(N, M)
    t_start = time.perf_counter()
    glrt_cache: dict = {}
    x_ref = None

    # ---------------- H0 calibration ----------------
    calib_seeds = [seed_for("stage4a_r1", "h0calib", M, N, i) for i in range(N_CALIB)]
    calib_rows, calib_stats = [], {d: [] for d in DETECTOR_NAMES}
    calib_time = {d: 0.0 for d in DETECTOR_NAMES}
    for s in calib_seeds:
        y, h0 = h0_record(M, N, sigma2=SIGMA2, seed=s)
        if x_ref is None:
            from ..model import lfm_reference
            x_ref = lfm_reference(M, 8e-6, 10e6)
        stats, r, tm = measure_record(y, x_ref, h0.genie_m_samplewise, contract, glrt_cache)
        for d in DETECTOR_NAMES:
            calib_stats[d].append(stats[d])
            calib_time[d] += tm[d]
        calib_rows.append({"seed": s, "y_sha256": _sha(y), "genie_mode": h0.genie_mode,
                           "genie_lengths": list(h0.genie_lengths),
                           "statistics": stats, "certification_status": r.certification_status,
                           "streams": [p.as_dict() for p in h0.streams]})

    # ---------------- H0 test (disjoint seeds) ----------------
    test_seeds = [seed_for("stage4a_r1", "h0test", M, N, i) for i in range(N_TEST)]
    assert not (set(calib_seeds) & set(test_seeds)), "calibration/test seeds must be disjoint"
    test_stats = {d: [] for d in DETECTOR_NAMES}
    test_rows = []
    for s in test_seeds:
        y, h0 = h0_record(M, N, sigma2=SIGMA2, seed=s)
        stats, r, tm = measure_record(y, x_ref, h0.genie_m_samplewise, contract, glrt_cache)
        for d in DETECTOR_NAMES:
            test_stats[d].append(stats[d])
        test_rows.append({"seed": s, "y_sha256": _sha(y), "statistics": stats,
                          "genie_mode": h0.genie_mode})

    # ---------------- thresholds: per detector, per target ----------------
    thresholds, evaluations = {}, {}
    for d in DETECTOR_NAMES:
        thresholds[d] = {}
        evaluations[d] = {}
        for p in TARGET_PFAS:
            cal = calibrate_threshold(calib_stats[d], p, confidence=CONFIDENCE)
            cal.pop("raw_statistics", None)      # kept in calib_rows instead
            thresholds[d][str(p)] = cal
    # ---------------- H1 grid ----------------
    h1_rows, h1_stats = [], {d: [] for d in DETECTOR_NAMES}
    h1_snr, h1_time = [], {d: 0.0 for d in DETECTOR_NAMES}
    n_bound_bad = n_acct_bad = n_dom_bad = 0
    for mode in SEGMENTATION_MODES:
        for snr in SNRS:
            for i in range(N_H1_PER_CELL):
                s = seed_for("stage4a_r1", "h1", M, N, mode, snr, i)
                y, x, tr = h1_record(M, N, snr_db=snr, sigma2=SIGMA2, mode=mode, seed=s)
                stats, r, tm = measure_record(y, x, tr.m_true_samplewise, contract, glrt_cache)
                for d in DETECTOR_NAMES:
                    h1_stats[d].append(stats[d])
                    h1_time[d] += tm[d]
                h1_snr.append(snr)
                norm2 = _exact_norm2(y)
                t = Fraction(r.T_exact)
                bounded = Fraction(0) <= t <= norm2
                n_bound_bad += (not bounded)
                acct = (r.n_windows_exact_solved + r.n_windows_valid_pruned
                        == r.n_windows_scored == L)
                n_acct_bad += (not acct)
                tol_mf = 1e-9 * max(1.0, stats["matched_filter"])
                tol_g = 1e-9 * max(1.0, stats["genie_phase_aware"])
                ge_mf = r.T >= stats["matched_filter"] - tol_mf
                ge_g = r.T >= stats["genie_phase_aware"] - tol_g
                n_dom_bad += (not ge_mf) + (not ge_g)
                ser = _ser(r.symbols_raw, tr.m_true_samplewise)
                wf = _whole_frame(r.symbols_raw, tr.m_true_samplewise)
                delay_ok = bool(r.k_hat == tr.k_true)
                h1_rows.append({
                    "mode": mode, "snr_db": snr, "replicate": i, "seed": s,
                    "y_sha256": _sha(y), "x_sha256": _sha(x),
                    "k_true": int(tr.k_true), "k_hat": int(r.k_hat),
                    "delay_correct": delay_ok,
                    "delay_abs_error": abs(int(r.k_hat) - int(tr.k_true)),
                    "n_control_segments": int(tr.n_control_segments),
                    "n_observable_transitions": int(tr.n_observable_transitions),
                    "true_lengths": list(tr.true_lengths),
                    "gain_phase_rad": float(tr.gain_phase_rad),
                    "statistics": stats,
                    "T_exact": r.T_exact, "rho_lo": r.rho_lo, "rho_hi": r.rho_hi,
                    "rho_certifiable": r.rho_certifiable,
                    "statistic_within_bounds": bool(bounded),
                    "window_accounting_ok": bool(acct),
                    "pointwise_dominance_ok": bool(ge_mf and ge_g),
                    "n_windows_scored": r.n_windows_scored,
                    "n_windows_exact_solved": r.n_windows_exact_solved,
                    "n_windows_valid_pruned": r.n_windows_valid_pruned,
                    "certification_status": r.certification_status,
                    "safety_level": r.safety_level,
                    "ser_gauge_aligned": ser,
                    "whole_frame_recovery": wf,
                    "degenerate_flags": list(r.degenerate_flags),
                    "input_dtypes": r.input_dtypes,
                    "streams": [p.as_dict() for p in tr.streams],
                    "timings_s": tm,
                })

    # ---------------- evaluate every detector at every target ----------------
    for d in DETECTOR_NAMES:
        for p in TARGET_PFAS:
            cal = thresholds[d][str(p)]
            evaluations[d][str(p)] = _rates(test_stats[d], h1_stats[d], cal["eta"],
                                            cal["status"], h1_snr)

    # ---------------- recovery: unconditional, conditional, joint ----------------
    # Detection reference for the conditional metrics: the proposed known-variance GLRT
    # at target P_FA=0.05.  If that calibration was insufficient there is no threshold and
    # no record counts as detected -- explicitly, not via a falsy-or on eta.
    eta05 = thresholds["glrt_T"]["0.05"]["eta"]

    def _detected(row):
        return eta05 is not None and row["statistics"]["glrt_T"] > eta05

    def recovery(sel_rows):
        n = len(sel_rows)
        if n == 0:
            return None
        det = [r for r in sel_rows if _detected(r)]
        return {
            "n": n,
            "detection_reference": "glrt_T at target P_FA=0.05",
            "detection_threshold": eta05,
            "delay_accuracy": sum(r["delay_correct"] for r in sel_rows) / n,
            "delay_mae": sum(r["delay_abs_error"] for r in sel_rows) / n,
            "mean_ser_gauge_aligned": sum(r["ser_gauge_aligned"] for r in sel_rows) / n,
            "whole_frame_recovery_rate": sum(r["whole_frame_recovery"] for r in sel_rows) / n,
            "n_detected_at_pfa_0.05": len(det),
            "conditional_on_detection": {
                "n": len(det),
                "delay_accuracy": (sum(r["delay_correct"] for r in det) / len(det)) if det else None,
                "mean_ser_gauge_aligned": (sum(r["ser_gauge_aligned"] for r in det) / len(det)) if det else None,
                "whole_frame_recovery_rate": (sum(r["whole_frame_recovery"] for r in det) / len(det)) if det else None,
            },
            "joint_success_rate": sum(
                r["delay_correct"] and r["whole_frame_recovery"] and _detected(r)
                for r in sel_rows) / n,
        }

    rec = {"overall": recovery(h1_rows),
           "by_snr": {str(s): recovery([r for r in h1_rows if r["snr_db"] == s]) for s in SNRS},
           "by_mode": {m: recovery([r for r in h1_rows if r["mode"] == m]) for m in SEGMENTATION_MODES}}

    # ---------------- B1 vs full-window reference ----------------
    fw_checks = []
    for mode in SEGMENTATION_MODES:
        s = seed_for("stage4a_r1", "fullwindow", M, N, mode)
        y, x, _ = h1_record(M, N, snr_db=0.0, sigma2=SIGMA2, mode=mode, seed=s)
        stats, r, _ = measure_record(y, x, np.ones(M, dtype=np.complex128), contract, glrt_cache)
        t0 = time.perf_counter()
        fw = full_window_exact_glrt(y, x)
        fw_checks.append({
            "mode": mode, "seed": s, "y_sha256": _sha(y),
            "T_exact_b1": r.T_exact, "T_exact_full_window": str(fw["T_exact"]),
            "identical": r.T_exact == str(fw["T_exact"]),
            "k_b1": int(r.k_hat), "k_full_window": int(fw["k_hat"]),
            "n_windows_solved_full": fw["n_windows_solved"],
            "n_windows_solved_b1": r.n_windows_exact_solved,
            "full_window_s": time.perf_counter() - t0,
        })

    n_cert = sum(r["certification_status"] in CERTIFIED for r in h1_rows)
    unresolved = [r for r in h1_rows if r["certification_status"] not in CERTIFIED]
    insufficient = [{"detector": d, "target_pfa": p,
                     "minimum_n_required": thresholds[d][str(p)].get("minimum_n_required"),
                     "reason": thresholds[d][str(p)].get("reason")}
                    for d in DETECTOR_NAMES for p in TARGET_PFAS
                    if thresholds[d][str(p)]["status"] == INSUFFICIENT_CALIBRATION]

    out = {
        "M": M, "N": N, "L": L, "N_over_M": N / M, "sigma2": SIGMA2,
        "n_h1_records": len(h1_rows), "n_h0_calibration": N_CALIB, "n_h0_test": N_TEST,
        "n_h1_certified": n_cert,
        "n_h0_calibration_certified": sum(r["certification_status"] in CERTIFIED for r in calib_rows),
        "n_statistic_bound_violations": n_bound_bad,
        "n_window_accounting_violations": n_acct_bad,
        "n_pointwise_dominance_violations": n_dom_bad,
        "thresholds": thresholds,
        "evaluations": evaluations,
        "recovery": rec,
        "runtime_s": {"calibration": calib_time, "h1": h1_time,
                      "n_calibration": N_CALIB, "n_h1": len(h1_rows)},
        "full_window_reference": fw_checks,
        "n_full_window_identical": sum(f["identical"] for f in fw_checks),
        "unresolved_records": unresolved,
        "insufficient_calibration": insufficient,
        "h1_rows": h1_rows,
        "h0_calibration_rows": calib_rows,
        "h0_test_rows": test_rows,
        "elapsed_s": time.perf_counter() - t_start,
    }
    if verbose:
        print(f"  M={M:3d} N={N:4d} L={L:4d} h1={len(h1_rows)} cert={n_cert}/{len(h1_rows)} "
              f"bounds_bad={n_bound_bad} acct_bad={n_acct_bad} dom_bad={n_dom_bad} "
              f"fw={out['n_full_window_identical']}/{len(fw_checks)} "
              f"insufficient={len(insufficient)} {out['elapsed_s']:.1f}s", flush=True)
        for d in DETECTOR_NAMES:
            e = evaluations[d]["0.05"]["overall"]
            pf = e["p_fa"]
            pd = e["p_d"]
            print(f"      {d:20s} eta={e['eta'] if e['eta'] is not None else float('nan'):9.4f} "
                  f"P_FA={pf if pf is not None else -1:.4f} "
                  f"P_D={pd if pd is not None else -1:.4f} "
                  f"P_Miss={e['p_miss'] if e['p_miss'] is not None else -1:.4f}", flush=True)
    return out


def _source_hashes() -> dict:
    out = {}
    for d in (STAGE_DIR, STAGE_DIR.parent / "stage3b_r1_4_1"):
        for p in sorted(d.glob("*.py")):
            out[str(p.relative_to(STAGE_DIR.parent))] = hashlib.sha256(p.read_bytes()).hexdigest()
    return out


def _strip_raw(cal: dict) -> dict:
    """Calibration result without the 80 raw statistics (they are kept in the rows)."""
    return {k: v for k, v in cal.items() if k != "raw_statistics"}


def main() -> int:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    contract = run_environment_contract()
    print(f"R1.4.1 contract certifiable = {contract.certifiable}", flush=True)
    pi = contract.platform_gate
    print(f"platform: {pi['platform']} | machine {pi['machine']} | "
          f"{pi['python_implementation']} {pi['python_version']} | numpy {pi['numpy']}", flush=True)
    geoms = [run_geometry(M, N, contract) for M, N in GEOMETRIES]

    # ---------------- seed manifest ----------------
    seeds = {"h0_calibration": {}, "h0_test": {}, "h1": {}, "full_window_reference": {}}
    for M, N in GEOMETRIES:
        key = f"M{M}_N{N}"
        seeds["h0_calibration"][key] = [seed_for("stage4a_r1", "h0calib", M, N, i) for i in range(N_CALIB)]
        seeds["h0_test"][key] = [seed_for("stage4a_r1", "h0test", M, N, i) for i in range(N_TEST)]
        seeds["h1"][key] = [seed_for("stage4a_r1", "h1", M, N, m, s, i)
                            for m in SEGMENTATION_MODES for s in SNRS for i in range(N_H1_PER_CELL)]
        seeds["full_window_reference"][key] = {m: seed_for("stage4a_r1", "fullwindow", M, N, m)
                                               for m in SEGMENTATION_MODES}
    flat = ([s for grp in seeds.values() for v in grp.values()
             for s in (v.values() if isinstance(v, dict) else v)])
    assert len(flat) == len(set(flat)), "every root seed must be unique"
    for M, N in GEOMETRIES:
        key = f"M{M}_N{N}"
        assert not (set(seeds["h0_calibration"][key]) & set(seeds["h0_test"][key]))
        assert not (set(seeds["h0_calibration"][key]) & set(seeds["h1"][key]))
        assert not (set(seeds["h0_test"][key]) & set(seeds["h1"][key]))

    n_cells = len(GEOMETRIES) * len(DETECTOR_NAMES)
    payload = {
        "stage": "4A-R1",
        "purpose": ("Targeted revision of the Stage 4A detection experiment: independent "
                    "H1 random substreams, all five detectors evaluated on the same H1 "
                    "records at matched target P_FA, distribution-free finite-sample "
                    "threshold calibration, and closed rho/dtype boundaries. Small-scale "
                    "verification only; NOT a formal Stage 4B campaign."),
        "research_question": ("At the same false-alarm rate, is the noncooperative GLRT "
                              "better at detecting an RIS-modulated target than "
                              "conventional LFM matched filtering and noncoherent energy "
                              "detection?"),
        "scope": {"M": sorted({m for m, _ in GEOMETRIES}),
                  "geometries": [list(g) for g in GEOMETRIES],
                  "snrs_db": list(SNRS), "segmentation_modes": list(SEGMENTATION_MODES),
                  "n_h1_per_cell": N_H1_PER_CELL, "n_h0_calibration": N_CALIB,
                  "n_h0_test": N_TEST, "target_pfas": list(TARGET_PFAS),
                  "confidence": CONFIDENCE, "sigma2": SIGMA2},
        "detectors": list(DETECTOR_NAMES),
        "receiver_model": "samplewise_S_is_I_M_B_equals_M",
        "random_stream_scheme": {
            "root": "np.random.SeedSequence(root_seed)",
            "children": "root.spawn(5)",
            "stream_names": ["segmentation", "state", "delay", "gain", "noise"],
            "spawn_keys": [[i] for i in range(5)],
            "bit_generator": "PCG64",
            "simulate_record_used": False,
            "independence_claim": ("SeedSequence spawning is the standard reproducible "
                                   "scheme for independent child streams. Finite tests "
                                   "verify reproducibility, distinct spawn keys and "
                                   "per-quantity provenance; they do NOT mathematically "
                                   "prove independence."),
        },
        "genie_side_information": {
            "H1": "the generator's true QPSK sequence",
            "H0": ("an independent draw from the SAME prior as H1: mode uniform over "
                   "SEGMENTATION_MODES, then that mode's segmentation and i.i.d. uniform "
                   "block states, from the state substream (independent of noise)"),
            "why_not_a_fixed_sequence": ("the statistic maximises over delays, so different "
                                         "templates have different correlation structure; a "
                                         "fixed sequence's null distribution is not assumed "
                                         "equal without proof"),
            "not_claimed_as_proven_upper_bound": True,
        },
        "environment": contract.as_dict(),
        "geometries": geoms,
        "totals": {
            "n_h1_records": sum(g["n_h1_records"] for g in geoms),
            "n_h0_calibration": sum(g["n_h0_calibration"] for g in geoms),
            "n_h0_test": sum(g["n_h0_test"] for g in geoms),
            "n_h1_certified": sum(g["n_h1_certified"] for g in geoms),
            "n_statistic_bound_violations": sum(g["n_statistic_bound_violations"] for g in geoms),
            "n_window_accounting_violations": sum(g["n_window_accounting_violations"] for g in geoms),
            "n_pointwise_dominance_violations": sum(g["n_pointwise_dominance_violations"] for g in geoms),
            "n_full_window_checks": sum(len(g["full_window_reference"]) for g in geoms),
            "n_full_window_identical": sum(g["n_full_window_identical"] for g in geoms),
            "n_unresolved_records": sum(len(g["unresolved_records"]) for g in geoms),
            "n_insufficient_calibration_cells": sum(len(g["insufficient_calibration"]) for g in geoms),
        },
        "multiple_comparison_policy": {
            "n_cells_per_target": n_cells,
            "per_cell_confidence": CONFIDENCE,
            "bonferroni_alpha_for_family_wise_95": bonferroni_alpha(1 - CONFIDENCE, n_cells),
            "statement": ("each detector/geometry/target is calibrated independently at 95%. "
                          "That is NOT a simultaneous 95% guarantee across all cells; a "
                          "family-wise claim needs Bonferroni (alpha/m) or another proven "
                          "correction. Both statuses are reported below."),
            "family_wise_thresholds": {
                str(p): {d: {f"M{M}_N{N}": _strip_raw(calibrate_threshold(
                    [r["statistics"][d] for r in g["h0_calibration_rows"]], p,
                    confidence=1 - bonferroni_alpha(1 - CONFIDENCE, n_cells)))
                    for (M, N), g in zip(GEOMETRIES, geoms)} for d in DETECTOR_NAMES}
                for p in TARGET_PFAS},
        },
        "threshold_honesty": {
            "calibration_n": N_CALIB,
            "minimum_n_for_pfa_0.05_at_95": minimum_calibration_n(0.05, 1 - CONFIDENCE),
            "minimum_n_for_pfa_0.001_at_95": minimum_calibration_n(0.001, 1 - CONFIDENCE),
            "pfa_0.001_status_at_n80": INSUFFICIENT_CALIBRATION,
            "zero_alarm_one_sided_upper_at_n80": binomial_ci(0, N_TEST, CONFIDENCE)["exact_one_sided_upper"],
            "zero_alarm_two_sided_upper_at_n80": binomial_ci(0, N_TEST, CONFIDENCE)["exact_two_sided_upper"],
            "zero_alarm_one_sided_upper_at_n30": binomial_ci(0, 30, CONFIDENCE)["exact_one_sided_upper"],
            "zero_alarm_one_sided_upper_at_n3000": binomial_ci(0, 3000, CONFIDENCE)["exact_one_sided_upper"],
            "statement": ("zero false alarms is not zero false-alarm probability. At n=80 "
                          "the exact one-sided 95% upper bound is "
                          f"{binomial_ci(0, N_TEST, CONFIDENCE)['exact_one_sided_upper']:.6f}; "
                          "a 1e-3 target needs at least "
                          f"{minimum_calibration_n(0.001, 1-CONFIDENCE)} calibration records "
                          "and is refused here."),
        },
        "statistic_vs_detection_vs_recovery": (
            "Pointwise T >= T_genie and T >= T_MF is a theorem about statistic magnitudes. "
            "It does NOT imply higher P_D at matched P_FA. Detection performance is "
            "measured experimentally at equal target P_FA, and post-detection recovery is "
            "reported separately, both unconditionally and conditional on detection."),
        "not_tuned_on_test": True,
        "elapsed_s": time.perf_counter() - t0,
        "git": {"head": _git("rev-parse", "HEAD"), "branch": _git("branch", "--show-current"),
                "status_porcelain": _git("status", "--porcelain")},
        "python": sys.version.split()[0], "numpy": np.__version__,
        "platform": platform.platform(),
        "source_sha256": _source_hashes(),
    }
    (RESULTS_DIR / "stage4a_r1_smoke.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    manifest = {
        "stage": "4A-R1",
        "seed_derivation": "int(sha256('|'.join(parts))[:8], 16) % 2**31 -- never hash(str)",
        "seed_identity_patterns": {
            "h0_calibration": ["stage4a_r1", "h0calib", "<M>", "<N>", "<i>"],
            "h0_test": ["stage4a_r1", "h0test", "<M>", "<N>", "<i>"],
            "h1": ["stage4a_r1", "h1", "<M>", "<N>", "<mode>", "<snr_db>", "<replicate>"],
            "full_window_reference": ["stage4a_r1", "fullwindow", "<M>", "<N>", "<mode>"],
        },
        "random_stream_scheme": payload["random_stream_scheme"],
        "n_root_seeds": len(flat), "all_root_seeds_unique": True,
        "h0_calibration_test_h1_mutually_disjoint": True,
        "seeds": seeds,
        "input_hashes": "per-record y_sha256 / x_sha256 in stage4a_r1_smoke.json rows",
        "per_record_stream_provenance": "in stage4a_r1_smoke.json h1_rows/h0_calibration_rows",
        "environment": contract.as_dict(),
        "git": payload["git"],
        "source_sha256": payload["source_sha256"],
        "python": sys.version.split()[0], "numpy": np.__version__,
        "platform": platform.platform(),
    }
    (RESULTS_DIR / "seed_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")

    t = payload["totals"]
    print(f"\nwrote {RESULTS_DIR / 'stage4a_r1_smoke.json'}", flush=True)
    print(f"wrote {RESULTS_DIR / 'seed_manifest.json'}", flush=True)
    print(f"  H1={t['n_h1_records']} certified={t['n_h1_certified']} "
          f"H0calib={t['n_h0_calibration']} H0test={t['n_h0_test']}", flush=True)
    print(f"  violations: bounds={t['n_statistic_bound_violations']} "
          f"accounting={t['n_window_accounting_violations']} "
          f"dominance={t['n_pointwise_dominance_violations']}", flush=True)
    print(f"  full-window identical={t['n_full_window_identical']}/{t['n_full_window_checks']}", flush=True)
    print(f"  UNRESOLVED={t['n_unresolved_records']} "
          f"insufficient-calibration cells={t['n_insufficient_calibration_cells']}", flush=True)
    print(f"  elapsed {payload['elapsed_s']:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())