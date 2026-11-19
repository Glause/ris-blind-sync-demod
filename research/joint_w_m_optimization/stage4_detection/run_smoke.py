"""Stage 4A small-scale smoke: detection, delay and gauge-aligned recovery.

Scope (task book Part D)
------------------------
``M in {8, 16, 32}``, two ``N/M`` ratios, six random-segmentation generators, three
representative SNRs, both noise-variance treatments, H0 and H1.  **No** 100k campaign,
**no** M=320/N=3200 benchmark (that is Stage 4B), **no** tuning of the statistic from test
results, and the receiver never sees the generator's segmentation.

What is measured
----------------
* the exact GLRT statistic ``T`` and the certified ``rho`` interval;
* delay accuracy and **gauge-aligned** symbol error rate (absolute phase is not
  identifiable, so an unaligned SER would be meaningless);
* certification status and the window-accounting identity;
* the three blind baselines (matched filter, sliding energy, proposed GLRT) plus the
  oracle phase-aware filter as an H1-only upper reference;
* empirical thresholds from an H0 **calibration** sample, evaluated on a **disjoint** H0
  test sample, with binomial confidence intervals.

The oracle's P_FA is deliberately NOT reported: under H0 there is no true sequence, so
"oracle phase-aware" is not a defined detector there without inventing an arbitrary
reference modulation.  Reporting an ROC against it would smuggle in that choice.

Threshold honesty
-----------------
With ``n`` calibration records the achievable resolution is ``1/n``.  ``n = 80`` cannot
validate a 1e-3 false-alarm rate, and the output says so explicitly rather than letting
"0 false alarms" be read as one.

Run::

    python -m research.joint_w_m_optimization.stage4_detection.run_smoke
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
from ..stage3b_r1_4.environment import run_environment_contract
from .baselines import (
    binomial_ci, calibrate_threshold, energy_detector_statistic, evaluate_detector,
    full_window_exact_glrt, matched_filter_statistic, oracle_phase_aware_statistic,
)
from .glrt import DECISION_UNRESOLVED, gauge_align, glrt_detect
from .simulation import SEGMENTATION_MODES, h0_record, h1_record, seed_for

STAGE_DIR = Path(__file__).resolve().parent
RESULTS_DIR = STAGE_DIR / "results"

GEOMETRIES = ((8, 24), (8, 40), (16, 48), (16, 80), (32, 96), (32, 160))
SNRS = (-6.0, 0.0, 8.0)
N_H1_PER_CELL = 2
N_CALIB = 80
N_TEST = 80
TARGET_PFAS = (0.05, 1e-3)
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


def _ser_gauge_aligned(est, truth) -> float:
    a, _ = gauge_align(est)
    b, _ = gauge_align(truth)
    return float(np.mean(a != b))


def _exact_norm2(y) -> Fraction:
    return sum((Fraction(float(v.real)) ** 2 + Fraction(float(v.imag)) ** 2 for v in y),
               Fraction(0))


def run_geometry(M: int, N: int, contract, verbose: bool = True) -> dict:
    """One (M, N) geometry: H0 calibration, disjoint H0 test, and the H1 grid."""
    L = num_legal_windows(N, M)
    t_start = time.perf_counter()
    cache: dict = {}

    def detect(y, x):
        key = (_sha(y), _sha(x))
        if key not in cache:
            cache[key] = glrt_detect(y, x, contract=contract)
        return cache[key]

    def stat_T(y, x):
        return detect(y, x).T

    def stat_rho(y, x):
        return detect(y, x).rho

    # ---- H0 calibration sample -------------------------------------
    calib_seeds = [seed_for("stage4a", "h0calib", M, N, i) for i in range(N_CALIB)]
    calib = []
    for s in calib_seeds:
        y, _ = h0_record(N, sigma2=SIGMA2, seed=s)
        x = np.asarray(detect_x(M), dtype=np.complex128)
        r = detect(y, x)
        calib.append({"seed": s, "y_sha256": _sha(y), "T": r.T, "rho": r.rho,
                      "mf": matched_filter_statistic(y, x),
                      "energy": energy_detector_statistic(y, x),
                      "status": r.certification_status})
    # ---- H0 test sample, disjoint seeds -----------------------------
    test_seeds = [seed_for("stage4a", "h0test", M, N, i) for i in range(N_TEST)]
    assert not (set(calib_seeds) & set(test_seeds)), "calibration/test seeds must be disjoint"
    h0_test = []
    for s in test_seeds:
        y, _ = h0_record(N, sigma2=SIGMA2, seed=s)
        x = detect_x(M)
        h0_test.append((y, x))

    thresholds = {}
    for name, vals in (("T", [c["T"] for c in calib]),
                       ("rho", [c["rho"] for c in calib]),
                       ("matched_filter", [c["mf"] for c in calib]),
                       ("energy_detector", [c["energy"] for c in calib])):
        thresholds[name] = {str(p): calibrate_threshold(vals, p) for p in TARGET_PFAS}

    # evaluate the cheap baselines through the shared tool, and the GLRT through a
    # memoised wrapper so no record is solved twice
    evals = {}
    for name, fn in (("matched_filter", matched_filter_statistic),
                     ("energy_detector", energy_detector_statistic),
                     ("proposed_glrt_T", stat_T), ("proposed_glrt_rho", stat_rho)):
        eta = thresholds["T" if name == "proposed_glrt_T" else
                         "rho" if name == "proposed_glrt_rho" else name]["0.05"]["eta"]
        ev = evaluate_detector(fn, h0_test, [], eta)
        ev["target_pfa"] = 0.05
        ev["n_calibration"] = N_CALIB
        ev["calibration_resolution"] = 1.0 / N_CALIB
        ev["can_validate_1e_minus_3"] = N_CALIB >= 10000
        evals[name] = ev

    # ---- H1 grid ----------------------------------------------------
    rows = []
    n_bound_violations = 0
    n_accounting_violations = 0
    n_dominance_violations = 0
    for mode in SEGMENTATION_MODES:
        for snr in SNRS:
            for i in range(N_H1_PER_CELL):
                s = seed_for("stage4a", "h1", M, N, mode, snr, i)
                y, x, tr = h1_record(M, N, snr_db=snr, sigma2=SIGMA2, mode=mode, seed=s)
                r = detect(y, x)
                r.decide(sigma2=SIGMA2,
                         eta=thresholds["T"]["0.05"]["eta"],
                         eta_rho=thresholds["rho"]["0.05"]["eta"])
                norm2 = _exact_norm2(y)
                t = Fraction(r.T_exact)
                bounded = Fraction(0) <= t <= norm2
                n_bound_violations += (not bounded)
                accounted = (r.n_windows_exact_solved + r.n_windows_valid_pruned
                             == r.n_windows_scored == L)
                n_accounting_violations += (not accounted)
                mf = matched_filter_statistic(y, x)
                en = energy_detector_statistic(y, x)
                orc = oracle_phase_aware_statistic(y, x, tr.m_true_samplewise)
                # Pointwise dominance is a THEOREM, not an empirical tendency: the GLRT's
                # feasible set contains (k, m_true) and contains m = 1, so T >= T_oracle
                # and T >= T_MF on every record.  The baselines are float64 while T is
                # exact, so a relative tolerance of 1e-9 absorbs their rounding only.
                tol_mf, tol_orc = 1e-9 * max(1.0, mf), 1e-9 * max(1.0, orc)
                ge_mf, ge_orc = r.T >= mf - tol_mf, r.T >= orc - tol_orc
                n_dominance_violations += (not ge_mf) + (not ge_orc)
                rows.append({
                    "mode": mode, "snr_db": snr, "replicate": i, "seed": s,
                    "y_sha256": _sha(y), "x_sha256": _sha(x),
                    "k_true": int(tr.k_true), "k_hat": int(r.k_hat),
                    "delay_correct": bool(r.k_hat == tr.k_true),
                    "n_control_segments": int(tr.n_control_segments),
                    "n_observable_transitions": int(tr.n_observable_transitions),
                    "T": r.T, "T_exact": r.T_exact,
                    "rho": r.rho, "rho_lo": r.rho_lo, "rho_hi": r.rho_hi,
                    "y_norm2": r.y_norm2,
                    "statistic_within_bounds": bool(bounded),
                    "window_accounting_ok": bool(accounted),
                    "n_windows_scored": r.n_windows_scored,
                    "n_windows_exact_solved": r.n_windows_exact_solved,
                    "n_windows_valid_pruned": r.n_windows_valid_pruned,
                    "certification_status": r.certification_status,
                    "safety_level": r.safety_level,
                    "ser_gauge_aligned": _ser_gauge_aligned(r.symbols_raw, tr.m_true_samplewise),
                    "matched_filter": mf, "energy_detector": en, "oracle_phase_aware": orc,
                    "glrt_ge_mf": bool(ge_mf),
                    "glrt_strictly_gt_mf": bool(r.T > mf + tol_mf),
                    "glrt_ge_oracle": bool(ge_orc),
                    "glrt_strictly_gt_oracle": bool(r.T > orc + tol_orc),
                    "glrt_equals_oracle": bool(abs(r.T - orc) <= tol_orc),
                    "known_variance_decision": r.known_variance["decision"],
                    "unknown_variance_decision": r.unknown_variance["decision"],
                    "degenerate_flags": list(r.degenerate_flags),
                    "total_s": r.timings_s.get("total_s"),
                })
    # ---- full-window (no pruning) reference on a subset -------------
    fw_checks = []
    for mode in SEGMENTATION_MODES:
        s = seed_for("stage4a", "fullwindow", M, N, mode)
        y, x, _ = h1_record(M, N, snr_db=0.0, sigma2=SIGMA2, mode=mode, seed=s)
        r = detect(y, x)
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

    # ---- aggregates -------------------------------------------------
    def agg(sel):
        sub = [r for r in rows if sel(r)]
        if not sub:
            return None
        return {
            "n": len(sub),
            "delay_accuracy": sum(r["delay_correct"] for r in sub) / len(sub),
            "mean_ser_gauge_aligned": sum(r["ser_gauge_aligned"] for r in sub) / len(sub),
            "n_certified": sum(r["certification_status"] in CERTIFIED for r in sub),
            "n_glrt_strictly_gt_mf": sum(r["glrt_strictly_gt_mf"] for r in sub),
            "n_glrt_strictly_gt_oracle": sum(r["glrt_strictly_gt_oracle"] for r in sub),
            "n_glrt_equals_oracle": sum(r["glrt_equals_oracle"] for r in sub),
            "mean_T": sum(r["T"] for r in sub) / len(sub),
            "mean_mf": sum(r["matched_filter"] for r in sub) / len(sub),
            "mean_oracle": sum(r["oracle_phase_aware"] for r in sub) / len(sub),
            "mean_rho": sum(r["rho"] for r in sub) / len(sub),
            "n_detected_known_variance": sum(r["known_variance_decision"] == "H1" for r in sub),
            "n_detected_unknown_variance": sum(r["unknown_variance_decision"] == "H1" for r in sub),
            "n_unresolved_unknown_variance": sum(
                r["unknown_variance_decision"] == DECISION_UNRESOLVED for r in sub),
            "mean_total_s": sum(r["total_s"] or 0.0 for r in sub) / len(sub),
        }

    out = {
        "M": M, "N": N, "L": L, "N_over_M": N / M,
        "n_h1_records": len(rows), "n_h0_calibration": N_CALIB, "n_h0_test": N_TEST,
        "sigma2": SIGMA2,
        "thresholds": thresholds,
        "h0_evaluation": evals,
        "by_snr": {str(s): agg(lambda r, s=s: r["snr_db"] == s) for s in SNRS},
        "by_mode": {m: agg(lambda r, m=m: r["mode"] == m) for m in SEGMENTATION_MODES},
        "overall": agg(lambda r: True),
        "n_statistic_bound_violations": n_bound_violations,
        "n_window_accounting_violations": n_accounting_violations,
        "n_pointwise_dominance_violations": n_dominance_violations,
        "n_h1_certified": sum(r["certification_status"] in CERTIFIED for r in rows),
        "n_h0_certified": sum(c["status"] in CERTIFIED for c in calib),
        "full_window_reference": fw_checks,
        "n_full_window_identical": sum(f["identical"] for f in fw_checks),
        "rows": rows,
        "h0_calibration_rows": calib,
        "elapsed_s": time.perf_counter() - t_start,
    }
    if verbose:
        o = out["overall"]
        print(f"  M={M:3d} N={N:4d} L={L:4d}  h1={len(rows)} "
              f"cert={out['n_h1_certified']}/{len(rows)} "
              f"delay_acc={o['delay_accuracy']:.3f} ser={o['mean_ser_gauge_aligned']:.3f} "
              f"bounds_bad={n_bound_violations} acct_bad={n_accounting_violations} "
              f"dominance_bad={n_dominance_violations} "
              f"fw_identical={out['n_full_window_identical']}/{len(fw_checks)} "
              f"{out['elapsed_s']:.1f}s", flush=True)
        for s in SNRS:
            a = out["by_snr"][str(s)]
            print(f"      snr={s:>5}: delay={a['delay_accuracy']:.3f} "
                  f"ser={a['mean_ser_gauge_aligned']:.3f} "
                  f"mf={a['mean_mf']:.4f} glrt={a['mean_T']:.4f} "
                  f"oracle={a['mean_oracle']:.4f} "
                  f"glrt>mf {a['n_glrt_strictly_gt_mf']}/{a['n']} "
                  f"glrt>oracle {a['n_glrt_strictly_gt_oracle']}/{a['n']}", flush=True)
    return out


_X_CACHE: dict = {}


def detect_x(M: int):
    """The receiver's own LFM reference.  Depends on M only -- never on the truth."""
    if M not in _X_CACHE:
        from ..model import lfm_reference
        _X_CACHE[M] = lfm_reference(M, 8e-6, 10e6)
    return _X_CACHE[M]


def _source_hashes() -> dict:
    out = {}
    for d in (STAGE_DIR, STAGE_DIR.parent / "stage3b_r1_4"):
        for p in sorted(d.glob("*.py")):
            out[str(p.relative_to(STAGE_DIR.parent))] = hashlib.sha256(p.read_bytes()).hexdigest()
    return out


def main() -> int:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    contract = run_environment_contract()
    print(f"environment certifiable = {contract.certifiable}", flush=True)
    print(f"platform: {contract.platform_info['platform']}  "
          f"python {contract.platform_info['python']}  numpy {contract.platform_info['numpy']}",
          flush=True)
    geoms = [run_geometry(M, N, contract) for M, N in GEOMETRIES]

    all_seeds = {"h0_calibration": {}, "h0_test": {}, "h1": {}}
    for g in geoms:
        key = f"M{g['M']}_N{g['N']}"
        all_seeds["h0_calibration"][key] = [c["seed"] for c in g["h0_calibration_rows"]]
        all_seeds["h1"][key] = [r["seed"] for r in g["rows"]]
    for M, N in GEOMETRIES:
        all_seeds["h0_test"][f"M{M}_N{N}"] = [seed_for("stage4a", "h0test", M, N, i)
                                              for i in range(N_TEST)]
    flat = [s for grp in all_seeds.values() for v in grp.values() for s in v]
    assert len(flat) == len(set(flat)), "every seed in the manifest must be unique"

    # Aggregate the independent-test P_FA across all geometries and statistics, and count
    # how often the Wilson interval excludes the target.  Reported rather than acted on:
    # the threshold rule is NOT tuned from test results (task book Part D).
    n_cmp = 0
    n_fa = 0
    n_obs = 0
    exclusions = []
    for g in geoms:
        for name, ev in g["h0_evaluation"].items():
            ci = ev["p_fa_ci"]
            n_cmp += 1
            n_fa += ev["n_false_alarms"]
            n_obs += ev["n_h0_test"]
            if not (ci["wilson_lo"] <= 0.05 <= ci["wilson_hi"]):
                exclusions.append({"M": g["M"], "N": g["N"], "statistic": name,
                                   "n_false_alarms": ev["n_false_alarms"],
                                   "n_h0_test": ev["n_h0_test"], "p_fa": ev["p_fa"],
                                   "wilson_lo": ci["wilson_lo"], "wilson_hi": ci["wilson_hi"]})
    pfa_summary = {
        "target_pfa": 0.05,
        "n_comparisons": n_cmp,
        "n_false_alarms_total": n_fa,
        "n_h0_test_total": n_obs,
        "mean_observed_pfa": n_fa / n_obs,
        "expected_true_pfa_at_calibrated_eta": (int(math.floor(0.05 * N_CALIB)) + 1) / (N_CALIB + 1),
        "n_wilson_intervals_excluding_target": len(exclusions),
        "exclusions": exclusions,
        "interpretation": (
            "The empirical-quantile rule picks the value with exactly k_allowed=floor(p*n) "
            "exceedances, so the in-sample rate is p but the expected TRUE rate at that "
            "order statistic is (k_allowed+1)/(n+1). At n=80, p=0.05 that is 5/81=0.0617, "
            "a 23% relative overshoot, which explains why several independent-test "
            "intervals exclude 0.05. This is a derived property of the estimator, not a "
            "defect discovered by tuning on test data. The rule is left unchanged for "
            "Review; a larger calibration sample shrinks the gap as O(1/n)."),
        "statistic_was_not_tuned_on_test": True,
    }

    payload = {
        "stage": "4A",
        "purpose": ("Small-scale noncooperative GLRT smoke: derivation-backed reference "
                    "implementation, independent exact oracles, samplewise receiver. "
                    "NOT a formal Pd-Pfa campaign; M=320/N=3200 is Stage 4B."),
        "scope": {"M": sorted({m for m, _ in GEOMETRIES}),
                  "geometries": [list(g) for g in GEOMETRIES],
                  "snrs_db": list(SNRS), "segmentation_modes": list(SEGMENTATION_MODES),
                  "n_h1_per_cell": N_H1_PER_CELL,
                  "n_h0_calibration": N_CALIB, "n_h0_test": N_TEST,
                  "target_pfas": list(TARGET_PFAS), "sigma2": SIGMA2},
        "receiver_model": "samplewise_S_is_I_M_B_equals_M",
        "inner_route_policy": {"allow_exact_enumeration": False, "allow_exact_sweep": True,
                               "reason": "4^B enumeration measured 3028x slower at B=8 "
                                         "with an identical exact statistic"},
        "environment": contract.as_dict(),
        "geometries": geoms,
        "totals": {
            "n_h1_records": sum(g["n_h1_records"] for g in geoms),
            "n_h0_calibration": sum(g["n_h0_calibration"] for g in geoms),
            "n_h0_test": sum(g["n_h0_test"] for g in geoms),
            "n_h1_certified": sum(g["n_h1_certified"] for g in geoms),
            "n_statistic_bound_violations": sum(g["n_statistic_bound_violations"] for g in geoms),
            "n_window_accounting_violations": sum(g["n_window_accounting_violations"] for g in geoms),
            "n_pointwise_dominance_violations": sum(
                g["n_pointwise_dominance_violations"] for g in geoms),
            "n_full_window_checks": sum(len(g["full_window_reference"]) for g in geoms),
            "n_full_window_identical": sum(g["n_full_window_identical"] for g in geoms),
        },
        "threshold_honesty": {
            "calibration_resolution": 1.0 / N_CALIB,
            "can_validate_pfa_1e_minus_3": False,
            "statement": (
                f"{N_CALIB} calibration records give a resolution of 1/{N_CALIB} = "
                f"{1.0/N_CALIB:.4f}. A target P_FA of 1e-3 needs at least 10000 records "
                "for a crude check and far more for a tight interval. Zero false alarms "
                f"in {N_TEST} test records has an exact 95% one-sided upper bound of "
                f"{binomial_ci(0, N_TEST)['exact_upper_bound_if_zero']:.6f}, NOT 1e-3."),
            "binomial_ci_zero_at_n_test": binomial_ci(0, N_TEST),
            "binomial_ci_zero_at_30": binomial_ci(0, 30),
            "binomial_ci_zero_at_3000": binomial_ci(0, 3000),
        },
        "pfa_summary": pfa_summary,
        "oracle_pfa_not_reported_because": (
            "Under H0 there is no true QPSK sequence, so the oracle phase-aware filter is "
            "not a defined detector there without choosing an arbitrary reference "
            "modulation. It is reported on H1 only, as an upper reference."),
        "elapsed_s": time.perf_counter() - t0,
        "git": {"head": _git("rev-parse", "HEAD"), "branch": _git("branch", "--show-current"),
                "status_porcelain": _git("status", "--porcelain")},
        "python": sys.version.split()[0], "numpy": np.__version__,
        "platform": platform.platform(),
        "source_sha256": _source_hashes(),
    }
    (RESULTS_DIR / "stage4a_smoke.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    manifest = {
        "stage": "4A",
        "seed_derivation": "int(sha256('|'.join(parts))[:8], 16) % 2**31 -- never hash(str)",
        "seed_identity_patterns": {
            "h0_calibration": ["stage4a", "h0calib", "<M>", "<N>", "<i>"],
            "h0_test": ["stage4a", "h0test", "<M>", "<N>", "<i>"],
            "h1": ["stage4a", "h1", "<M>", "<N>", "<mode>", "<snr_db>", "<replicate>"],
            "full_window_reference": ["stage4a", "fullwindow", "<M>", "<N>", "<mode>"],
        },
        "n_seeds": len(flat), "all_seeds_unique": True,
        "calibration_and_test_disjoint": True,
        "seeds": all_seeds,
        "full_window_seeds": {f"M{M}_N{N}": {m: seed_for("stage4a", "fullwindow", M, N, m)
                                             for m in SEGMENTATION_MODES}
                              for M, N in GEOMETRIES},
        "input_hashes": "per-record y_sha256 / x_sha256 are in stage4a_smoke.json rows",
        "environment": contract.as_dict(),
        "git": payload["git"],
        "source_sha256": payload["source_sha256"],
        "python": sys.version.split()[0], "numpy": np.__version__,
        "platform": platform.platform(),
    }
    (RESULTS_DIR / "seed_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")

    t = payload["totals"]
    print(f"\nwrote {RESULTS_DIR / 'stage4a_smoke.json'}", flush=True)
    print(f"wrote {RESULTS_DIR / 'seed_manifest.json'}", flush=True)
    print(f"  H1={t['n_h1_records']} certified={t['n_h1_certified']}  "
          f"H0calib={t['n_h0_calibration']} H0test={t['n_h0_test']}", flush=True)
    print(f"  bound violations={t['n_statistic_bound_violations']}  "
          f"accounting violations={t['n_window_accounting_violations']}  "
          f"dominance violations={t['n_pointwise_dominance_violations']}", flush=True)
    print(f"  full-window identical={t['n_full_window_identical']}/{t['n_full_window_checks']}",
          flush=True)
    print(f"  P_FA: mean observed={pfa_summary['mean_observed_pfa']:.4f} "
          f"expected at eta={pfa_summary['expected_true_pfa_at_calibrated_eta']:.4f} "
          f"target=0.05  Wilson exclusions={pfa_summary['n_wilson_intervals_excluding_target']}"
          f"/{pfa_summary['n_comparisons']}", flush=True)
    print(f"  elapsed {payload['elapsed_s']:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())