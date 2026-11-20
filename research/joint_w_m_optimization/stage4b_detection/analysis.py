"""Stage 4B: the frozen analyses over the persisted campaign checkpoints.

Reads the per-block ``.npz`` files written by ``campaign`` and computes, exactly as
pre-registered in the protocol:

* per (detector, geometry, target) tolerance-bound calibration, plus the family-wise
  (Bonferroni) status reported separately;
* P_FA on the independent H0 test sample, with exact one-sided and two-sided intervals;
* P_D / P_Miss per (detector, geometry, SNR, target) on the **same** H1 records;
* **paired** detector comparisons on identical H1 records at matched target P_FA
  (McNemar discordant counts and a confidence interval on the P_D difference) -- this is
  what resolves the energy-vs-GLRT question, since a pointwise statistic ordering does
  not imply a detection-probability ordering;
* post-detection recovery (delay, gauge-aligned SER, whole-frame, joint success), both
  unconditional and conditional on detection;
* certification / violation counts, runtime, and every UNRESOLVED / degenerate /
  false-alarm / miss record in detail.

No threshold is tuned here: thresholds come only from the H0 calibration statistics.
"""
from __future__ import annotations

import hashlib
import json
import math
import subprocess
from pathlib import Path

import numpy as np

from ..stage4_detection_r1.baselines import DETECTOR_NAMES
from ..stage4_detection_r1.threshold_calibration import (
    INSUFFICIENT_CALIBRATION, VALID, binom_sf, binomial_ci, bonferroni_alpha,
    calibrate_threshold, evaluate_from_statistics,
)
from . import protocol as P
from .campaign import CKPT_DIR, CERTIFIED, block_specs

__all__ = ["paired_difference", "run_analysis", "write_seed_manifest"]

Z95 = 1.959963984540054
GLRT = "glrt_T"
OTHERS = ("matched_filter", "energy_detector", "glrt_rho", "genie_phase_aware")


def paired_difference(a_detect: np.ndarray, b_detect: np.ndarray) -> dict:
    """McNemar paired comparison of two detectors on the SAME records.

    ``b`` = #(A detects, B misses), ``c`` = #(A misses, B detects).  The P_D difference is
    ``(b-c)/n``; its paired standard error is ``sqrt(b+c-(b-c)^2/n)/n``.  The exact
    two-sided McNemar p-value uses ``Bin(b+c, 0.5)``.
    """
    a = np.asarray(a_detect, dtype=bool)
    bb = np.asarray(b_detect, dtype=bool)
    n = int(a.size)
    b = int(np.sum(a & ~bb))
    c = int(np.sum(~a & bb))
    concordant = int(np.sum(a == bb))
    diff = (b - c) / n if n else 0.0
    if n:
        var = (b + c) / n ** 2 - (b - c) ** 2 / n ** 3
        se = math.sqrt(max(var, 0.0))
    else:
        se = 0.0
    m = b + c
    if m == 0:
        p_value = 1.0
    else:
        k = min(b, c)
        cdf = 1.0 - binom_sf(k + 1, m, 0.5)
        p_value = min(1.0, 2.0 * cdf)
    chi2 = (abs(b - c) - 1) ** 2 / m if m else 0.0
    return {
        "n": n, "n_both_detect": int(np.sum(a & bb)),
        "n_both_miss": int(np.sum(~a & ~bb)),
        "b_A_only": b, "c_B_only": c, "concordant": concordant,
        "p_d_A": float(np.mean(a)) if n else None,
        "p_d_B": float(np.mean(bb)) if n else None,
        "p_d_diff": diff, "se_diff": se,
        "ci95_diff": [diff - Z95 * se, diff + Z95 * se],
        "mcnemar_chi2_continuity": chi2, "mcnemar_exact_p": p_value,
        "significant_at_0.05": p_value < 0.05,
    }


def _load_geom(geom, proto):
    """Load all complete blocks of one geometry into calib/test/h1 structures."""
    M, N = geom
    gk = P.geom_key(M, N)
    calib, test = [], []
    h1_parts = []
    for bid, kind, MM, NN, recs in block_specs(proto):
        if P.geom_key(MM, NN) != gk:
            continue
        path = CKPT_DIR / f"{bid}.npz"
        if not path.exists():
            raise FileNotFoundError(f"missing checkpoint {bid}; run the campaign first")
        with np.load(path, allow_pickle=False) as z:
            data = {k: z[k] for k in z.files}
        if kind == "h0calib":
            calib.append(data["stats"])
        elif kind == "h0test":
            test.append(data["stats"])
        else:
            h1_parts.append(data)
    h1 = {}
    if h1_parts:
        for k in h1_parts[0]:
            h1[k] = np.concatenate([p[k] for p in h1_parts], axis=0)
    return {"M": M, "N": N,
            "calib": np.concatenate(calib, axis=0),
            "test": np.concatenate(test, axis=0),
            "h1": h1}


def _calibration(calib_stats, n_cells):
    """Per-target per-detector tolerance bound + family-wise status."""
    out = {}
    alpha_fw = bonferroni_alpha(1 - P.CONFIDENCE, n_cells)
    for d, name in enumerate(DETECTOR_NAMES):
        out[name] = {}
        for p in P.TARGET_PFAS:
            cal = calibrate_threshold(calib_stats[:, d], p, confidence=P.CONFIDENCE)
            cal.pop("raw_statistics", None)
            fw = calibrate_threshold(calib_stats[:, d], p, confidence=1 - alpha_fw)
            fw.pop("raw_statistics", None)
            out[name][str(p)] = {"per_cell": cal,
                                 "family_wise": {"status": fw["status"],
                                                 "rank": fw.get("rank"),
                                                 "eta": fw.get("eta"),
                                                 "minimum_n_required": fw.get("minimum_n_required"),
                                                 "alpha": alpha_fw}}
    return out


def _decisions(stats_col, eta, status):
    if eta is None or status != VALID:
        return None
    return stats_col > eta


def _rates_block(h0_col, h1_col, eta, status):
    ev = evaluate_from_statistics(h0_col, h1_col, eta, confidence=P.CONFIDENCE,
                                  calibration_status=status)
    return {k: ev[k] for k in ("eta", "n_h0_test", "n_false_alarms", "p_fa", "p_fa_ci",
                               "n_h1", "n_detections", "p_d", "p_d_ci", "p_miss",
                               "n_missed", "calibration_status", "formal_rates_withheld")}


def _recovery(h1, det_mask):
    n = int(h1["snr"].size)
    if n == 0:
        return None
    dc = h1["delay_correct"]
    wf = h1["whole_frame"]
    ser = h1["ser"]
    detected = det_mask if det_mask is not None else np.zeros(n, dtype=bool)
    joint = detected & dc & wf
    out = {
        "n": n,
        "delay_accuracy": float(np.mean(dc)),
        "delay_mae": float(np.mean(h1["delay_abs_err"])),
        "mean_ser_gauge_aligned": float(np.mean(ser)),
        "whole_frame_recovery_rate": float(np.mean(wf)),
        "joint_success_rate": float(np.mean(joint)),
        "n_detected": int(np.sum(detected)),
    }
    nd = int(np.sum(detected))
    if nd:
        out["conditional_on_detection"] = {
            "n": nd,
            "delay_accuracy": float(np.mean(dc[detected])),
            "mean_ser_gauge_aligned": float(np.mean(ser[detected])),
            "whole_frame_recovery_rate": float(np.mean(wf[detected])),
        }
    else:
        out["conditional_on_detection"] = {"n": 0}
    return out


def write_seed_manifest(proto: dict) -> dict:
    """Full seed manifest: every root seed by family/geometry, the stream scheme, source
    hashes and the protocol hash.  Per-record y/x SHA256 live in the checkpoints."""
    seeds = {"h0_calibration": {}, "h0_test": {}, "h1": {}, "m320": []}
    for M, N in [tuple(g) for g in proto["geometries"]]:
        gk = P.geom_key(M, N)
        seeds["h0_calibration"][gk] = [s for s, _ in P.iter_h0(M, N, "h0calib")]
        seeds["h0_test"][gk] = [s for s, _ in P.iter_h0(M, N, "h0test")]
        seeds["h1"][gk] = [{"seed": s, "mode": m, "snr": snr, "rep": r}
                           for s, m, snr, r in P.iter_h1(M, N)]
    seeds["m320"] = [{"seed": s, "hyp": h, "i": i} for s, h, i in P.iter_m320()]
    src_hashes = {}
    for p in sorted(P.STAGE_DIR.glob("*.py")):
        src_hashes[p.name] = hashlib.sha256(p.read_bytes()).hexdigest()
    try:
        head = subprocess.run(("git", "rev-parse", "HEAD"), capture_output=True,
                              text=True, timeout=60).stdout.strip()
    except Exception:
        head = "<unavailable>"
    manifest = {
        "stage": "4B", "protocol_sha256": proto["protocol_sha256"],
        "git_head": head,
        "seed_derivation": proto["seed_derivation"],
        "seed_identity_patterns": proto["seed_identity_patterns"],
        "random_stream_scheme": {
            "root": "np.random.SeedSequence(root_seed)",
            "children": "root.spawn(5)",
            "stream_names": ["segmentation", "state", "delay", "gain", "noise"],
            "spawn_keys": [[i] for i in range(5)],
            "bit_generator": "PCG64",
            "independence_claim": ("SeedSequence spawning is the standard reproducible "
                                   "scheme; finite tests verify reproducibility and "
                                   "provenance, NOT a mathematical proof of independence"),
        },
        "seeds_unique": proto["seeds_unique"],
        "seed_families_disjoint": proto["seed_families_disjoint"],
        "n_seeds_total": proto["n_seeds_total"],
        "seeds": seeds,
        "per_record_input_hashes": "y_sha256 / x_sha256 in results/checkpoints/*.npz",
        "source_sha256": src_hashes,
    }
    P.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    (P.RESULTS_DIR / "seed_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    return manifest


def run_analysis(write: bool = True) -> dict:
    proto = P.load_frozen_protocol()
    proto_hash = proto["protocol_sha256"]
    n_cells = P.n_cells_per_target()
    geoms = [tuple(g) for g in proto["geometries"]]
    snrs = list(proto["snrs_db"])

    per_geom = {}
    failures = []
    totals = {"n_h1": 0, "n_h0_calibration": 0, "n_h0_test": 0,
              "n_h1_certified": 0, "n_unresolved": 0, "n_degenerate": 0,
              "n_bound_bad": 0, "n_acct_bad": 0, "n_dom_bad": 0}
    for geom in geoms:
        g = _load_geom(geom, proto)
        M, N = g["M"], g["N"]
        gk = P.geom_key(M, N)
        calib, test, h1 = g["calib"], g["test"], g["h1"]
        cal = _calibration(calib, n_cells)
        # P_FA per detector per target (independent test)
        pfa = {}
        for name in DETECTOR_NAMES:
            d = DETECTOR_NAMES.index(name)
            pfa[name] = {}
            for p in P.TARGET_PFAS:
                c = cal[name][str(p)]["per_cell"]
                pfa[name][str(p)] = _rates_block(test[:, d], np.empty(0), c["eta"], c["status"])
        # P_D / P_Miss per SNR, paired comparisons, recovery
        pd = {name: {str(p): {} for p in P.TARGET_PFAS} for name in DETECTOR_NAMES}
        paired = {str(p): {} for p in P.TARGET_PFAS}
        recovery = {}
        glrt_eta_005 = cal[GLRT]["0.05"]["per_cell"]["eta"]
        glrt_status_005 = cal[GLRT]["0.05"]["per_cell"]["status"]
        for snr in snrs:
            sel = h1["snr"] == snr
            hs = {k: v[sel] for k, v in h1.items()}
            n_s = int(sel.sum())
            for name in DETECTOR_NAMES:
                d = DETECTOR_NAMES.index(name)
                for p in P.TARGET_PFAS:
                    c = cal[name][str(p)]["per_cell"]
                    pd[name][str(p)][str(snr)] = _rates_block(
                        np.empty(0), hs["stats"][:, d], c["eta"], c["status"])
            # paired: GLRT-T vs each other detector at each target
            for p in P.TARGET_PFAS:
                cg = cal[GLRT][str(p)]["per_cell"]
                a_det = _decisions(hs["stats"][:, DETECTOR_NAMES.index(GLRT)],
                                   cg["eta"], cg["status"])
                paired[str(p)][str(snr)] = {}
                if a_det is not None:
                    for other in OTHERS:
                        co = cal[other][str(p)]["per_cell"]
                        b_det = _decisions(hs["stats"][:, DETECTOR_NAMES.index(other)],
                                           co["eta"], co["status"])
                        if b_det is not None:
                            paired[str(p)][str(snr)][f"glrt_T_vs_{other}"] = \
                                paired_difference(a_det, b_det)
            det_mask = _decisions(hs["stats"][:, DETECTOR_NAMES.index(GLRT)],
                                  glrt_eta_005, glrt_status_005)
            recovery[str(snr)] = _recovery(hs, det_mask)
        # overall recovery (all SNR)
        det_all = _decisions(h1["stats"][:, DETECTOR_NAMES.index(GLRT)],
                             glrt_eta_005, glrt_status_005)
        recovery["overall"] = _recovery(h1, det_all)
        # certification / violations / runtime
        cert = {}
        for s in np.unique(h1["cert_status"]):
            cert[str(s)] = int(np.sum(h1["cert_status"] == s))
        n_h1 = int(h1["snr"].size)
        runtime = {}
        # glrt time per record is stored; baselines are cheap and re-derived in campaign
        runtime["glrt_mean_ms"] = float(np.mean(h1["glrt_time"]) * 1000) if n_h1 else None
        # failure detail: UNRESOLVED / degenerate H1 records
        bad = (~np.isin(h1["cert_status"], CERTIFIED)) | (h1["degenerate"] != "")
        for j in np.flatnonzero(bad):
            failures.append({
                "geometry": gk, "seed": int(h1["seeds"][j]),
                "snr": float(h1["snr"][j]), "mode": str(h1["mode"][j]),
                "y_sha256": str(h1["y_sha"][j]),
                "cert_status": str(h1["cert_status"][j]),
                "degenerate": str(h1["degenerate"][j]),
                "T_exact": str(h1["T_exact"][j]),
            })
        per_geom[gk] = {
            "M": M, "N": N, "n_h1": n_h1,
            "n_h0_calibration": int(calib.shape[0]), "n_h0_test": int(test.shape[0]),
            "calibration": cal, "p_fa": pfa, "p_d": pd, "paired": paired,
            "recovery": recovery,
            "certification": cert,
            "n_h1_certified": int(np.sum(np.isin(h1["cert_status"], CERTIFIED))),
            "n_unresolved": int(np.sum(~np.isin(h1["cert_status"], CERTIFIED))),
            "n_degenerate": int(np.sum(h1["degenerate"] != "")),
            "n_bound_bad": int(np.sum(~h1["bound_ok"])),
            "n_acct_bad": int(np.sum(~h1["acct_ok"])),
            "n_dom_bad": int(np.sum(~h1["dom_ok"])),
            "runtime": runtime,
        }
        totals["n_h1"] += n_h1
        totals["n_h0_calibration"] += int(calib.shape[0])
        totals["n_h0_test"] += int(test.shape[0])
        totals["n_h1_certified"] += per_geom[gk]["n_h1_certified"]
        totals["n_unresolved"] += per_geom[gk]["n_unresolved"]
        totals["n_degenerate"] += per_geom[gk]["n_degenerate"]
        totals["n_bound_bad"] += per_geom[gk]["n_bound_bad"]
        totals["n_acct_bad"] += per_geom[gk]["n_acct_bad"]
        totals["n_dom_bad"] += per_geom[gk]["n_dom_bad"]

    result = {
        "stage": "4B", "protocol_sha256": proto_hash,
        "detectors": list(DETECTOR_NAMES), "target_pfas": list(P.TARGET_PFAS),
        "confidence": P.CONFIDENCE, "n_cells_per_target": n_cells,
        "totals": totals, "geometries": per_geom,
        "failure_records": failures,
        "notes": {
            "family_wise_p0.001": "INSUFFICIENT at n=3000 (needs n>=6394); per-cell only",
            "paired_comparison": "McNemar on identical H1 records at matched target P_FA",
            "recovery_reference": "conditional metrics use glrt_T detection at target P_FA=0.05",
            "three_quantities": "statistic magnitude / P_D at matched P_FA / post-detection recovery are distinct",
        },
    }
    if write:
        P.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        (P.RESULTS_DIR / "stage4b_analysis.json").write_text(
            json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
        write_seed_manifest(proto)
    return result


if __name__ == "__main__":
    res = run_analysis()
    print(json.dumps(res["totals"], indent=2))
    print(f"failure records: {len(res['failure_records'])}")