"""Stage 5C: independent M=320 analysis (does NOT modify Stage 4B analysis.py).

Reuses the Stage 4A-R1 distribution-free tolerance bound / Clopper-Pearson / Wilson
(threshold_calibration) and the Stage 4B-R1 paired McNemar + Newcombe + Holm helpers
(paired_stats), but reads ONLY Stage 5C checkpoints and writes ONLY Stage 5C results.

Reports: per-detector per-target calibration (rank, eta, achieved confidence, per-cell and
family-wise status); P_FA on the independent H0 test (count, rate, exact one/two-sided CP CI,
Wilson); P_D / P_Miss per SNR (aggregate) and per (SNR, mode) with 95% CI; paired exact
McNemar for GLRT-T vs {MF, Energy, GLRT-rho, Genie} with Holm over the 36 (SNR x mode) cells
per family; QPSK recovery (delay acc/MAE, gauge-aligned SER, whole-frame, joint, unconditional
and conditional-on-detection); certification / accounting / degenerate counts; runtime
distributions and accelerated-sweep call counts / counters.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from ..stage4_detection_r1.baselines import DETECTOR_NAMES
from ..stage4_detection_r1.threshold_calibration import (
    VALID, binomial_ci, bonferroni_alpha, calibrate_threshold, evaluate_from_statistics,
)
from ..stage4b_detection_r1.paired_stats import holm_correction, paired_comparison
from . import protocol as P
from .campaign import CKPT_DIR, block_specs

__all__ = ["load_all", "run_analysis"]

GLRT = "glrt_T"
OTHERS = ("matched_filter", "energy_detector", "glrt_rho", "genie_phase_aware")
OUT = P.RESULTS_DIR


def load_all():
    proto = P.load_frozen_protocol()
    calib, test, h1parts = [], [], []
    calib_wall, test_wall = [], []
    for bid, family, recs in block_specs(proto):
        path = CKPT_DIR / f"{bid}.npz"
        if not path.exists():
            raise FileNotFoundError(f"missing checkpoint {bid}; run the campaign first")
        with np.load(path, allow_pickle=False) as z:
            d = {k: z[k] for k in z.files}
        if family == "h0calib":
            calib.append(d["stats"]); calib_wall.append(d["glrt_wall_s"])
        elif family == "h0test":
            test.append(d["stats"]); test_wall.append(d["glrt_wall_s"])
        else:
            h1parts.append(d)
    h1 = {k: np.concatenate([p[k] for p in h1parts], axis=0) for k in h1parts[0]}
    return {"calib": np.concatenate(calib, axis=0),
            "test": np.concatenate(test, axis=0), "h1": h1, "proto": proto,
            "calib_wall": np.concatenate(calib_wall), "test_wall": np.concatenate(test_wall)}


def _rates(h0col, h1col, eta, status, confidence):
    ev = evaluate_from_statistics(h0col, h1col, eta, confidence=confidence,
                                  calibration_status=status)
    return {k: ev[k] for k in ("eta", "n_h0_test", "n_false_alarms", "p_fa", "p_fa_ci",
                               "n_h1", "n_detections", "p_d", "p_d_ci", "p_miss",
                               "n_missed", "calibration_status")}


def _recovery(h1sub, det_mask):
    n = int(h1sub["snr"].size)
    if n == 0:
        return None
    dc, wf, ser = h1sub["delay_correct"], h1sub["whole_frame"], h1sub["ser"]
    joint = det_mask & dc & wf
    nd = int(np.sum(det_mask))
    out = {"n": n, "delay_accuracy": float(np.mean(dc)),
           "delay_mae": float(np.mean(h1sub["delay_abs_err"])),
           "mean_ser_gauge_aligned": float(np.mean(ser)),
           "whole_frame_recovery_rate": float(np.mean(wf)),
           "joint_success_rate": float(np.mean(joint)), "n_detected": nd}
    if nd:
        out["conditional_on_detection"] = {
            "n": nd, "delay_accuracy": float(np.mean(dc[det_mask])),
            "delay_mae": float(np.mean(h1sub["delay_abs_err"][det_mask])),
            "mean_ser_gauge_aligned": float(np.mean(ser[det_mask])),
            "whole_frame_recovery_rate": float(np.mean(wf[det_mask]))}
    else:
        out["conditional_on_detection"] = {"n": 0}
    return out


def _runtime_stats(w):
    w = np.asarray(w, dtype=float)
    if w.size == 0:
        return None
    return {"n": int(w.size), "mean_s": float(np.mean(w)), "median_s": float(np.median(w)),
            "p90_s": float(np.percentile(w, 90)), "max_s": float(np.max(w)),
            "total_s": float(np.sum(w))}


def run_analysis(data=None, write=True):
    data = data if data is not None else load_all()
    proto = data["proto"]
    calib, test, h1 = data["calib"], data["test"], data["h1"]
    confidence = proto["confidence"]
    snrs = list(proto["snrs_db"])
    modes = list(proto["modes"])
    afw = bonferroni_alpha(1 - confidence, len(DETECTOR_NAMES))

    cal = {}
    for d, name in enumerate(DETECTOR_NAMES):
        cal[name] = {}
        for p in proto["target_pfas"]:
            pc = calibrate_threshold(calib[:, d], p, confidence=confidence)
            pc.pop("raw_statistics", None)
            fw = calibrate_threshold(calib[:, d], p, confidence=1 - afw)
            cal[name][str(p)] = {"per_cell": pc,
                                 "family_wise": {"status": fw["status"],
                                                 "rank": fw.get("rank"),
                                                 "alpha": afw}}
    pfa = {}
    for d, name in enumerate(DETECTOR_NAMES):
        pfa[name] = {}
        for p in proto["target_pfas"]:
            c = cal[name][str(p)]["per_cell"]
            pfa[name][str(p)] = _rates(test[:, d], np.empty(0), c["eta"], c["status"],
                                       confidence)
    pd = {name: {str(p): {} for p in proto["target_pfas"]} for name in DETECTOR_NAMES}
    pd_mode = {name: {str(p): {} for p in proto["target_pfas"]} for name in DETECTOR_NAMES}
    paired = {str(p): {} for p in proto["target_pfas"]}
    recovery = {}
    eta_g005 = cal[GLRT]["0.05"]["per_cell"]["eta"]
    st_g005 = cal[GLRT]["0.05"]["per_cell"]["status"]
    gi = DETECTOR_NAMES.index(GLRT)
    for snr in snrs:
        sel = h1["snr"] == snr
        hs = {k: v[sel] for k, v in h1.items()}
        for d, name in enumerate(DETECTOR_NAMES):
            for p in proto["target_pfas"]:
                c = cal[name][str(p)]["per_cell"]
                pd[name][str(p)][str(snr)] = _rates(np.empty(0), hs["stats"][:, d],
                                                    c["eta"], c["status"], confidence)
        det_mask = (hs["stats"][:, gi] > eta_g005) if eta_g005 is not None \
            else np.zeros(int(sel.sum()), bool)
        recovery[str(snr)] = _recovery(hs, det_mask)
        for mode in modes:
            msel = sel & (h1["mode"] == mode)
            ms = {k: v[msel] for k, v in h1.items()}
            for d, name in enumerate(DETECTOR_NAMES):
                for p in proto["target_pfas"]:
                    c = cal[name][str(p)]["per_cell"]
                    pd_mode[name][str(p)].setdefault(str(snr), {})[mode] = \
                        _rates(np.empty(0), ms["stats"][:, d], c["eta"], c["status"],
                               confidence)
            mdet = (ms["stats"][:, gi] > eta_g005) if eta_g005 is not None \
                else np.zeros(int(msel.sum()), bool)
            recovery.setdefault("mode", {}).setdefault(str(snr), {})[mode] = \
                _recovery(ms, mdet)
            for p in proto["target_pfas"]:
                cg = cal[GLRT][str(p)]["per_cell"]
                a_det = (ms["stats"][:, gi] > cg["eta"]) if cg["eta"] is not None else None
                paired[str(p)].setdefault(str(snr), {})[mode] = {}
                if a_det is not None:
                    for other in OTHERS:
                        co = cal[other][str(p)]["per_cell"]
                        oi = DETECTOR_NAMES.index(other)
                        b_det = (ms["stats"][:, oi] > co["eta"]) if co["eta"] is not None else None
                        if b_det is not None:
                            paired[str(p)][str(snr)][mode][f"glrt_T_vs_{other}"] = \
                                paired_comparison(a_det, b_det, confidence)
    # Holm over the 36 (snr x mode) cells per family, per target
    holm = {}
    for p in proto["target_pfas"]:
        holm[str(p)] = {}
        for other in OTHERS:
            key = f"glrt_T_vs_{other}"
            cells, pvals = [], []
            for snr in snrs:
                for mode in modes:
                    pr = paired[str(p)][str(snr)][mode].get(key)
                    if pr is not None:
                        cells.append((snr, mode))
                        pvals.append(pr["mcnemar_exact_p"])
            h = holm_correction(pvals, alpha=0.05)
            for (snr, mode), adj, rej in zip(cells, h["adjusted"], h["reject"]):
                paired[str(p)][str(snr)][mode][key]["holm_adjusted_p"] = adj
                paired[str(p)][str(snr)][mode][key]["significant_holm"] = rej
            holm[str(p)][key] = {"n_cells": len(cells),
                                 "n_significant_raw": h.get("n_reject_raw",
                                                           sum(v < 0.05 for v in pvals)),
                                 "n_significant_holm": h.get("n_reject_holm",
                                                            sum(h["reject"]))}
    # certification / accounting / complexity
    cert = {}
    for s, c in zip(*np.unique(h1["cert_status"], return_counts=True)):
        cert[str(s)] = int(c)
    n_acct_bad = int(np.sum(h1["n_solved"] + h1["n_pruned"] != h1["n_scored"]))
    n_degen = int(np.sum(h1["degenerate"] != ""))
    accel_calls = int(np.sum(h1["sweep_used"] == "accelerated"))
    counters = {k: int(np.sum(h1[k])) for k in
                ("sw_events", "sw_intervals", "sw_block_visits", "sw_intervals_skipped",
                 "sw_candidates_evaluated", "sw_fraction_comparisons")}
    runtime = {"h0_calib": _runtime_stats(data.get("calib_wall", np.zeros(0))),
               "h0_test": _runtime_stats(data.get("test_wall", np.zeros(0))),
               "h1_by_snr": {str(s): _runtime_stats(h1["glrt_wall_s"][h1["snr"] == s]) for s in snrs},
               "h1_overall": _runtime_stats(h1["glrt_wall_s"])}
    result = {"stage": "5C", "protocol_sha256": proto["protocol_sha256"],
              "detectors": list(DETECTOR_NAMES), "target_pfas": proto["target_pfas"],
              "confidence": confidence, "alpha_family_wise": afw,
              "n_calib": int(calib.shape[0]), "n_test": int(test.shape[0]),
              "n_h1": int(h1["snr"].size),
              "calibration": cal, "p_fa": pfa, "p_d": pd, "p_d_by_mode": pd_mode,
              "paired": paired, "holm": holm, "recovery": recovery,
              "certification": cert, "n_accounting_violations": n_acct_bad,
              "n_degenerate": n_degen, "accelerated_sweep_calls": accel_calls,
              "sweep_counters_totals": counters, "runtime": runtime}
    if write:
        OUT.mkdir(parents=True, exist_ok=True)
        (OUT / "stage5c_analysis.json").write_text(
            json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    return result


if __name__ == "__main__":
    r = run_analysis()
    print("n_calib", r["n_calib"], "n_test", r["n_test"], "n_h1", r["n_h1"])
    print("cert", r["certification"], "acct_bad", r["n_accounting_violations"])
    print("holm", json.dumps(r["holm"]))