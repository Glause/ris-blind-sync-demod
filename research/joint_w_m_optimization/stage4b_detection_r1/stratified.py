"""Stage 4B-R1 Task B: geometry x SNR x modulation-mode stratified analysis.

Reads the existing H1 checkpoints (which carry a per-record ``mode`` label) and the frozen
detector-specific thresholds from the stored ``stage4b_analysis.json``.  It does NOT
recalibrate per mode -- every mode uses the SAME frozen H0-calibrated threshold, exactly as
the protocol requires.  No true segmentation is passed to any detector; the receiver model
is samplewise and the ``mode`` label is used only to *group* the already-computed results.

For each (geometry, SNR, mode) it reports:

* Detection: H1 sample count and P_D (with exact binomial CI) for all five detectors.
* Recovery (proposed GLRT-T): delay accuracy / MAE, gauge-aligned SER, whole-frame
  recovery, joint success, and conditional-on-detection recovery.

Sample sizes are small (M=8/16: 60 per cell; M=32: 250), so these are **descriptive**
stratifications, not significance tests.  Sample-count conservation is checked against the
aggregate.
"""
from __future__ import annotations

import numpy as np

from ..stage4_detection_r1.baselines import DETECTOR_NAMES
from ..stage4_detection_r1.threshold_calibration import binomial_ci
from ..stage4b_detection import protocol as P
from ..stage4b_detection.campaign import CKPT_DIR, block_specs

__all__ = ["MODES", "load_h1", "stratified_analysis"]

MODES = ("uniform_short", "uniform_medium", "uniform_long",
         "nonuniform", "random_blocks", "samplewise")
GLRT = "glrt_T"


def load_h1(proto: dict) -> dict:
    """Load all H1 blocks per geometry, keeping mode/snr/recovery arrays."""
    out = {}
    for bid, kind, M, N, recs in block_specs(proto):
        if kind != "h1":
            continue
        gk = P.geom_key(M, N)
        with np.load(CKPT_DIR / f"{bid}.npz", allow_pickle=False) as z:
            data = {k: z[k] for k in z.files}
        out.setdefault(gk, []).append(data)
    merged = {}
    for gk, parts in out.items():
        merged[gk] = {k: np.concatenate([p[k] for p in parts], axis=0) for k in parts[0]}
    return merged


def _prop_ci(k: int, n: int, confidence):
    if n == 0:
        return None
    ci = binomial_ci(int(k), n, confidence)
    return {"exact_two_sided_lower": ci["exact_two_sided_lower"],
            "exact_two_sided_upper": ci["exact_two_sided_upper"],
            "wilson_lo": ci["wilson_lo"], "wilson_hi": ci["wilson_hi"]}


def _pd(stats_col, eta, confidence):
    n = int(stats_col.size)
    if eta is None or n == 0:
        return {"n": n, "n_detections": None, "p_d": None, "p_d_ci": None}
    det = int(np.sum(stats_col > eta))
    return {"n": n, "n_detections": det, "p_d": det / n,
            "p_d_ci": _prop_ci(det, n, confidence)}


def _recovery(h1sub, det_mask, confidence):
    n = int(h1sub["snr"].size)
    if n == 0:
        return None
    dc = h1sub["delay_correct"]
    wf = h1sub["whole_frame"]
    ser = h1sub["ser"]
    joint = det_mask & dc & wf
    nd = int(np.sum(det_mask))
    out = {
        "n": n,
        "delay_accuracy": float(np.mean(dc)),
        "delay_mae": float(np.mean(h1sub["delay_abs_err"])),
        "mean_ser_gauge_aligned": float(np.mean(ser)),
        "whole_frame_recovery_rate": float(np.mean(wf)),
        "joint_success_rate": float(np.mean(joint)),
        "n_detected": nd,
        "whole_frame_ci": _prop_ci(int(np.sum(wf)), n, confidence),
    }
    if nd:
        out["conditional_on_detection"] = {
            "n": nd,
            "delay_accuracy": float(np.mean(dc[det_mask])),
            "delay_mae": float(np.mean(h1sub["delay_abs_err"][det_mask])),
            "mean_ser_gauge_aligned": float(np.mean(ser[det_mask])),
            "whole_frame_recovery_rate": float(np.mean(wf[det_mask])),
        }
    else:
        out["conditional_on_detection"] = {"n": 0}
    return out


def stratified_analysis(proto: dict, stored: dict) -> dict:
    """Stratify by geometry x SNR x mode using the frozen thresholds from ``stored``."""
    confidence = proto["confidence"]
    snrs = list(proto["snrs_db"])
    h1_by_geom = load_h1(proto)
    strata = {}
    conservation = []
    for gk, g in stored["geometries"].items():
        h1 = h1_by_geom[gk]
        cal = g["calibration"]
        eta = {name: cal[name]["0.05"]["per_cell"]["eta"] for name in DETECTOR_NAMES}
        eta_glrt = eta[GLRT]
        per_snr_mode = {}
        geom_total = 0
        for snr in snrs:
            sel_snr = h1["snr"] == snr
            n_snr = int(sel_snr.sum())
            mode_counts = {}
            for mode in MODES:
                sel = sel_snr & (h1["mode"] == mode)
                n = int(sel.sum())
                mode_counts[mode] = n
                hs = {k: v[sel] for k, v in h1.items()}
                det = {name: _pd(hs["stats"][:, d], eta[name], confidence)
                       for d, name in enumerate(DETECTOR_NAMES)}
                det_mask = (hs["stats"][:, DETECTOR_NAMES.index(GLRT)] > eta_glrt) \
                    if eta_glrt is not None else np.zeros(n, dtype=bool)
                rec = _recovery(hs, det_mask, confidence)
                per_snr_mode.setdefault(str(snr), {})[mode] = {
                    "n": n, "detection": det, "recovery_glrt_T": rec,
                    "n_control_segments_mean": float(np.mean(hs["n_ctrl"])) if n else None,
                    "n_observable_transitions_mean": float(np.mean(hs["n_obs"])) if n else None,
                }
            # conservation: modes sum to the SNR total
            s = sum(mode_counts.values())
            conservation.append({"geometry": gk, "snr": snr, "n_snr_total": n_snr,
                                 "n_modes_sum": s, "ok": s == n_snr,
                                 "per_mode": mode_counts})
            geom_total += n_snr
        conservation.append({"geometry": gk, "snr": "ALL", "n_snr_total": int(h1["snr"].size),
                             "n_modes_sum": geom_total, "ok": geom_total == int(h1["snr"].size)})
        strata[gk] = per_snr_mode
    all_ok = all(c["ok"] for c in conservation)
    return {
        "stage": "4B-R1-stratified", "protocol_sha256": proto["protocol_sha256"],
        "modes": list(MODES), "detectors": list(DETECTOR_NAMES),
        "threshold_source": "frozen stage4b_analysis.json per-cell H0 calibration (p=0.05); "
                            "NOT recalibrated per mode",
        "confidence": confidence,
        "descriptive_only": "M=8/16: 60/cell, M=32: 250/cell; no significance claims",
        "strata": strata,
        "sample_conservation": conservation,
        "sample_conservation_all_ok": all_ok,
    }