"""Stage 4B-R1 Task C output: Holm-corrected paired comparisons across geometry x SNR.

For GLRT-T vs Matched Filter and GLRT-T vs Energy Detector, over the 36 geometry x SNR
cells at the frozen target P_FA=0.05, this recomputes the paired comparison on the SAME H1
records (frozen detector-specific thresholds), adds the Newcombe paired score CI, and
applies Holm-Bonferroni across each 36-comparison family.  Raw and adjusted exact McNemar
p-values and significance before/after are reported.  No cell is dropped.

A non-rejected difference is reported as "not rejected", never as "proven equivalent".
"""
from __future__ import annotations

import numpy as np

from ..stage4_detection_r1.baselines import DETECTOR_NAMES
from ..stage4b_detection import protocol as P
from .paired_stats import holm_correction, paired_comparison
from .stratified import load_h1

__all__ = ["PAIRS", "build_comparisons"]

GLRT = "glrt_T"
PAIRS = (("glrt_T_vs_matched_filter", "matched_filter"),
         ("glrt_T_vs_energy_detector", "energy_detector"))


def build_comparisons(proto: dict, stored: dict, target: str = "0.05") -> dict:
    snrs = list(proto["snrs_db"])
    h1_by_geom = load_h1(proto)
    families = {}
    for key, other in PAIRS:
        rows = []
        for gk, g in stored["geometries"].items():
            h1 = h1_by_geom[gk]
            eta_g = g["calibration"][GLRT][target]["per_cell"]["eta"]
            eta_o = g["calibration"][other][target]["per_cell"]["eta"]
            gi = DETECTOR_NAMES.index(GLRT)
            oi = DETECTOR_NAMES.index(other)
            for snr in snrs:
                sel = h1["snr"] == snr
                a = h1["stats"][sel, gi] > eta_g
                b = h1["stats"][sel, oi] > eta_o
                pc = paired_comparison(a, b, proto["confidence"])
                pc["geometry"] = gk
                pc["snr"] = snr
                pc["threshold_glrt"] = eta_g
                pc["threshold_other"] = eta_o
                rows.append(pc)
        pvals = [r["mcnemar_exact_p"] for r in rows]
        holm = holm_correction(pvals, alpha=0.05)
        for r, adj, rej in zip(rows, holm["adjusted"], holm["reject"]):
            r["holm_adjusted_p"] = adj
            r["significant_holm"] = rej
        families[key] = {
            "other_detector": other, "target_pfa": target,
            "n_comparisons": len(rows),
            "n_significant_raw": holm["n_reject_raw"],
            "n_significant_holm": holm["n_reject_holm"],
            "holm_alpha": 0.05,
            "rows": rows,
        }
    # ---- P2-01: joint 72-item Holm sensitivity analysis -------------------
    # Pool ALL 72 exact McNemar p-values (36 MF + 36 Energy) into one family and
    # apply Holm.  This is a SENSITIVITY analysis, distinct from the two pre-defined
    # 36-item families (which are retained unchanged above).
    joint_rows = []
    for key, _ in PAIRS:
        for r in families[key]["rows"]:
            joint_rows.append((key, r))
    joint_p = [r["mcnemar_exact_p"] for _, r in joint_rows]
    joint_holm = holm_correction(joint_p, alpha=0.05)
    for (key, r), adj, rej in zip(joint_rows, joint_holm["adjusted"], joint_holm["reject"]):
        r["holm_adjusted_p_joint72"] = adj
        r["significant_joint72"] = rej
    joint = {
        "n_comparisons": len(joint_rows),
        "holm_alpha": 0.05,
        "n_significant_raw": joint_holm["n_reject_raw"],
        "n_significant_holm_joint72": joint_holm["n_reject_holm"],
        "per_family": {key: {"n_significant_raw": families[key]["n_significant_raw"],
                             "n_significant_holm_36": families[key]["n_significant_holm"]}
                       for key, _ in PAIRS},
        "interpretation": ("joint 72-item Holm is a sensitivity analysis; the two pre-defined "
                           "36-item families remain the primary confirmatory tests. Statistical "
                           "significance is NOT practical equivalence."),
    }
    return {
        "stage": "4B-R1-comparisons", "protocol_sha256": proto["protocol_sha256"],
        "target_pfa": target,
        "ci_method": "newcombe_method10 (continuity-corrected phi, paired); exact McNemar retained; "
                     "Wald and uncorrected Method 8 shown for comparison only",
        "multiplicity": "Holm-Bonferroni within each 36-cell family (6 geometries x 6 SNR); "
                        "plus a joint 72-item Holm sensitivity analysis",
        "interpretation_rule": "non-rejection is NOT proof of equivalence (no TOST margin pre-specified)",
        "families": families,
        "joint_72": joint,
    }