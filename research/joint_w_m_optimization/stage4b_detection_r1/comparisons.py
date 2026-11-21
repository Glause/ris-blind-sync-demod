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
    return {
        "stage": "4B-R1-comparisons", "protocol_sha256": proto["protocol_sha256"],
        "target_pfa": target,
        "ci_method": "newcombe_hybrid_wilson_score_method10 (paired); exact McNemar retained; "
                     "Wald shown for comparison only",
        "multiplicity": "Holm-Bonferroni within each 36-cell family (6 geometries x 6 SNR)",
        "interpretation_rule": "non-rejection is NOT proof of equivalence (no TOST margin pre-specified)",
        "families": families,
    }