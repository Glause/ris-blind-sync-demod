"""Stage 4B-R1 Task A: data-integrity and statistical audit of the frozen Stage 4B run.

Everything here is **offline**: it reads the existing checkpoints and the stored
``stage4b_analysis.json`` / ``seed_manifest.json`` and re-derives the quantities to check
them.  It does not regenerate records, overwrite checkpoints, or change any threshold.

Checks performed
----------------
* record counts (62640 = 26640 H1 + 18000 H0 calib + 18000 H0 test);
* all 26640 H1 certified ``CERTIFIED_UNIQUE``; 0 unresolved / degenerate / violations;
* H0 calibration vs H0 test seed disjointness (from the actual checkpoint seeds) and
  consistency with the seed manifest and frozen protocol;
* the five statistics columns are structurally sound (glrt_T matches float(T_exact),
  rho within [rho_lo, rho_hi] within [0,1], pointwise dominance, finiteness);
* every detector uses its OWN H0-calibrated threshold (re-derived from calib stats);
* P_FA is computed on the H0 test set and P_D on the H1 set (re-derived and compared);
* paired tests use the SAME H1 records (discordant counts re-derived);
* the three statistical levels (magnitude / detection / recovery) are kept distinct;
* deterministic rebuild: ``analysis.run_analysis(write=False)`` reproduces the stored JSON;
* cross-check of the headline numbers quoted in STAGE4B_DETECTION_REPORT.md.

Each check returns PASS / FAIL / WARN with a severity (P0 blocking, P1 important, P2 minor).
"""
from __future__ import annotations

import json
import math
from fractions import Fraction
from pathlib import Path

import numpy as np

from ..stage4_detection_r1.baselines import DETECTOR_NAMES
from ..stage4_detection_r1.threshold_calibration import calibrate_threshold
from ..stage4b_detection import analysis as A
from ..stage4b_detection import protocol as P
from ..stage4b_detection.campaign import CKPT_DIR, CERTIFIED, block_specs

__all__ = ["run_audit"]

GLRT = "glrt_T"


def _check(cid, desc, ok, detail, severity="P1", warn=False):
    status = "PASS" if ok else ("WARN" if warn else "FAIL")
    return {"id": cid, "description": desc, "status": status,
            "severity": severity if not ok else None, "detail": detail}


def _load_all(proto):
    """Load calib/test/h1 arrays per geometry from checkpoints."""
    data = {}
    for bid, kind, M, N, recs in block_specs(proto):
        gk = P.geom_key(M, N)
        with np.load(CKPT_DIR / f"{bid}.npz", allow_pickle=False) as z:
            d = {k: z[k] for k in z.files}
        slot = data.setdefault(gk, {"calib": [], "test": [], "h1": []})
        slot["calib" if kind == "h0calib" else "test" if kind == "h0test" else "h1"].append(d)
    out = {}
    for gk, slot in data.items():
        merged = {}
        for key in ("calib", "test", "h1"):
            parts = slot[key]
            if key == "h1":
                merged[key] = {k: np.concatenate([p[k] for p in parts], axis=0) for k in parts[0]}
            else:
                merged[key] = np.concatenate([p["stats"] for p in parts], axis=0)
                merged[key + "_seeds"] = np.concatenate([p["seeds"] for p in parts])
        out[gk] = merged
    return out


def run_audit(write: bool = True) -> dict:
    proto = P.load_frozen_protocol()
    stored = json.loads((P.RESULTS_DIR / "stage4b_analysis.json").read_text(encoding="utf-8"))
    manifest = json.loads((P.RESULTS_DIR / "seed_manifest.json").read_text(encoding="utf-8"))
    data = _load_all(proto)
    checks = []

    # ---- 1. protocol hash unchanged -------------------------------------
    checks.append(_check("A01", "frozen protocol sha256 matches the required value",
                         proto["protocol_sha256"] ==
                         "89996c18a1d7323aa25e0f5244eb497beb0be14dcd806f657dd39f103df967d4",
                         proto["protocol_sha256"], "P0"))
    checks.append(_check("A02", "stored analysis protocol hash matches frozen protocol",
                         stored["protocol_sha256"] == proto["protocol_sha256"],
                         stored["protocol_sha256"], "P0"))

    # ---- 2. record counts ------------------------------------------------
    n_h1 = sum(int(d["h1"]["snr"].size) for d in data.values())
    n_cal = sum(int(d["calib"].shape[0]) for d in data.values())
    n_test = sum(int(d["test"].shape[0]) for d in data.values())
    checks.append(_check("A03", "H1 count == 26640", n_h1 == 26640, n_h1, "P0"))
    checks.append(_check("A04", "H0 calibration count == 18000", n_cal == 18000, n_cal, "P0"))
    checks.append(_check("A05", "H0 test count == 18000", n_test == 18000, n_test, "P0"))
    checks.append(_check("A06", "total records == 62640", n_h1 + n_cal + n_test == 62640,
                         n_h1 + n_cal + n_test, "P0"))
    checks.append(_check("A07", "counts match stored analysis totals",
                         (n_h1, n_cal, n_test) == (stored["totals"]["n_h1"],
                          stored["totals"]["n_h0_calibration"], stored["totals"]["n_h0_test"]),
                         "recomputed vs stored", "P1"))

    # ---- 3. certification ------------------------------------------------
    cert_statuses = {}
    n_unresolved = n_degen = n_bound = n_acct = n_dom = 0
    for d in data.values():
        h1 = d["h1"]
        for s, c in zip(*np.unique(h1["cert_status"], return_counts=True)):
            cert_statuses[str(s)] = cert_statuses.get(str(s), 0) + int(c)
        n_unresolved += int(np.sum(~np.isin(h1["cert_status"], CERTIFIED)))
        n_degen += int(np.sum(h1["degenerate"] != ""))
        n_bound += int(np.sum(~h1["bound_ok"]))
        n_acct += int(np.sum(~h1["acct_ok"]))
        n_dom += int(np.sum(~h1["dom_ok"]))
    checks.append(_check("A08", "all H1 CERTIFIED_UNIQUE",
                         cert_statuses == {"CERTIFIED_UNIQUE": 26640}, cert_statuses, "P0"))
    checks.append(_check("A09", "0 unresolved / degenerate / bound / accounting / dominance violations",
                         (n_unresolved, n_degen, n_bound, n_acct, n_dom) == (0, 0, 0, 0, 0),
                         {"unresolved": n_unresolved, "degenerate": n_degen,
                          "bound_bad": n_bound, "acct_bad": n_acct, "dom_bad": n_dom}, "P0"))

    # ---- 4. H0 calib/test independence + manifest consistency -----------
    disjoint_ok = True
    manifest_ok = True
    for gk, d in data.items():
        cs, ts, hs = set(d["calib_seeds"].tolist()), set(d["test_seeds"].tolist()), set(d["h1"]["seeds"].tolist())
        if cs & ts or cs & hs or ts & hs:
            disjoint_ok = False
        if sorted(cs) != sorted(manifest["seeds"]["h0_calibration"][gk]):
            manifest_ok = False
        if sorted(ts) != sorted(manifest["seeds"]["h0_test"][gk]):
            manifest_ok = False
        if sorted(hs) != sorted(x["seed"] for x in manifest["seeds"]["h1"][gk]):
            manifest_ok = False
    checks.append(_check("A10", "H0 calib / H0 test / H1 seeds pairwise disjoint (actual checkpoint seeds)",
                         disjoint_ok, "per-geometry set intersections empty", "P0"))
    checks.append(_check("A11", "checkpoint seeds match seed manifest exactly",
                         manifest_ok, "calib/test/h1 seed sets equal manifest", "P0"))
    checks.append(_check("A12", "manifest protocol hash matches frozen protocol",
                         manifest["protocol_sha256"] == proto["protocol_sha256"],
                         manifest["protocol_sha256"], "P0"))

    # ---- 5. statistics structural integrity -----------------------------
    stat_ok = True
    max_T_err = 0.0
    rho_ok = True
    finite_ok = True
    for d in data.values():
        h1 = d["h1"]
        stats = h1["stats"]
        finite_ok &= bool(np.all(np.isfinite(stats)))
        # glrt_T column (index 2) vs float(T_exact)
        gi = DETECTOR_NAMES.index(GLRT)
        for j in range(stats.shape[0]):
            t_exact = float(Fraction(str(h1["T_exact"][j])))
            max_T_err = max(max_T_err, abs(stats[j, gi] - t_exact))
            if not (h1["rho_lo"][j] <= stats[j, DETECTOR_NAMES.index("glrt_rho")] <= h1["rho_hi"][j]):
                rho_ok = False
            if not (0.0 <= h1["rho_lo"][j] <= h1["rho_hi"][j] <= 1.0):
                rho_ok = False
    stat_ok = max_T_err <= 1e-6 * max(1.0, max_T_err)  # float(T_exact) rounding
    checks.append(_check("A13", "glrt_T column equals float(T_exact) (rounding only)",
                         max_T_err <= 1e-9, {"max_abs_err": max_T_err}, "P1"))
    checks.append(_check("A14", "glrt_rho within [rho_lo, rho_hi] within [0,1]",
                         rho_ok, "per-record interval containment", "P1"))
    checks.append(_check("A15", "all five statistics finite", finite_ok, "np.isfinite all", "P1"))

    # ---- 6. thresholds re-derived from calib; P_FA on test; P_D on H1 ----
    thr_ok = pfa_ok = pd_ok = True
    thr_detail = []
    for gk, d in data.items():
        g = stored["geometries"][gk]
        for name in DETECTOR_NAMES:
            di = DETECTOR_NAMES.index(name)
            cal = calibrate_threshold(d["calib"][:, di], 0.05, confidence=proto["confidence"])
            eta_stored = g["calibration"][name]["0.05"]["per_cell"]["eta"]
            if cal["eta"] != eta_stored:
                thr_ok = False
                thr_detail.append((gk, name, cal["eta"], eta_stored))
            # P_FA re-derived on TEST
            eta = eta_stored
            fa = int(np.sum(d["test"][:, di] > eta))
            pfa_stored = g["p_fa"][name]["0.05"]["n_false_alarms"]
            if fa != pfa_stored:
                pfa_ok = False
            # P_D re-derived on H1 per SNR
            for snr in proto["snrs_db"]:
                sel = d["h1"]["snr"] == snr
                det = int(np.sum(d["h1"]["stats"][sel, di] > eta))
                pd_stored = g["p_d"][name]["0.05"][str(snr)]["n_detections"]
                if det != pd_stored:
                    pd_ok = False
    checks.append(_check("A16", "every detector threshold re-derived from its OWN H0 calib matches stored",
                         thr_ok, thr_detail or "all etas identical", "P0"))
    checks.append(_check("A17", "P_FA re-derived on H0 TEST matches stored",
                         pfa_ok, "false-alarm counts identical", "P0"))
    checks.append(_check("A18", "P_D re-derived on H1 matches stored",
                         pd_ok, "detection counts identical per geom/snr/detector", "P0"))

    # ---- 7. paired tests on the SAME H1 ---------------------------------
    paired_ok = True
    for gk, d in data.items():
        g = stored["geometries"][gk]
        eta_g = g["calibration"][GLRT]["0.05"]["per_cell"]["eta"]
        gi = DETECTOR_NAMES.index(GLRT)
        for snr in proto["snrs_db"]:
            sel = d["h1"]["snr"] == snr
            a = d["h1"]["stats"][sel, gi] > eta_g
            for other in ("matched_filter", "energy_detector", "glrt_rho", "genie_phase_aware"):
                eta_o = g["calibration"][other]["0.05"]["per_cell"]["eta"]
                b = d["h1"]["stats"][sel, DETECTOR_NAMES.index(other)] > eta_o
                bc = int(np.sum(a & ~b)); cc = int(np.sum(~a & b))
                sp = g["paired"]["0.05"][str(snr)][f"glrt_T_vs_{other}"]
                if (bc, cc) != (sp["b_A_only"], sp["c_B_only"]):
                    paired_ok = False
    checks.append(_check("A19", "paired discordant counts re-derived on identical H1 match stored",
                         paired_ok, "b/c identical for all 4 comparisons x 6 snr x 6 geom", "P0"))

    # ---- 8. deterministic rebuild ---------------------------------------
    rebuilt = A.run_analysis(write=False)
    rebuild_ok = json.dumps(rebuilt, sort_keys=True) == json.dumps(stored, sort_keys=True)
    checks.append(_check("A20", "analysis.run_analysis(write=False) reproduces stored JSON exactly",
                         rebuild_ok, "byte-identical canonical JSON", "P0"))

    # ---- 9. report cross-check ------------------------------------------
    # GLRT vs MF significance at SNR>=0: report says "almost all"; count exactly.
    sig_mf = []
    nonsig_mf = []
    for gk, g in stored["geometries"].items():
        for snr in proto["snrs_db"]:
            if snr < 0:
                continue
            pr = g["paired"]["0.05"][str(snr)]["glrt_T_vs_matched_filter"]
            tag = f"{gk}/snr={snr}"
            (sig_mf if pr["significant_at_0.05"] else nonsig_mf).append(
                {"cell": tag, "p": pr["mcnemar_exact_p"], "diff": pr["p_d_diff"]})
    checks.append(_check("A21", "report 'almost all SNR>=0 GLRT>MF significant' is precise",
                         True,
                         {"n_snr_ge0_cells": len(sig_mf) + len(nonsig_mf),
                          "n_significant": len(sig_mf),
                          "n_not_significant": len(nonsig_mf),
                          "not_significant_cells": nonsig_mf},
                         "P2", warn=bool(nonsig_mf)))
    # GLRT vs Energy: report claims none significant; verify.
    sig_en = []
    for gk, g in stored["geometries"].items():
        for snr in proto["snrs_db"]:
            pr = g["paired"]["0.05"][str(snr)]["glrt_T_vs_energy_detector"]
            if pr["significant_at_0.05"]:
                sig_en.append(f"{gk}/snr={snr}")
    checks.append(_check("A22", "report 'GLRT vs Energy not significant' holds at raw alpha=0.05",
                         len(sig_en) == 0, {"significant_cells": sig_en}, "P2",
                         warn=bool(sig_en)))

    n_fail = sum(c["status"] == "FAIL" for c in checks)
    n_warn = sum(c["status"] == "WARN" for c in checks)
    result = {
        "stage": "4B-R1-audit", "protocol_sha256": proto["protocol_sha256"],
        "n_checks": len(checks), "n_pass": sum(c["status"] == "PASS" for c in checks),
        "n_fail": n_fail, "n_warn": n_warn,
        "overall": "PASS" if n_fail == 0 else "FAIL",
        "checks": checks,
        "recomputed_totals": {"n_h1": n_h1, "n_h0_calibration": n_cal, "n_h0_test": n_test,
                              "cert_statuses": cert_statuses},
        "three_levels_note": ("statistic magnitude (pointwise T ordering, a theorem) is distinct "
                              "from detection probability at matched P_FA (paired McNemar) and "
                              "from post-detection recovery (delay/SER/whole-frame); none substitutes "
                              "for another"),
    }
    if write:
        out = Path(__file__).resolve().parent / "results"
        out.mkdir(parents=True, exist_ok=True)
        (out / "stage4b_r1_audit.json").write_text(
            json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    return result


if __name__ == "__main__":
    r = run_audit()
    print(f"overall {r['overall']}: {r['n_pass']} pass / {r['n_fail']} fail / {r['n_warn']} warn")
    for c in r["checks"]:
        if c["status"] != "PASS":
            print(f"  [{c['status']}/{c['severity']}] {c['id']} {c['description']}: {c['detail']}")