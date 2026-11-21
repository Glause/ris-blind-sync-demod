"""Stage 4B-R1 Task E: summarise the M=320/N=3200 computational bottleneck.

Reads the existing ``stage4b_detection/results/m320_benchmark.json`` (1 H0 + 3 H1, already
run; no new expensive H0 experiment is launched).  It quantifies the B1 pruning asymmetry
between noise and signal and the dominance of the exact rational phase sweep, and turns
these into a concrete Stage 5 issue list.  **No optimiser is implemented here.**
"""
from __future__ import annotations

import json
from pathlib import Path

from ..stage4b_detection import protocol as P

__all__ = ["summarise_m320"]


def summarise_m320() -> dict:
    src = P.RESULTS_DIR / "m320_benchmark.json"
    bench = json.loads(src.read_text(encoding="utf-8"))
    recs = bench["records"]
    h0 = [r for r in recs if r["hypothesis"] == "h0"]
    h1 = [r for r in recs if r["hypothesis"] == "h1"]

    def _frac(r):
        return r["n_windows_valid_pruned"] / r["L"]

    def _lift_share(r):
        ph = r["glrt_phase_timings_s"]
        tot = r["glrt_total_s"]
        return ph.get("exact_lift_s", 0.0) / tot if tot else 0.0

    h0_summary = [{
        "glrt_total_s": r["glrt_total_s"], "glrt_total_min": r["glrt_total_s"] / 60,
        "windows_solved": r["n_windows_exact_solved"], "L": r["L"],
        "pruning_fraction": _frac(r), "solved_fraction": r["n_windows_exact_solved"] / r["L"],
        "exact_lift_share": _lift_share(r), "certification_status": r["certification_status"],
    } for r in h0]
    h1_summary = [{
        "snr_db": r["snr_db"], "glrt_total_s": r["glrt_total_s"],
        "windows_solved": r["n_windows_exact_solved"], "L": r["L"],
        "pruning_fraction": _frac(r), "exact_lift_share": _lift_share(r),
        "delay_correct": r["k_hat"] == r["k_true"],
        "certification_status": r["certification_status"],
    } for r in h1]

    # cost extrapolation for a hypothetical M=320 H0 calibration (NOT run)
    h0_cost = h0[0]["glrt_total_s"] if h0 else None
    n_for_1e3 = 2995
    extrapolated_days = (h0_cost * n_for_1e3 / 86400) if h0_cost else None

    issues = [
        {"id": "S5-01", "priority": "P0",
         "title": "M=320 H0 certified detection cost is prohibitive",
         "evidence": (f"H0 noise record: {h0_cost:.0f} s (~{h0_cost/60:.0f} min), B1 prunes only "
                      f"{_frac(h0[0])*100:.1f}% (solves {h0[0]['n_windows_exact_solved']}/{h0[0]['L']} "
                      "windows). A p=0.001 H0 calibration needs n>=2995 such records."),
         "implication": (f"Brute-force M=320 H0 calibration ~{extrapolated_days:.0f} days; "
                         "a full M=320 Pd-Pfa campaign is infeasible with the current exact solver."),
         "direction": "Tighter admissible window upper bounds; cheap approximate pre-screening "
                      "followed by exact certified re-check of survivors; reduce effective B via "
                      "unknown piecewise-hold priors (change-point / model selection, NOT a fixed B)."},
        {"id": "S5-02", "priority": "P1",
         "title": "Exact rational phase sweep dominates runtime (~99%)",
         "evidence": ("exact_lift_s / total ~ "
                      + ", ".join(f"{_lift_share(r)*100:.1f}%" for r in recs)
                      + "; ~1.75-1.87 s per solved window at B=320."),
         "implication": "Even with perfect pruning, each solved window costs ~1.8 s at B=320.",
         "direction": "Faster exact inner sweep (vectorised rational arithmetic, candidate "
                      "reduction) while preserving exactness; or certified bounds that avoid "
                      "solving most windows."},
        {"id": "S5-03", "priority": "P1",
         "title": "B1 pruning is strong with signal but weak on noise",
         "evidence": ("H1 pruning " + ", ".join(f"snr{r['snr_db']}:{_frac(r)*100:.1f}%" for r in h1)
                      + f" vs H0 {_frac(h0[0])*100:.1f}%."),
         "implication": "Detection (H1) is affordable at M=320 (1-5 min/record); false-alarm "
                        "calibration (H0) is the bottleneck.",
         "direction": "Noise-specific upper bounds / early termination; importance sampling for "
                      "H0 tails (must be separately validated, not substituted for Monte Carlo)."},
        {"id": "S5-04", "priority": "P2",
         "title": "Full-window equivalence not checked at M=320",
         "evidence": "Full-window scan ~2881 x 1.8 s ~ 86 min/record; not run.",
         "implication": "B1 statistic-equivalence at M=320 rests on the small-M proof (36/36).",
         "direction": "If needed, a single full-window reference record at M=320 (costly) or a "
                      "structural argument that B1 pruning is statistic-preserving for any B."},
        {"id": "S5-05", "priority": "P2",
         "title": "Robustness extensions deferred",
         "evidence": "Current model: single pulse, single target, integer delay, zero Doppler, AWGN.",
         "implication": "Doppler / clutter / multipath / fractional delay are out of the certified model.",
         "direction": "Stage 5 robustness study; any extension must re-establish the certification "
                      "chain, not reuse the current exact-optimum claim."},
    ]
    return {
        "stage": "4B-R1-m320-bottleneck", "protocol_sha256": P.load_frozen_protocol()["protocol_sha256"],
        "source": "stage4b_detection/results/m320_benchmark.json (1 H0 + 3 H1, already run)",
        "no_new_experiment": True, "no_optimiser_implemented": True,
        "h0": h0_summary, "h1": h1_summary,
        "hypothetical_h0_calibration_n2995_days": extrapolated_days,
        "stage5_issues": issues,
    }


if __name__ == "__main__":
    r = summarise_m320()
    out = Path(__file__).resolve().parent / "results"
    out.mkdir(parents=True, exist_ok=True)
    (out / "m320_stage5_issues.json").write_text(json.dumps(r, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"H0 cost {r['h0'][0]['glrt_total_min']:.1f} min, pruning {r['h0'][0]['pruning_fraction']*100:.1f}%")
    print(f"hypothetical n=2995 H0 calibration: {r['hypothetical_h0_calibration_n2995_days']:.0f} days")
    for i in r["stage5_issues"]:
        print(f"  [{i['priority']}] {i['id']} {i['title']}")