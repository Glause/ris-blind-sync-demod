"""Stage 4B: M=320/N=3200 samplewise timing / certification / pruning benchmark.

This is **not** a detection campaign at M=320.  A full Pd-Pfa campaign there is
computationally infeasible (the exact inner sweep at B=320 is ~1.5 s per window and
L=2881), and full-window equivalence is likewise infeasible (2881 windows x ~1.5 s per
record).  B1 statistic-equivalence is already proved at small M; here we only measure, on
a handful of records:

* GLRT total and per-phase runtime;
* number of windows scored / exactly solved / valid-pruned (B1 pruning efficiency);
* certification status and safety level;
* the cheap baseline statistics for reference (no threshold, no P_FA/P_D claim).

Both H0 (noise-only, the pruning stress case) and H1 (samplewise QPSK) are measured.
The function is parameterised by ``(M, N)`` so the test suite can exercise the harness at
small M without waiting for a real M=320 solve.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from ..stage3b_r1_4_1.environment import run_environment_contract
from ..stage4_detection_r1.baselines import (
    energy_detector_statistic, genie_phase_aware_statistic, matched_filter_statistic,
)
from ..stage4_detection_r1.glrt import glrt_detect
from ..stage4_detection_r1.run_smoke import _sha
from ..stage4_detection_r1.simulation import h0_record, h1_record
from . import protocol as P

__all__ = ["run_benchmark", "main"]


def run_benchmark(M: int, N: int, n_h0: int, n_h1: int, contract=None,
                  verbose: bool = True, h1_snrs=None) -> dict:
    """Timing/certification/pruning benchmark at ``(M, N)``.

    ``h1_snrs`` optionally gives a per-record H1 SNR list (length ``n_h1``) to expose the
    SNR dependence of the pruning cost; defaults to all 0 dB.  H0 (noise) is the B1
    pruning stress case and is far more expensive at large B, so ``n_h0`` is kept small.
    """
    contract = contract if contract is not None else run_environment_contract()
    if h1_snrs is None:
        h1_snrs = [0.0] * n_h1
    if len(h1_snrs) != n_h1:
        raise ValueError("h1_snrs must have length n_h1")
    records = []
    for hyp, n in (("h0", n_h0), ("h1", n_h1)):
        for i in range(n):
            seed = P.seed_for(P.SEED_PREFIX, "m320", hyp, int(M), int(N), i)
            if hyp == "h0":
                y, h0 = h0_record(M, N, sigma2=P.SIGMA2, seed=seed)
                from ..stage4_detection_r1.simulation import lfm_reference
                x = lfm_reference(M, 8e-6, 10e6)
                m_side = h0.genie_m_samplewise
                k_true = None
                snr = None
            else:
                snr = float(h1_snrs[i])
                y, x, tr = h1_record(M, N, snr_db=snr, sigma2=P.SIGMA2,
                                     mode="samplewise", seed=seed)
                m_side = tr.m_true_samplewise
                k_true = int(tr.k_true)
            t0 = time.perf_counter()
            r = glrt_detect(y, x, contract=contract)
            elapsed = time.perf_counter() - t0
            mf = matched_filter_statistic(y, x)
            en = energy_detector_statistic(y, x)
            genie = genie_phase_aware_statistic(y, x, m_side)
            L = N - M + 1
            rec = {
                "hypothesis": hyp, "snr_db": snr, "seed": seed, "M": M, "N": N, "L": L,
                "y_sha256": _sha(y), "x_sha256": _sha(x),
                "k_true": k_true, "k_hat": int(r.k_hat),
                "T": r.T, "rho": r.rho,
                "certification_status": r.certification_status,
                "safety_level": r.safety_level,
                "degenerate_flags": list(r.degenerate_flags),
                "n_windows_scored": r.n_windows_scored,
                "n_windows_exact_solved": r.n_windows_exact_solved,
                "n_windows_valid_pruned": r.n_windows_valid_pruned,
                "pruning_fraction": (r.n_windows_valid_pruned / L) if L else None,
                "window_accounting_ok": (r.n_windows_exact_solved
                                         + r.n_windows_valid_pruned == r.n_windows_scored == L),
                "glrt_total_s": elapsed,
                "glrt_phase_timings_s": dict(r.timings_s),
                "matched_filter": mf, "energy_detector": en, "genie_phase_aware": genie,
            }
            records.append(rec)
            if verbose:
                print(f"  [{hyp} {i} snr={snr}] M={M} N={N} {elapsed:.1f}s "
                      f"status={r.certification_status} "
                      f"solved={r.n_windows_exact_solved}/{L} "
                      f"pruned={r.n_windows_valid_pruned}", flush=True)
    solved = [r["n_windows_exact_solved"] for r in records]
    totals = [r["glrt_total_s"] for r in records]
    return {
        "stage": "4B-m320-benchmark", "M": M, "N": N,
        "purpose": ("timing/certification/B1-pruning only; no detection statistics and no "
                    "full-window equivalence (infeasible at this size)"),
        "n_records": len(records),
        "certifiable_environment": contract.certifiable,
        "records": records,
        "summary": {
            "mean_glrt_total_s": float(np.mean(totals)) if totals else None,
            "max_glrt_total_s": float(np.max(totals)) if totals else None,
            "mean_windows_solved": float(np.mean(solved)) if solved else None,
            "n_certified": sum(r["certification_status"].startswith("CERTIFIED") for r in records),
            "n_unresolved": sum(r["certification_status"] == "UNRESOLVED" for r in records),
            "n_accounting_ok": sum(r["window_accounting_ok"] for r in records),
        },
    }


def main() -> int:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-h0", type=int, default=1)
    ap.add_argument("--n-h1", type=int, default=3)
    ap.add_argument("--h1-snrs", type=str, default="0,4,8")
    ap.add_argument("--out", type=str, default="m320_benchmark.json")
    args = ap.parse_args()
    M, N = P.M320
    snrs = tuple(float(s) for s in args.h1_snrs.split(",")) if args.n_h1 else ()
    # Feasibility-adjusted scope (documented in the benchmark report): the pre-registered
    # 12 records (6 H0 + 6 H1) is computationally prohibitive because H0 noise at
    # samplewise B=320 is the B1 pruning worst case (~1 h+/record).  Default runs 1 H0
    # (the stress case) + 3 H1 across SNR.  H0 and H1 are independent and can be run as
    # separate parallel processes (--n-h0 0 ... / --n-h1 0 ...) then merged.
    res = run_benchmark(M, N, n_h0=args.n_h0, n_h1=args.n_h1, h1_snrs=snrs)
    res["scope_note"] = ("feasibility-adjusted: 1 H0 + 3 H1 (snr 0/4/8) instead of the "
                         "pre-registered 6 H0 + 6 H1; H0 noise at B=320 is ~1 h+/record")
    P.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    path = P.RESULTS_DIR / args.out
    path.write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"wrote {path}")
    print(json.dumps(res["summary"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())