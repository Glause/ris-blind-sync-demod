"""Stage 5B-C Phase 4: paired old/new diagnostic on FROZEN Stage 4B / M=320-benchmark inputs.

Reconstructs a LIMITED number of frozen records deterministically from their frozen seeds
(h0_record / h1_record / lfm_reference exactly as the campaign / benchmark did) and VERIFIES
the reconstruction by matching the stored y_sha256 / x_sha256.  It then runs glrt_detect with
sweep_impl="reference" and "accelerated" on the SAME input and compares T_exact, k_hat,
symbols, certification status, tied_ks, window accounting, and real runtime.

STRICT: no checkpoint / seed-manifest / protocol modification, no regeneration of the formal
dataset, no update of formal statistics, no P_FA recalibration, no 2995-record H0 calibration.
Results are diagnostic only and are NOT written into formal paper results.

Subsets (run separately, e.g. the heavy M=320 H0 in its own process):
  small    : M=8/16/32 H0 + H1 from frozen Stage 4B checkpoints (index 0 of chosen blocks)
  m320h1   : the three frozen M=320 benchmark H1 records (snr 0/4/8)
  m320h0   : the single frozen M=320 benchmark H0 record (the ~1 h pruning stress case)
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from ..stage3b_r1_4_1.environment import run_environment_contract
from ..stage4_detection_r1.glrt import glrt_detect
from ..stage4_detection_r1.run_smoke import _sha
from ..stage4_detection_r1.simulation import h0_record, h1_record, lfm_reference
from ..stage4b_detection import protocol as P
from ..stage4b_detection.campaign import CKPT_DIR, block_specs

OUT = Path(__file__).resolve().parent / "results"


def _from_checkpoint(bid, kind, M, N, recs, idx=0):
    with np.load(CKPT_DIR / f"{bid}.npz", allow_pickle=False) as z:
        seed = int(z["seeds"][idx])
        y_sha = str(z["y_sha"][idx])
        x_sha = str(z["x_sha"][idx])
        snr = float(z["snr"][idx]) if kind == "h1" else None
        mode = str(z["mode"][idx]) if kind == "h1" else None
    if kind == "h1":
        y, x, tr = h1_record(M, N, snr_db=snr, sigma2=P.SIGMA2, mode=mode, seed=seed)
    else:
        y, _ = h0_record(M, N, sigma2=P.SIGMA2, seed=seed)
        x = lfm_reference(M, 8e-6, 10e6)
    return {"source": f"checkpoint:{bid}[{idx}]", "M": M, "N": N, "hyp": kind,
            "snr_db": snr, "mode": mode, "seed": seed, "y": y, "x": x,
            "y_sha_expect": y_sha, "x_sha_expect": x_sha}


def _from_m320(rec):
    M, N = int(rec["M"]), int(rec["N"])
    seed = int(rec["seed"])
    if rec["hypothesis"] == "h0":
        y, _ = h0_record(M, N, sigma2=P.SIGMA2, seed=seed)
        x = lfm_reference(M, 8e-6, 10e6)
        snr = None
    else:
        snr = float(rec["snr_db"])
        y, x, tr = h1_record(M, N, snr_db=snr, sigma2=P.SIGMA2, mode="samplewise", seed=seed)
    return {"source": "m320_benchmark", "M": M, "N": N, "hyp": rec["hypothesis"],
            "snr_db": snr, "mode": "samplewise", "seed": seed, "y": y, "x": x,
            "y_sha_expect": rec["y_sha256"], "x_sha_expect": rec["x_sha256"]}


def _collect(subset):
    items = []
    if subset in ("small", "all"):
        proto = P.load_frozen_protocol()
        want = {("M8_N24", "h0test"), ("M16_N48", "h0test"), ("M32_N96", "h0test"),
                ("M32_N160", "h0test"), ("M8_N24", "h1"), ("M16_N80", "h1"),
                ("M32_N96", "h1"), ("M32_N160", "h1")}
        seen = set()
        for bid, kind, M, N, recs in block_specs(proto):
            gk = P.geom_key(M, N)
            key = (gk, "h1" if kind == "h1" else "h0test")
            if kind == "h0calib":
                continue
            if key in want and key not in seen:
                seen.add(key)
                items.append(_from_checkpoint(bid, kind, M, N, recs, 0))
    if subset in ("m320h1", "m320h0", "all"):
        bench = json.loads((P.RESULTS_DIR / "m320_benchmark.json").read_text(encoding="utf-8"))
        for rec in bench["records"]:
            if subset == "m320h1" and rec["hypothesis"] != "h1":
                continue
            if subset == "m320h0" and rec["hypothesis"] != "h0":
                continue
            items.append(_from_m320(rec))
    return items


def _paired(item, contract):
    y, x = item["y"], item["x"]
    sha_ok = (_sha(y) == item["y_sha_expect"]) and (_sha(x) == item["x_sha_expect"])
    out = {"source": item["source"], "M": item["M"], "N": item["N"], "hyp": item["hyp"],
           "snr_db": item["snr_db"], "mode": item["mode"], "seed": item["seed"],
           "frozen_sha_verified": sha_ok}
    if not sha_ok:
        out["error"] = "reconstructed input does not match frozen sha; skipping"
        return out
    res = {}
    for impl in ("reference", "accelerated"):
        t0 = time.perf_counter()
        r = glrt_detect(y, x, contract=contract, sweep_impl=impl)
        el = time.perf_counter() - t0
        res[impl] = {"T_exact": r.T_exact, "k_hat": int(r.k_hat),
                     "symbols": np.asarray(r.symbols_raw).tolist(),
                     "cert": r.certification_status, "tied_ks": list(r.tied_ks),
                     "solved": int(r.n_windows_exact_solved),
                     "pruned": int(r.n_windows_valid_pruned),
                     "total_s": el, "exact_solve_s": r.timings_s.get("exact_solve_s"),
                     "sweep_impl_used": r.inner_route_policy.get("sweep_impl_used")}
    a, b = res["reference"], res["accelerated"]
    out["reference"] = {k: v for k, v in a.items() if k != "symbols"}
    out["accelerated"] = {k: v for k, v in b.items() if k != "symbols"}
    out["equal"] = (a["T_exact"] == b["T_exact"] and a["k_hat"] == b["k_hat"]
                    and a["symbols"] == b["symbols"] and a["cert"] == b["cert"]
                    and a["tied_ks"] == b["tied_ks"] and a["solved"] == b["solved"]
                    and a["pruned"] == b["pruned"])
    out["speedup_total"] = a["total_s"] / b["total_s"] if b["total_s"] > 0 else None
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--subset", default="small",
                    choices=["small", "m320h1", "m320h0", "all"])
    args = ap.parse_args()
    contract = run_environment_contract()
    items = _collect(args.subset)
    rows = []
    for it in items:
        r = _paired(it, contract)
        rows.append(r)
        print(f"[{args.subset}] {r['source']} M={r['M']} {r['hyp']} snr={r['snr_db']} "
              f"sha_ok={r['frozen_sha_verified']} equal={r.get('equal')} "
              f"ref={r.get('reference', {}).get('total_s', 0):.1f}s "
              f"acc={r.get('accelerated', {}).get('total_s', 0):.1f}s "
              f"speedup={r.get('speedup_total')}", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"frozen_diagnostic_{args.subset}.json"
    path.write_text(json.dumps({"stage": "5B-C-phase4", "subset": args.subset,
                                "diagnostic_only": True, "rows": rows,
                                "all_equal": all(r.get("equal", False) for r in rows)},
                               indent=2, ensure_ascii=False), encoding="utf-8")
    print("wrote", path, "all_equal:", all(r.get("equal", False) for r in rows))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())