"""Stage 3B-R1.3, task ten: the five-way benchmark and its frozen seed manifest.

Scope
-----
Task book section 10 restricts this round to correctness verification, not speed.  It
names the configurations that must be re-run and the five methods to compare, and it
says explicitly that if stricter subnormal handling forces more windows to be solved
exactly, that must be reported rather than traded away for the old speedup.

So this is a smoke comparison -- 3 records per cell -- not a statistical campaign.  The
Stage 3A 108-cell and Stage 3B 240-record campaigns are not re-run.

Five methods, identical inputs
------------------------------
``exact_ml``    full-window Exact ML, the reference
``legacy_b1``   Stage 3A's B1 via the R1 wrapper, stamped ``legacy_uncertified``
``r1_1``        R1.1 certified -- historical control, certifies ``J~`` not ``J``
``r1_2``        R1.2 certified -- historical control, the version this round audits
``r1_3``        this round's entry point

Provenance
----------
The manifest is written before the run and its SHA-256 is recorded in the result, so a
number can always be traced to the decisions that produced it.  Seeds come from a
sha256 of the cell identity, never from ``hash(str)``.

Peak memory is measured in a fresh subprocess per method.  ``tracemalloc`` inside a
timed region inflated a 1.85 s Stage 3B run to 5.66 s, so timing and memory are separate
passes here.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

R13_DIR = Path(__file__).resolve().parent
RESULTS_DIR = R13_DIR / "results"

__all__ = ["CONFIGS", "METHODS", "N_RECORDS", "build_seed_manifest", "make_record",
           "run_benchmark"]

METHODS = ("exact_ml", "legacy_b1", "r1_1", "r1_2", "r1_3")
N_RECORDS = 3

#: Frozen configurations.  The two ``constructive_q*`` entries are the task book's
#: section 10 item 4: small constructed cases at q=1 and q=2, where the T-construction
#: counterexample bites hardest because there is no accumulation to average it away.
CONFIGS = (
    {"name": "production_b16", "lengths": [20] * 16, "n_len": 3200,
     "snrs": (-4.0, 0.0, 12.0),
     "note": "production geometry: M=320, N=3200, L=2881, B=16, q=20"},
    {"name": "nonuniform_short_tail", "lengths": [23] * 13 + [21], "n_len": 640,
     "snrs": (0.0, 12.0), "note": "B=14, unequal blocks, short tail"},
    {"name": "samplewise_b32", "lengths": [1] * 32, "n_len": 320,
     "snrs": (0.0, 12.0), "note": "S = I_M, B = M = 32, every q_r = 1"},
    {"name": "constructive_q1", "lengths": [1], "n_len": 12,
     "snrs": (0.0, 12.0), "note": "q=1 constructed case (task book section 10 item 4)"},
    {"name": "constructive_q2", "lengths": [2], "n_len": 14,
     "snrs": (0.0, 12.0), "note": "q=2 constructed case"},
)

GAIN_MODELS = ("complex", "positive_real")

#: Cells whose peak memory is probed in a subprocess.  Restricted to production because
#: each measurement spawns an interpreter; smaller configs allocate strictly less.
MEMORY_CELLS = (("production_b16", -4.0), ("production_b16", 0.0))


def _seed_for(config: str, gain_model: str, snr: float, index: int) -> int:
    key = f"{config}|{gain_model}|{snr:+.6f}|{index}".encode("ascii")
    return int(hashlib.sha256(key).hexdigest()[:8], 16) % (2 ** 31)


def make_record(config: dict, gain_model: str, snr: float, index: int):
    from ..model import GainModel, lfm_reference, simulate_record
    from ..segmentation import Segmentation

    seg = Segmentation.from_lengths(list(config["lengths"]))
    x = lfm_reference(seg.M, 8e-6, 10e6)
    rec = simulate_record(seg=seg, n_len=int(config["n_len"]), x=x,
                          gain_model=GainModel(gain_model), snr_db=float(snr),
                          seed=_seed_for(config["name"], gain_model, float(snr), index))
    return rec, x, seg


def _git_provenance() -> dict:
    """Git facts, with this stage's own output directory excluded from the dirty list.

    Including it made the manifest hash depend on whether a previous manifest had been
    written -- a self-referential instability measured in R1.2 as two different SHA-256
    values for identical decisions.  Results are output, not source.
    """
    from ..stage3b.protocol import git_provenance

    prov = dict(git_provenance())
    keep = [f for f in prov.get("dirty_files", [])
            if "stage3b_r1_3/results" not in f.replace("\\", "/")]
    prov["dirty_files"] = keep
    prov["dirty"] = bool(keep)
    prov["dirty_files_excluded"] = [
        "research/joint_w_m_optimization/stage3b_r1_3/results/ (this stage's own output)"]
    return prov


def _source_hashes() -> dict:
    from ..stage3b.protocol import sha256_file

    root = R13_DIR.parent
    rels = [
        "model.py", "segmentation.py", "fast_scan.py", "phase_sweep.py",
        "multihypothesis.py",
        "stage3b_r1/legacy.py",
        "stage3b_r1_1/certified_bnb.py", "stage3b_r1_1/exact_rational.py",
        "stage3b_r1_1/tie_record.py",
        "stage3b_r1_2/certified_bnb.py", "stage3b_r1_2/correlation_bounds.py",
        "stage3b_r1_2/exact_rational.py", "stage3b_r1_2/exact_phase_sweep.py",
        "stage3b_r1_3/certified_bnb.py", "stage3b_r1_3/correlation_bounds.py",
        "stage3b_r1_3/exact_rational.py", "stage3b_r1_3/interval_sum.py",
        "stage3b_r1_3/benchmark.py",
    ]
    return {rel: (sha256_file(root / rel) if (root / rel).exists() else None)
            for rel in rels}


def build_seed_manifest() -> dict:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    seeds = {}
    for cfg in CONFIGS:
        for gm in GAIN_MODELS:
            for snr in cfg["snrs"]:
                for i in range(N_RECORDS):
                    seeds[f"{cfg['name']}|{gm}|{snr:+.1f}|{i}"] = _seed_for(
                        cfg["name"], gm, float(snr), i)
    payload = {
        "manifest_name": "stage3b_r1_3_benchmark",
        "schema_version": "stage3b-r1_3-seed-manifest/1",
        "purpose": ("Frozen configuration and seed table for the R1.3 five-way smoke "
                    "benchmark. Written before the run; the result records this "
                    "manifest's SHA-256."),
        "n_records_per_cell": N_RECORDS,
        "methods": list(METHODS),
        "gain_models": list(GAIN_MODELS),
        "memory_cells": [list(c) for c in MEMORY_CELLS],
        "configs": [
            {"name": c["name"], "lengths": list(c["lengths"]), "n_len": c["n_len"],
             "B": len(c["lengths"]), "M": sum(c["lengths"]),
             "L": int(c["n_len"]) - sum(c["lengths"]) + 1,
             "snrs": list(c["snrs"]), "note": c["note"]} for c in CONFIGS],
        "seeds": seeds,
        "n_cells": sum(len(c["snrs"]) for c in CONFIGS) * len(GAIN_MODELS),
        "n_records_total": (sum(len(c["snrs"]) for c in CONFIGS)
                            * len(GAIN_MODELS) * N_RECORDS),
        "excluded_by_design": [
            "Stage 3A 108-cell campaign (section 10 forbids re-running it)",
            "Stage 3B 240-record samplewise campaign (likewise)",
        ],
        "git": _git_provenance(),
        "source_sha256": _source_hashes(),
        "python": sys.version.split()[0],
        "numpy": np.__version__,
        "platform": platform.platform(),
    }
    blob = json.dumps(payload, indent=2, ensure_ascii=False, sort_keys=True)
    payload["manifest_sha256"] = hashlib.sha256(blob.encode("utf-8")).hexdigest()
    (RESULTS_DIR / "seed_manifest.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return payload


def _run_method(method: str, y, x, seg, gm):
    if method == "exact_ml":
        from ..fast_scan import exact_ml_scan
        from ..stage3b.samplewise import cache_aware_chunk
        t = time.perf_counter()
        r = exact_ml_scan(y, x, seg, gm, chunk=cache_aware_chunk(seg.B))
        return {"k": int(r.k), "explained": float(r.explained),
                "total_s": time.perf_counter() - t, "status": "reference",
                "n_windows_scored": int(r.n_windows_scanned),
                "n_windows_exact_solved": int(r.n_windows_scanned),
                "n_windows_pruned": 0, "timings_s": {}}

    if method == "legacy_b1":
        from ..stage3b_r1.legacy import run_legacy_b1
        t = time.perf_counter()
        r = run_legacy_b1(y, x, seg, gm)
        return {"k": int(r.k), "explained": float(r.explained),
                "total_s": time.perf_counter() - t, "status": r.safety_level,
                "certified": bool(r.certified),
                "n_windows_scored": int(r.n_windows_scored),
                "n_windows_exact_solved": int(r.n_windows_exact_solved),
                "n_windows_pruned": int(r.n_windows_scored - r.n_windows_exact_solved),
                "timings_s": {}}

    if method == "r1_1":
        from ..stage3b_r1_1.certified_bnb import certified_bnb_r1_1
        r = certified_bnb_r1_1(y, x, seg, gm)
        return {"k": int(r.k), "explained": float(r.explained),
                "total_s": r.timings_s["total_s"], "status": r.status,
                "safety_level": r.safety_level,
                "inner_certified": bool(r.candidates[0].j_exact_is_optimum),
                "inner_evidence": r.candidates[0].optimum_evidence,
                "n_windows_exact_solved": r.n_windows_exact_solved,
                "n_windows_pruned": r.n_windows_pruned,
                "timings_s": dict(r.timings_s)}

    if method == "r1_2":
        from ..stage3b_r1_2.certified_bnb import certified_bnb_r1_2
        r = certified_bnb_r1_2(y, x, seg, gm)
        w = r.solved_windows[0]
        return {"k": int(r.k), "explained": float(r.explained),
                "explained_exact": r.explained_exact,
                "total_s": r.timings_s["total_s"], "status": r.status,
                "safety_level": r.safety_level,
                "inner_certified": bool(w.inner_optimum_certified),
                "inner_method": w.inner_method,
                "n_windows_exact_solved": r.n_windows_exact_solved,
                "n_windows_pruned": r.n_windows_pruned,
                "n_inner_uncertified": r.n_inner_uncertified,
                "n_bound_invalid": r.n_bound_invalid,
                "timings_s": dict(r.timings_s)}

    if method == "r1_3":
        from .certified_bnb import certified_bnb_r1_3
        r = certified_bnb_r1_3(y, x, seg, gm)
        w = r.solved_windows[0]
        return {"k": int(r.k), "explained": float(r.explained),
                "explained_exact": r.explained_exact,
                "explained_abs_err": r.explained_abs_err,
                "total_s": r.timings_s["total_s"], "status": r.status,
                "safety_level": r.safety_level,
                "inner_certified": bool(w.inner_optimum_certified),
                "inner_method": w.inner_method,
                "n_optimal_sequences": w.n_optimal_sequences,
                "n_tied_at_selected_parameter": w.n_tied_at_selected_parameter,
                "n_windows_scored": r.n_windows_scored,
                "n_windows_exact_solved": r.n_windows_exact_solved,
                "n_windows_invalid": r.n_windows_invalid,
                "n_windows_invalid_solved": r.n_windows_invalid_solved,
                "n_windows_valid_solved": r.n_windows_valid_solved,
                "n_windows_valid_pruned": r.n_windows_valid_pruned,
                "n_inner_uncertified": r.n_inner_uncertified,
                "residual_lo": r.residual_lo, "residual_hi": r.residual_hi,
                "y_norm2_lo": r.y_norm2_lo, "y_norm2_hi": r.y_norm2_hi,
                "tied_ks": list(r.tied_ks),
                "terminal_margin": r.terminal_margin,
                "timings_s": dict(r.timings_s)}

    raise ValueError(f"unknown method {method!r}")


def run_benchmark(measure_memory: bool = True, verbose: bool = True) -> dict:
    from ..model import GainModel

    mp = RESULTS_DIR / "seed_manifest.json"
    manifest = (json.loads(mp.read_text(encoding="utf-8")) if mp.exists()
                else build_seed_manifest())
    rows = []
    t_start = time.perf_counter()
    for cfg in CONFIGS:
        for gm_name in GAIN_MODELS:
            gm = GainModel(gm_name)
            for snr in cfg["snrs"]:
                for i in range(N_RECORDS):
                    rec, x, seg = make_record(cfg, gm_name, float(snr), i)
                    row = {"config": cfg["name"], "B": seg.B, "M": seg.M,
                           "n_len": int(cfg["n_len"]),
                           "L": int(rec.y.size) - seg.M + 1,
                           "gain_model": gm_name, "snr_db": float(snr),
                           "record_index": i, "k_true": int(rec.k_true),
                           "seed": _seed_for(cfg["name"], gm_name, float(snr), i),
                           "methods": {}}
                    for m in METHODS:
                        try:
                            row["methods"][m] = _run_method(m, rec.y, x, seg, gm)
                        except Exception as exc:
                            # Recorded, never swallowed: a method that refuses a record
                            # is a result, and hiding it would overstate the comparison.
                            row["methods"][m] = {"error": f"{type(exc).__name__}: {exc}"}
                    ref = row["methods"]["exact_ml"]
                    for m in METHODS[1:]:
                        row["methods"][m]["agrees_with_exact_ml_on_k"] = (
                            row["methods"][m].get("k") == ref.get("k"))
                    rows.append(row)
                    if verbose:
                        print(f"  {cfg['name']:<22} {gm_name:<13} snr={snr:>5} rec={i} "
                              + " ".join(
                                  f"{m}={row['methods'][m].get('k', 'ERR')}"
                                  f"[{str(row['methods'][m].get('status', ''))[:10]}]"
                                  for m in METHODS), flush=True)

    summary = _summarise(rows)
    peak = []
    if measure_memory:
        if verbose:
            print("  measuring peak memory in fresh subprocesses ...", flush=True)
        peak = _measure_memory(verbose=verbose)
    payload = {
        "manifest_sha256": manifest.get("manifest_sha256"),
        "manifest_name": manifest.get("manifest_name"),
        "n_records_total": len(rows),
        "elapsed_s": time.perf_counter() - t_start,
        "rows": rows, "summary": summary, "peak_memory": peak,
        "git": _git_provenance(), "platform": platform.platform(),
        "python": sys.version.split()[0], "numpy": np.__version__,
    }
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    (RESULTS_DIR / "r1_3_benchmark.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return payload


def _summarise(rows) -> dict:
    out = {}
    for row in rows:
        key = f"{row['config']}|{row['gain_model']}"
        d = out.setdefault(key, {
            "n": 0, "agree": {m: 0 for m in METHODS[1:]},
            "errors": {m: 0 for m in METHODS},
            "status": {m: {} for m in ("r1_1", "r1_2", "r1_3")},
            "inner_certified": {m: 0 for m in ("r1_1", "r1_2", "r1_3")},
            "inner_method_r1_3": {},
            "median_total_s": {m: [] for m in METHODS},
            "max_solved": {m: 0 for m in METHODS},
            "invalid_r1_3": [], "invalid_solved_r1_3": [],
            "valid_pruned_r1_3": [],
        })
        d["n"] += 1
        for m in METHODS:
            got = row["methods"][m]
            if "error" in got:
                d["errors"][m] += 1
                continue
            if isinstance(got.get("total_s"), float):
                d["median_total_s"][m].append(got["total_s"])
            if isinstance(got.get("n_windows_exact_solved"), int):
                d["max_solved"][m] = max(d["max_solved"][m],
                                         got["n_windows_exact_solved"])
            if m != "exact_ml" and got.get("agrees_with_exact_ml_on_k"):
                d["agree"][m] += 1
            if m in d["status"]:
                s = got.get("status", "?")
                d["status"][m][s] = d["status"][m].get(s, 0) + 1
                if got.get("inner_certified"):
                    d["inner_certified"][m] += 1
        r13 = row["methods"]["r1_3"]
        if "error" not in r13:
            im = r13.get("inner_method", "?")
            d["inner_method_r1_3"][im] = d["inner_method_r1_3"].get(im, 0) + 1
            d["invalid_r1_3"].append(r13.get("n_windows_invalid", 0))
            d["invalid_solved_r1_3"].append(r13.get("n_windows_invalid_solved", 0))
            d["valid_pruned_r1_3"].append(r13.get("n_windows_valid_pruned", 0))
    for d in out.values():
        d["median_total_s"] = {m: (float(np.median(v)) if v else None)
                               for m, v in d["median_total_s"].items()}
        for k in ("invalid_r1_3", "invalid_solved_r1_3", "valid_pruned_r1_3"):
            d[f"max_{k}"] = max(d[k]) if d[k] else None
            d.pop(k)
    return out


def _child_main(argv) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--gain-model", required=True)
    ap.add_argument("--snr-db", type=float, required=True)
    ap.add_argument("--index", type=int, default=0)
    ap.add_argument("--method", required=True, choices=METHODS)
    args = ap.parse_args(argv)

    from ..stage3b.memprobe import floor_mib, peak_mib, peak_source
    from ..model import GainModel

    floor = floor_mib()
    cfg = next(c for c in CONFIGS if c["name"] == args.config)
    rec, x, seg = make_record(cfg, args.gain_model, args.snr_db, args.index)
    t0 = time.perf_counter()
    _run_method(args.method, rec.y, x, seg, GainModel(args.gain_model))
    dt = time.perf_counter() - t0
    print(json.dumps({
        "config": args.config, "gain_model": args.gain_model, "snr_db": args.snr_db,
        "method": args.method, "B": seg.B, "M": seg.M,
        "L": int(rec.y.size) - seg.M + 1,
        "peak_mib_raw": peak_mib(), "interpreter_floor_mib": floor,
        "peak_mib_attributable": max(0.0, peak_mib() - floor),
        "peak_source": peak_source(), "elapsed_s": dt,
    }))
    return 0


def _measure_memory(verbose: bool = True) -> list:
    out = []
    for cfg_name, snr in MEMORY_CELLS:
        for gm in GAIN_MODELS:
            for m in METHODS:
                cmd = [sys.executable, "-m",
                       "research.joint_w_m_optimization.stage3b_r1_3.benchmark",
                       "--config", cfg_name, "--gain-model", gm,
                       "--snr-db", str(float(snr)), "--method", m]
                try:
                    r = subprocess.run(cmd, capture_output=True, text=True, timeout=1800)
                except subprocess.TimeoutExpired:
                    out.append({"config": cfg_name, "gain_model": gm, "snr_db": snr,
                                "method": m, "error": "timeout"})
                    continue
                if r.returncode != 0:
                    out.append({"config": cfg_name, "gain_model": gm, "snr_db": snr,
                                "method": m, "returncode": r.returncode,
                                "error": (r.stderr or r.stdout)[-1200:]})
                    continue
                lines = [ln for ln in r.stdout.splitlines() if ln.startswith("{")]
                if not lines:
                    out.append({"config": cfg_name, "gain_model": gm, "snr_db": snr,
                                "method": m, "error": "no JSON line in child output"})
                    continue
                out.append(json.loads(lines[-1]))
                if verbose:
                    print(f"    mem {cfg_name} {gm:<13} snr={snr:>5} {m:<10} "
                          f"{out[-1].get('peak_mib_attributable', float('nan')):7.2f} MiB",
                          flush=True)
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--freeze-only", action="store_true")
    ap.add_argument("--refreeze", action="store_true")
    ap.add_argument("--no-memory", action="store_true")
    args = ap.parse_args(argv)

    existing = RESULTS_DIR / "seed_manifest.json"
    if existing.exists() and not args.refreeze and not args.freeze_only:
        man = json.loads(existing.read_text(encoding="utf-8"))
        print(f"reusing frozen seed manifest: sha256={man.get('manifest_sha256')}")
    else:
        man = build_seed_manifest()
        print(f"seed manifest frozen: sha256={man['manifest_sha256']}")
    print(f"  configs={len(CONFIGS)} cells={man['n_cells']} "
          f"records={man['n_records_total']} methods={len(METHODS)}")
    print(f"  git HEAD={man['git'].get('head', '?')} dirty={man['git'].get('dirty', '?')}")
    if args.freeze_only:
        return 0
    payload = run_benchmark(measure_memory=not args.no_memory)
    print(f"\nwrote {RESULTS_DIR / 'r1_3_benchmark.json'}")
    print(f"  records={payload['n_records_total']} elapsed={payload['elapsed_s']:.1f}s")
    for key, d in sorted(payload["summary"].items()):
        ms = {m: (f"{v*1e3:.2f}" if v else "ERR") for m, v in d["median_total_s"].items()}
        print(f"  {key:<38} n={d['n']} agree="
              f"{d['agree']['legacy_b1']}/{d['agree']['r1_1']}/{d['agree']['r1_2']}/"
              f"{d['agree']['r1_3']}  median_ms "
              + " ".join(f"{m}={ms[m]}" for m in METHODS))
    return 0


if __name__ == "__main__":
    # Two entry points in one module so child and parent import identical code.
    if "--config" in sys.argv[1:]:
        raise SystemExit(_child_main(sys.argv[1:]))
    raise SystemExit(main())
