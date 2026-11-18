"""Stage 3B-R1.2, task five: the four-way small benchmark and its frozen seed manifest.

Scope, and what is deliberately *not* run
-----------------------------------------
Task book section 9 restricts this round to correctness and certification evidence:
"只做小规模 benchmark 和必要的生产配置 smoke test", with an explicit prohibition on
re-running the Stage 3A 108-cell campaign, the Stage 3B 240-record campaign or the full
samplewise campaign.  So this module runs **3 records per cell**, not 100, and its
numbers are a comparison of four algorithms on identical inputs -- not a statistical
campaign and not a replacement for one.  Nothing here should be quoted as a
performance claim about the method at scale; section 9 of the report says so too.

Four methods, one record, identical inputs
------------------------------------------
``exact_ml``
    ``fast_scan.exact_ml_scan`` over all ``L`` windows.  The reference.
``legacy_b1``
    ``multihypothesis.bound_driven_full_prune`` via the R1 wrapper that stamps it
    ``legacy_uncertified``.  Stage 3A's published algorithm, byte-for-byte unchanged.
``r1_1``
    ``stage3b_r1_1.certified_bnb.certified_bnb_r1_1``.  Historical control: it is the
    version the audit found certifying ``J~`` rather than ``J``.
``r1_2``
    ``stage3b_r1_2.certified_bnb.certified_bnb_r1_2``, this round's entry point.

Provenance
----------
``build_seed_manifest`` is called and written **before** the benchmark runs, and the
benchmark result records the manifest's SHA-256.  Configurations, SNRs, the record
count, the seeds and the source hashes are therefore frozen in advance, so a result
cannot be re-generated with a different seed and presented as the pre-registered one.

Peak memory is measured in a **fresh subprocess per method**, not with ``tracemalloc``
inside the timed region.  That mistake was made once already in Stage 3B: a tracer hooks
every allocation and inflated a 1.85 s reference run to 5.66 s, i.e. the instrumentation
would have been published as a runtime.  Timing and memory are separate passes here.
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

R12_DIR = Path(__file__).resolve().parent
RESULTS_DIR = R12_DIR / "results"

__all__ = [
    "CONFIGS",
    "METHODS",
    "N_RECORDS",
    "build_seed_manifest",
    "make_record",
    "run_benchmark",
]

#: Methods compared.  Order matters only for report readability.
METHODS = ("exact_ml", "legacy_b1", "r1_1", "r1_2")

#: Records per (config, gain model, SNR).  A smoke test, per section 9 -- not a
#: campaign.  Sized so the whole benchmark finishes in a couple of minutes.
N_RECORDS = 3

#: Frozen configurations.  ``lengths`` is the segmentation; nothing here assumes
#: ``B = 16`` or ``q = 20`` as a physical prior, and the non-uniform and samplewise
#: entries are here precisely to keep that from creeping back in.
CONFIGS = (
    {"name": "production_b16", "lengths": [20] * 16, "n_len": 3200,
     "snrs": (-4.0, 0.0, 12.0),
     "note": "the Stage 3A production geometry: M=320, N=3200, L=2881, B=16"},
    {"name": "nonuniform_short_tail", "lengths": [23] * 13 + [21], "n_len": 640,
     "snrs": (0.0, 12.0),
     "note": "B=14 with unequal blocks and a short tail"},
    {"name": "samplewise_b32", "lengths": [1] * 32, "n_len": 320,
     "snrs": (0.0, 12.0),
     "note": "S = I_M, B = M = 32: the generalised samplewise case, above the 4^B limit"},
    {"name": "small_exact_b3", "lengths": [2, 3, 2], "n_len": 40,
     "snrs": (0.0, 12.0),
     "note": "small enough for full 4^B enumeration on every window"},
)

GAIN_MODELS = ("complex", "positive_real")

#: Cells whose peak memory is measured in a subprocess.  Restricted to the production
#: geometry because each measurement spawns a fresh interpreter; the smaller configs
#: allocate strictly less and would only repeat that ordering.
MEMORY_CELLS = (("production_b16", -4.0), ("production_b16", 0.0))


# ----------------------------------------------------------------------
# records
# ----------------------------------------------------------------------
def _seed_for(config: str, gain_model: str, snr: float, index: int) -> int:
    """Deterministic seed from a literal table, never from ``hash(str)``.

    ``hash()`` of a string is randomised per process, so a seed derived from it makes a
    published number unreproducible -- the defect fixed in ``test_stage3b_r1_1.py``.
    The seed is a stable hash of the *cell identity*, computed with sha256 and truncated
    to 31 bits, so it depends only on the literal inputs and not on the interpreter.
    """
    key = f"{config}|{gain_model}|{snr:+.6f}|{index}".encode("ascii")
    return int(hashlib.sha256(key).hexdigest()[:8], 16) % (2 ** 31)


def make_record(config: dict, gain_model: str, snr: float, index: int):
    """Build one record.  Returns ``(rec, x, seg)``."""
    from ..model import GainModel, lfm_reference, simulate_record
    from ..segmentation import Segmentation

    seg = Segmentation.from_lengths(list(config["lengths"]))
    x = lfm_reference(seg.M, 8e-6, 10e6)
    rec = simulate_record(seg=seg, n_len=int(config["n_len"]), x=x,
                          gain_model=GainModel(gain_model), snr_db=float(snr),
                          seed=_seed_for(config["name"], gain_model, float(snr), index))
    return rec, x, seg


# ----------------------------------------------------------------------
# provenance
# ----------------------------------------------------------------------
def _git_provenance() -> dict:
    """HEAD, branch and dirty flag, from git itself rather than from memory.

    The dirty-file list is filtered to exclude this stage's own ``results/`` directory.
    Without that filter the manifest's hash depends on whether a previous manifest has
    already been written there -- a self-referential instability, measured as two
    different SHA-256 values for two freezes of identical decisions.  Results are
    output, not source, so they are not part of the provenance of a pre-registration.
    """
    from ..stage3b.protocol import git_provenance

    prov = dict(git_provenance())
    keep = [f for f in prov.get("dirty_files", [])
            if "stage3b_r1_2/results" not in f.replace("\\", "/")]
    prov["dirty_files"] = keep
    prov["dirty"] = bool(keep)
    prov["dirty_files_excluded"] = ["research/joint_w_m_optimization/stage3b_r1_2/results/"
                                    " (this stage's own output, not a source change)"]
    return prov


def _source_hashes() -> dict:
    """SHA-256 of every source file this benchmark imports."""
    from ..stage3b.protocol import sha256_file

    root = R12_DIR.parent
    rels = [
        "model.py", "segmentation.py", "fast_scan.py", "phase_sweep.py",
        "multihypothesis.py", "exact_ml.py",
        "stage3b_r1/legacy.py", "stage3b_r1/hp_correlation.py",
        "stage3b_r1_1/certified_bnb.py", "stage3b_r1_1/exact_rational.py",
        "stage3b_r1_1/interval_sum.py", "stage3b_r1_1/tie_record.py",
        "stage3b_r1_2/certified_bnb.py", "stage3b_r1_2/correlation_bounds.py",
        "stage3b_r1_2/exact_rational.py", "stage3b_r1_2/exact_phase_sweep.py",
        "stage3b_r1_2/interval_sum.py", "stage3b_r1_2/benchmark.py",
    ]
    out = {}
    for rel in rels:
        p = root / rel
        out[rel] = sha256_file(p) if p.exists() else None
    return out


def build_seed_manifest() -> dict:
    """Freeze configs, SNRs, seeds and source hashes.  Call before the benchmark."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    seeds = {}
    for cfg in CONFIGS:
        for gm in GAIN_MODELS:
            for snr in cfg["snrs"]:
                for i in range(N_RECORDS):
                    seeds[f"{cfg['name']}|{gm}|{snr:+.1f}|{i}"] = _seed_for(
                        cfg["name"], gm, float(snr), i)
    payload = {
        "manifest_name": "stage3b_r1_2_benchmark",
        "schema_version": "stage3b-r1_2-seed-manifest/1",
        "purpose": ("Frozen configuration and seed table for the R1.2 four-way smoke "
                    "benchmark.  Written before the run; the result file records this "
                    "manifest's SHA-256 so a result can be traced to these decisions."),
        "n_records_per_cell": N_RECORDS,
        "methods": list(METHODS),
        "gain_models": list(GAIN_MODELS),
        "memory_cells": [list(c) for c in MEMORY_CELLS],
        "configs": [
            {"name": c["name"], "lengths": list(c["lengths"]), "n_len": c["n_len"],
             "B": len(c["lengths"]), "M": sum(c["lengths"]),
             "L": int(c["n_len"]) - sum(c["lengths"]) + 1,
             "snrs": list(c["snrs"]), "note": c["note"]}
            for c in CONFIGS
        ],
        "seeds": seeds,
        "n_cells": sum(len(c["snrs"]) for c in CONFIGS) * len(GAIN_MODELS),
        "n_records_total": (sum(len(c["snrs"]) for c in CONFIGS)
                            * len(GAIN_MODELS) * N_RECORDS),
        "excluded_by_design": [
            "Stage 3A 108-cell campaign (section 9 forbids re-running it)",
            "Stage 3B 240-record samplewise campaign (section 9 forbids re-running it)",
        ],
        "git": _git_provenance(),
        "source_sha256": _source_hashes(),
        "python": sys.version.split()[0],
        "numpy": np.__version__,
        "platform": platform.platform(),
    }
    blob = json.dumps(payload, indent=2, ensure_ascii=False, sort_keys=True)
    sha = hashlib.sha256(blob.encode("utf-8")).hexdigest()
    payload["manifest_sha256"] = sha
    (RESULTS_DIR / "seed_manifest.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return payload


# ----------------------------------------------------------------------
# the four methods
# ----------------------------------------------------------------------
def _run_method(method: str, y, x, seg, gm):
    """Run one method, returning a flat dict of everything the report needs."""
    if method == "exact_ml":
        from ..fast_scan import exact_ml_scan
        from ..stage3b.samplewise import cache_aware_chunk
        t = time.perf_counter()
        r = exact_ml_scan(y, x, seg, gm, chunk=cache_aware_chunk(seg.B))
        dt = time.perf_counter() - t
        return {"k": int(r.k), "explained": float(r.explained), "total_s": dt,
                "status": "reference",
                "n_windows_scored": int(r.n_windows_scanned),
                "n_windows_exact_solved": int(r.n_windows_scanned),
                "n_windows_pruned": 0, "n_tied_windows": int(r.n_tied_windows),
                "timings_s": {}}

    if method == "legacy_b1":
        from ..stage3b_r1.legacy import run_legacy_b1
        t = time.perf_counter()
        r = run_legacy_b1(y, x, seg, gm)
        dt = time.perf_counter() - t
        return {"k": int(r.k), "explained": float(r.explained), "total_s": dt,
                "status": r.safety_level, "certified": bool(r.certified),
                "n_windows_scored": int(r.n_windows_scored),
                "n_windows_exact_solved": int(r.n_windows_exact_solved),
                "n_windows_pruned": int(r.n_windows_scored - r.n_windows_exact_solved),
                "n_uncertainty_reasons": len(r.uncertainty_reasons),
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
                "n_refinements": r.n_refinements,
                "timings_s": dict(r.timings_s)}

    if method == "r1_2":
        from .certified_bnb import certified_bnb_r1_2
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
                "n_bound_nonfinite": r.n_bound_nonfinite,
                "tied_ks": list(r.tied_ks),
                "terminal_margin": r.terminal_margin,
                "y_norm2_abs_err": r.y_norm2_abs_err,
                "timings_s": dict(r.timings_s)}

    raise ValueError(f"unknown method {method!r}")


def run_benchmark(measure_memory: bool = True, verbose: bool = True) -> dict:
    """Run the frozen four-way comparison and write ``r1_2_benchmark.json``."""
    from ..model import GainModel

    manifest_path = RESULTS_DIR / "seed_manifest.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    else:
        manifest = build_seed_manifest()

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
                           "record_index": i,
                           "seed": _seed_for(cfg["name"], gm_name, float(snr), i),
                           "k_true": int(rec.k_true), "methods": {}}
                    for m in METHODS:
                        try:
                            row["methods"][m] = _run_method(m, rec.y, x, seg, gm)
                        except Exception as exc:            # recorded, never swallowed
                            row["methods"][m] = {"error": f"{type(exc).__name__}: {exc}"}
                    ref = row["methods"]["exact_ml"]
                    for m in METHODS[1:]:
                        got = row["methods"][m]
                        got["agrees_with_exact_ml_on_k"] = (
                            got.get("k") == ref.get("k"))
                    rows.append(row)
                    if verbose:
                        print(f"  {cfg['name']:<22} {gm_name:<13} snr={snr:>5} "
                              f"rec={i}  k_true={rec.k_true}  "
                              + "  ".join(
                                  f"{m}={row['methods'][m].get('k', 'ERR')}"
                                  f"[{str(row['methods'][m].get('status', ''))[:12]}]"
                                  for m in METHODS), flush=True)

    summary = _summarise(rows)
    peak_memory = []
    if measure_memory:
        if verbose:
            print("  measuring peak memory in fresh subprocesses ...", flush=True)
        peak_memory = _measure_memory(verbose=verbose)

    payload = {
        "manifest_sha256": manifest.get("manifest_sha256"),
        "manifest_name": manifest.get("manifest_name"),
        "n_records_total": len(rows),
        "elapsed_s": time.perf_counter() - t_start,
        "rows": rows,
        "summary": summary,
        # Kept out of `summary` on purpose: summary is a dict of per-cell dicts and the
        # report printer iterates it as such.  An earlier revision nested this list
        # inside summary and the printer crashed on it after the results were written.
        "peak_memory": peak_memory,
        "git": _git_provenance(),
        "platform": platform.platform(),
        "python": sys.version.split()[0],
        "numpy": np.__version__,
    }
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    (RESULTS_DIR / "r1_2_benchmark.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return payload


def _summarise(rows) -> dict:
    """Per-(config, gain) aggregates: agreement, status counts, median timings."""
    out = {}
    for row in rows:
        key = f"{row['config']}|{row['gain_model']}"
        d = out.setdefault(key, {"n": 0, "agree": {m: 0 for m in METHODS[1:]},
                                 "status_r1_2": {}, "status_r1_1": {},
                                 "inner_method_r1_2": {},
                                 "median_total_s": {m: [] for m in METHODS},
                                 "solved_r1_2": [], "solved_r1_1": [],
                                 "solved_legacy": []})
        d["n"] += 1
        # Agreement is only meaningful for the three non-reference methods, but the
        # timing table must include the reference too -- skipping it here left
        # median_total_s["exact_ml"] null and made the four-way comparison three-way.
        for m in METHODS:
            got = row["methods"][m]
            if isinstance(got.get("total_s"), float):
                d["median_total_s"][m].append(got["total_s"])
        for m in METHODS[1:]:
            got = row["methods"][m]
            if got.get("agrees_with_exact_ml_on_k"):
                d["agree"][m] += 1
        r12 = row["methods"]["r1_2"]
        r11 = row["methods"]["r1_1"]
        d["status_r1_2"][r12.get("status", "ERR")] = \
            d["status_r1_2"].get(r12.get("status", "ERR"), 0) + 1
        d["status_r1_1"][r11.get("status", "ERR")] = \
            d["status_r1_1"].get(r11.get("status", "ERR"), 0) + 1
        if "inner_method" in r12:
            d["inner_method_r1_2"][r12["inner_method"]] = \
                d["inner_method_r1_2"].get(r12["inner_method"], 0) + 1
        if isinstance(r12.get("n_windows_exact_solved"), int):
            d["solved_r1_2"].append(r12["n_windows_exact_solved"])
        if isinstance(r11.get("n_windows_exact_solved"), int):
            d["solved_r1_1"].append(r11["n_windows_exact_solved"])
        leg = row["methods"]["legacy_b1"]
        if isinstance(leg.get("n_windows_exact_solved"), int):
            d["solved_legacy"].append(leg["n_windows_exact_solved"])

    for d in out.values():
        d["median_total_s"] = {m: (float(np.median(v)) if v else None)
                               for m, v in d["median_total_s"].items()}
        for k in ("solved_r1_2", "solved_r1_1", "solved_legacy"):
            d[f"max_{k}"] = max(d[k]) if d[k] else None
            d.pop(k)
    return out


# ----------------------------------------------------------------------
# peak memory, in a fresh interpreter
# ----------------------------------------------------------------------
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
        "config": args.config, "gain_model": args.gain_model,
        "snr_db": args.snr_db, "method": args.method,
        "B": seg.B, "M": seg.M, "L": int(rec.y.size) - seg.M + 1,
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
                       "research.joint_w_m_optimization.stage3b_r1_2.benchmark",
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
                                "error": (r.stderr or r.stdout)[-1500:]})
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
    ap.add_argument("--freeze-only", action="store_true",
                    help="write the seed manifest and stop, without running anything")
    ap.add_argument("--refreeze", action="store_true",
                    help="re-freeze the manifest even if one already exists")
    ap.add_argument("--no-memory", action="store_true",
                    help="skip the subprocess peak-memory pass")
    args = ap.parse_args(argv)

    existing = RESULTS_DIR / "seed_manifest.json"
    if existing.exists() and not args.refreeze and not args.freeze_only:
        # Reuse the already-frozen manifest rather than writing a new one.  A
        # pre-registration that is silently regenerated at run time is not a
        # pre-registration, and re-freezing here also changed the recorded SHA
        # between the freeze step and the run step.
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
    print(f"\nwrote {RESULTS_DIR / 'r1_2_benchmark.json'}")
    print(f"  records={payload['n_records_total']} elapsed={payload['elapsed_s']:.1f}s")
    for key, d in sorted(payload["summary"].items()):
        print(f"  {key:<40} n={d['n']} agree(legacy/r1_1/r1_2)="
              f"{d['agree']['legacy_b1']}/{d['agree']['r1_1']}/{d['agree']['r1_2']} "
              f"median_s exact={d['median_total_s']['exact_ml']} "
              f"legacy={d['median_total_s']['legacy_b1']} "
              f"r1_1={d['median_total_s']['r1_1']} r1_2={d['median_total_s']['r1_2']}")
    return 0


if __name__ == "__main__":
    # One module, two entry points.  The peak-memory child is launched as
    # `-m ...benchmark --config ... --method ...`; dispatching on the presence of
    # `--config` keeps the child in the same module (so it imports identical code)
    # while leaving the parent's CLI untouched.  An earlier revision routed every
    # invocation through `main()`, whose parser rejected `--config`, so all 16 memory
    # measurements failed with an argparse usage error.
    if "--config" in sys.argv[1:]:
        raise SystemExit(_child_main(sys.argv[1:]))
    raise SystemExit(main())
