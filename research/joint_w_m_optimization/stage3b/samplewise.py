"""Phase 3 (C3): samplewise generalisation, ``S = I_M``, ``B = M``.

This is the highest-priority experiment of Stage 3B.  The question is not "does
B1 work" -- Stage 3A answered that for a segmented pulse with ``B = 16`` -- but
**does the pruning survive when every sample is its own block**, so that
``B = M`` and there is no segmentation prior at all.

Why the answer could go either way
----------------------------------
``U_1(k) = (sum_r |c_{k,r}|)^2 / E_x`` is tight at the true window when a single
common phase aligns every component.  With ``B = 16`` blocks the sum has 16 terms
and the law of large numbers keeps the bound tight at the true window while
non-true windows have decorrelated components.  With ``B = M = 320`` terms the
*relative* behaviour changes: ``E_x = M`` grows with ``B``, and so does the sum of
moduli, so the bound at a noise-dominated window grows too.  Whether the ratio
``U_1 / J*`` at non-true windows stays large enough to prune is an empirical
question, and this module answers it rather than assuming it.

Cost asymmetry (measured in pre-flight, not assumed)
----------------------------------------------------
At ``B = M = 320`` one scalar phase sweep costs about 8.5 ms while the full
batched scan over ``L = 2881`` windows costs 15-27 s, and the batched path needs
``chunk = 1`` to stay under 10 MiB (``chunk = 512`` peaks near 3.7 GiB *and* runs
slower, because the ``[chunk, B+1, B]`` temporaries stop fitting in cache).  So the
complex-gain reference is the expensive side and B1 is cheap.  Under a
positive-real gain the inner problem is a closed form costing 0.024 ms per window
and 9.4 ms for *all* windows, which is comparable to the unavoidable
correlation + bound + sort overhead of B1 (~23 ms): the speedup is expected to
nearly vanish.  Both directions are measured here and reported either way.

Three methods are run on every record
-------------------------------------
``reference``
    ``fast_scan.exact_ml_scan`` over all ``L`` windows with ``chunk=1`` -- the
    global optimum of the discrete model, and the thing B1 must reproduce.
``certified``
    ``stage3b.certified.certified_bnb(certify=True)`` -- outward ``U_upper``,
    inward ``J_lower``, strict ``<`` pruning, smallest-``k`` tie-break.
``stage3a_plain``
    ``multihypothesis.bound_driven_full_prune`` -- the frozen Stage 3A rule with a
    plain float64 ``<=`` test, run here only so the cost and the answer of
    certification can be compared against it on identical inputs.

Per-record agreement (task book 9.5) is checked on the optimal ``k``, the
explained score, the profile likelihood, the gain, and the symbol vector -- the
last by SHA-256 of the gauge-fixed sequence plus an explicit gauge-equivalence
test, so a global QPSK rotation under a complex gain is not counted as a
disagreement.
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Sequence

import numpy as np

from ..fast_scan import exact_ml_scan, fast_block_correlations
from ..model import (
    GainModel,
    lfm_reference,
    num_legal_windows,
    simulate_record,
)
from ..multihypothesis import bound_driven_full_prune
from ..phase_sweep import apply_gauge
from ..segmentation import Segmentation
from .certified import audit_against_high_precision, certified_bnb
from .protocol import RESULTS_DIR, build_manifest, sha256_array, verify_manifest

__all__ = [
    "SAMPLEWISE_CELLS",
    "SAMPLEWISE_SNR_DB",
    "RecordOutcome",
    "cache_aware_chunk",
    "freeze_samplewise_protocol",
    "run_samplewise_campaign",
    "samplewise_segmentation",
]

#: ``S = I_M``: every sample is its own block, so ``B = M`` and ``q_r = 1``.
def samplewise_segmentation(m_len: int) -> Segmentation:
    """The samplewise segmentation ``S = I_M`` (``B = M``, all ``q_r = 1``)."""
    seg = Segmentation.from_uniform(int(m_len), int(m_len))
    if seg.B != seg.M or tuple(seg.lengths) != (1,) * seg.M:
        raise AssertionError("from_uniform(M, M) must yield S = I_M")
    return seg


#: Preregistered low / mid / high SNR.  Chosen before any Stage 3B result was
#: inspected and recorded in the manifest; deliberately not identical to the
#: Stage 3A grid so the two campaigns cannot be conflated.
SAMPLEWISE_SNR_DB: tuple[float, ...] = (-4.0, 2.0, 10.0)

#: Preregistered real-scale cells.  ``N/M`` varies from 10 to 20 so that
#: ``L = N - M + 1`` spans 1441..6081, and both gain models are run on each.
SAMPLEWISE_CELLS: tuple[dict, ...] = (
    {"cell": "samplewise_M160_N1600", "M": 160, "N": 1600, "nm_ratio": 10.0},
    {"cell": "samplewise_M160_N3200", "M": 160, "N": 3200, "nm_ratio": 20.0},
    {"cell": "samplewise_M320_N3200", "M": 320, "N": 3200, "nm_ratio": 10.0},
    {"cell": "samplewise_M320_N6400", "M": 320, "N": 6400, "nm_ratio": 20.0},
)

#: Records per (cell, gain model, SNR).  Sized from the *measured* pre-flight
#: cost, not from a guess: the complex-gain reference alone costs 1.85 / 3.54 /
#: 15.2 / 33.7 s per record on the four frozen cells, so 10 records x 3 SNRs is
#: about 27 minutes of reference time.  Frozen here and in the manifest before any
#: result at these geometries was inspected.
N_RECORDS = 10

#: Seeds are derived deterministically from a single frozen base so that the
#: whole campaign is reproducible from one number.
SEED_BASE = 20261117

#: chunk=1 was measured fastest *and* smallest at B=320; see the module docstring.
CHUNK = 1

#: Target bytes for one ``[chunk, B+1, B]`` complex128 temporary.  Set to a
#: typical L2 cache size, NOT to available memory: pre-flight showed that at
#: B=320 the default chunk=512 is both ~500x larger (3683 MiB vs 7.2 MiB) *and*
#: ~1.8x slower (27.2 s vs 15.2 s) than chunk=1, because the temporaries stop
#: fitting in cache.  Memory pressure and speed therefore point the same way.
_CHUNK_TARGET_BYTES = 2 * 2**20


def cache_aware_chunk(n_blocks: int, target_bytes: int = _CHUNK_TARGET_BYTES) -> int:
    """Largest chunk whose ``[chunk, B+1, B]`` complex128 temporary fits the target.

    The batched complex sweep allocates several such temporaries, so this keeps
    the *whole* working set near cache size rather than merely below the memory
    ceiling.  At ``B = 16`` it returns 481 (close to the historical default 512,
    which is why that default was never a problem for Stage 3A); at ``B = 320`` it
    returns 1.
    """
    B = int(n_blocks)
    if B < 1:
        raise ValueError("B must be at least 1")
    per_window = 16 * (B + 1) * B
    return max(1, int(target_bytes) // per_window)


@dataclass(frozen=True)
class RecordOutcome:
    """One record: everything section 6.3 asks to record, per method."""

    cell: str
    gain_model: str
    snr_db: float
    seed: int
    k_true: int
    L: int
    M: int
    B: int
    methods: dict
    agreement: dict


def _symbols_fingerprint(symbols: np.ndarray, gain_model: GainModel) -> dict:
    """Gauge-fixed symbol fingerprint, so a rotation is not a disagreement."""
    s = np.asarray(symbols, dtype=np.complex128).ravel()
    raw_sha = sha256_array(s)
    if gain_model is GainModel.COMPLEX and s.size:
        gauged, _ = apply_gauge(s, None)
    else:
        gauged = s                     # positive-real: no gauge exists
    return {
        "sha256_raw": raw_sha,
        "sha256_gauge_fixed": sha256_array(gauged),
        "n_symbols": int(s.size),
        "first_8_raw": [[float(z.real), float(z.imag)] for z in s[:8]],
    }


def _run_one(cell: dict, gain_model: GainModel, snr_db: float, seed: int,
             y: np.ndarray, x: np.ndarray, seg: Segmentation) -> dict:
    """Run all three methods on one record with separated timing and memory."""
    out: dict = {}
    L = num_legal_windows(y.size, seg.M)
    # The reference's batch size is chosen from the cache model, not fixed: at
    # B=16 this is ~481 and at B=320 it is 1.  Using one value for both would
    # either handicap the reference (chunk=1 at small B degenerates the batched
    # path into a per-window Python loop) or blow up memory (chunk=512 at B=320).
    ref_chunk = cache_aware_chunk(seg.B)

    # ---- reference: full-window exact ML ----
    # No tracer is attached here.  tracemalloc inflates these wall clocks by
    # roughly 3x, which was caught on the very first record of the first run
    # (5.66 s measured vs 1.85 s in pre-flight) and is the reason peak memory is
    # measured in a separate subprocess pass instead.  See ``memprobe``.
    t0 = time.perf_counter()
    ref = exact_ml_scan(y, x, seg, gain_model, chunk=ref_chunk)
    t_ref = time.perf_counter() - t0
    out["reference"] = {
        "k": int(ref.k), "explained": float(ref.explained),
        "profile_likelihood": float(ref.profile_likelihood),
        "residual": float(ref.residual),
        "gain": [float(ref.gain.real), float(ref.gain.imag)],
        "gain_gauged": [float(ref.gain_gauged.real), float(ref.gain_gauged.imag)],
        "n_windows_scored": int(ref.n_windows_scanned),
        "n_windows_exact_solved": int(ref.n_windows_scanned),
        "n_tied_windows": int(ref.n_tied_windows),
        "total_s": t_ref,
        "chunk": int(ref_chunk),
        "symbols": _symbols_fingerprint(ref.symbols_raw, gain_model),
        "timings_s": {"total_s": t_ref},
    }

    # ---- certified B1 ----
    t0 = time.perf_counter()
    cert = certified_bnb(y, x, seg, gain_model, certify=True)
    t_cert = time.perf_counter() - t0
    out["certified"] = {
        "k": int(cert.k), "explained": float(cert.explained),
        "profile_likelihood": float(-(cert.residual)),
        "residual": float(cert.residual),
        "gain": [float(cert.gain.real), float(cert.gain.imag)],
        "gain_gauged": [float(cert.gain_gauged.real), float(cert.gain_gauged.imag)],
        "n_windows_scored": int(cert.n_windows_scored),
        "n_windows_exact_solved": int(cert.n_windows_exact_solved),
        "n_windows_pruned": int(cert.n_windows_pruned),
        "exact_solve_fraction": float(cert.exact_solve_fraction),
        "pruning_ratio": float(cert.pruning_ratio),
        "safety_level": cert.safety_level,
        "max_u_upper": float(cert.max_u_upper),
        "final_j_lower": float(cert.final_j_lower),
        "n_tie_candidates": len(cert.tie_candidates),
        "total_s": t_cert,
        "speedup_vs_reference": (t_ref / t_cert) if t_cert > 0 else None,
        "symbols": _symbols_fingerprint(cert.symbols_raw, gain_model),
        "timings_s": dict(cert.timings_s),
    }

    # ---- Stage 3A plain float64 B1 (same inputs, uncertified rule) ----
    t0 = time.perf_counter()
    plain = bound_driven_full_prune(y, x, seg, gain_model)
    t_plain = time.perf_counter() - t0
    out["stage3a_plain"] = {
        "k": int(plain.k), "explained": float(plain.explained),
        "profile_likelihood": float(plain.profile_likelihood),
        # MultiHypothesisResult keeps the window accounting in ``extra``.
        "n_windows_scored": int(plain.extra.get("n_windows_scored",
                                                plain.n_windows_evaluated)),
        "n_windows_exact_solved": int(plain.n_windows_exact_solved),
        "exact_solve_fraction": float(plain.extra.get("exact_solve_fraction", float("nan"))),
        "pruning_ratio": float(plain.extra.get("pruning_ratio", float("nan"))),
        "total_s": t_plain,
        "speedup_vs_reference": (t_ref / t_plain) if t_plain > 0 else None,
        "symbols": _symbols_fingerprint(plain.symbols_raw, gain_model),
    }

    out["_L"] = L
    return out


def _agreement(out: dict, gain_model: GainModel) -> dict:
    """Per-record agreement of certified B1 with the full-window reference."""
    ref, cert, plain = out["reference"], out["certified"], out["stage3a_plain"]
    scale = max(1.0, abs(ref["explained"]))
    same_symbols = (cert["symbols"]["sha256_gauge_fixed"]
                    == ref["symbols"]["sha256_gauge_fixed"])
    return {
        "certified_k_equals_reference": bool(cert["k"] == ref["k"]),
        "certified_explained_rel_diff": abs(cert["explained"] - ref["explained"]) / scale,
        "certified_profile_likelihood_diff": abs(
            cert["profile_likelihood"] - ref["profile_likelihood"]),
        "certified_gain_abs_diff": abs(
            complex(*cert["gain"]) - complex(*ref["gain"])),
        "certified_symbols_gauge_fixed_match": bool(same_symbols),
        "certified_delay_exact_hit": None,      # filled by the caller (needs k_true)
        "plain_k_equals_reference": bool(plain["k"] == ref["k"]),
        "plain_k_equals_certified": bool(plain["k"] == cert["k"]),
        "plain_explained_rel_diff": abs(plain["explained"] - ref["explained"]) / scale,
        "reference_n_tied_windows": int(ref["n_tied_windows"]),
        "certified_n_tie_candidates": int(cert["n_tie_candidates"]),
        "reference_is_unique_optimum": bool(ref["n_tied_windows"] == 1),
    }


def freeze_samplewise_protocol(n_records: int = N_RECORDS,
                               snr_db: Sequence[float] = SAMPLEWISE_SNR_DB,
                               cells: Sequence[dict] = SAMPLEWISE_CELLS):
    """Write the pre-registration manifest.  Must be called before the campaign."""
    frozen_cells = []
    seeds = []
    for cell in cells:
        for gm in ("complex", "positive_real"):
            frozen_cells.append({**cell, "gain_model": gm})
            for j, s in enumerate(snr_db):
                seeds.append(_seed_for(cell["cell"], gm, s, 0))
    manifest = build_manifest(
        "stage3b_samplewise",
        cells=frozen_cells,
        seeds=seeds,
        snr_db=list(snr_db),
        n_records=n_records,
        algorithm={
            "model": "y = g P_k X S b + w with S = I_M, B = M (samplewise)",
            "methods": ["reference:fast_scan.exact_ml_scan(chunk=1)",
                        "certified:stage3b.certified.certified_bnb(certify=True)",
                        "stage3a_plain:multihypothesis.bound_driven_full_prune"],
            "pruning_rule": "prune iff max_remaining U_upper < J_lower (STRICT)",
            "upper_envelope": ("U_upper from certified_upper_bound: gamma_{q_r+2} on "
                               "each block correlation, gamma_B on the sum of moduli, "
                               "one ulp on each |c| and on the square and the division"),
            "lower_envelope": ("J_lower from certified_incumbent evaluated on a "
                               "verified-feasible b in Q^B; None (no bound) if b is "
                               "not exactly an alphabet point"),
            "tie_break": "smallest k among exactly equal explained energies",
            "gauge": ("complex: canonical b_0 = 1 with the gain co-rotated; "
                      "positive-real: no gauge, never rotated"),
            "chunk": CHUNK,
            "chunk_justification": ("measured in pre-flight: at B=320 chunk=1 is both "
                                    "faster (15.2 s vs 27.2 s) and 500x smaller "
                                    "(7.2 MiB vs 3683 MiB) than chunk=512"),
            "float64_margin": "none; safety comes from the envelopes, not a margin",
        },
        statistics_method={
            "binary": "Wilson score interval, 95%; Clopper-Pearson also reported",
            "continuous": "paired bootstrap on the record-level difference, 2000 draws",
            "pairing": "the same record is fed to every method; never reshuffled",
            "note": ("a 100/100 bootstrap interval is degenerate and is not reported "
                     "as if it carried no uncertainty"),
        },
        extra={
            "seed_base": SEED_BASE,
            "seed_rule": "sha256(seed_base | cell | gain_model | snr | index) mod 2**31",
            "n_records_per_cell": n_records,
            "preflight_measured": {
                "M320_N3200_correlation_ms": 19.93,
                "M320_N3200_bound_ms": 3.30,
                "M320_N3200_sort_ms": 0.12,
                "M320_N3200_one_scalar_sweep_ms": 8.53,
                "M320_N3200_full_batched_chunk1_s": 15.22,
                "M320_N3200_full_batched_chunk512_s": 27.15,
                "M320_N3200_full_batched_chunk512_peak_mib": 3682.9,
                "M320_N3200_positive_real_batched_ms": 9.38,
            },
        },
    )
    return manifest


def _seed_for(cell: str, gain_model: str, snr_db: float, index: int) -> int:
    """Deterministic per-record seed, frozen by construction."""
    import hashlib
    tag = f"{SEED_BASE}|{cell}|{gain_model}|{snr_db}|{index}".encode()
    return int(hashlib.sha256(tag).hexdigest(), 16) % (2 ** 31)


def run_samplewise_campaign(cells: Sequence[dict] = SAMPLEWISE_CELLS,
                            snr_db: Sequence[float] = SAMPLEWISE_SNR_DB,
                            n_records: int = N_RECORDS,
                            *, manifest_name: str = "stage3b_samplewise",
                            audit_small_b: bool = True,
                            progress: bool = True) -> dict:
    """Run the frozen samplewise campaign and write JSONL + JSON under results/."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    manifest = None
    mpath = RESULTS_DIR.parent / "manifests" / f"{manifest_name}.manifest.json"
    if mpath.exists():
        from .protocol import load_manifest
        manifest = load_manifest(manifest_name)

    jsonl_path = RESULTS_DIR / "stage3b_samplewise_records.jsonl"
    rows = []
    t_start = time.perf_counter()
    with jsonl_path.open("w", encoding="utf-8") as fh:
        for cell in cells:
            M, N = int(cell["M"]), int(cell["N"])
            seg = samplewise_segmentation(M)
            x = lfm_reference(M, 8e-6, 10e6)
            L = num_legal_windows(N, M)
            for gm_name in ("complex", "positive_real"):
                gm = GainModel(gm_name)
                for s in snr_db:
                    for i in range(n_records):
                        seed = _seed_for(cell["cell"], gm_name, float(s), i)
                        rec = simulate_record(seg=seg, n_len=N, x=x, gain_model=gm,
                                              snr_db=float(s), seed=seed)
                        out = _run_one(cell, gm, float(s), seed, rec.y, x, seg)
                        agr = _agreement(out, gm)
                        agr["certified_delay_exact_hit"] = bool(
                            out["certified"]["k"] == rec.k_true)
                        agr["reference_delay_exact_hit"] = bool(
                            out["reference"]["k"] == rec.k_true)
                        row = {
                            "cell": cell["cell"], "M": M, "N": N, "L": L,
                            "B": seg.B, "gain_model": gm_name, "snr_db": float(s),
                            "seed": seed, "record_index": i, "k_true": int(rec.k_true),
                            "methods": out, "agreement": agr,
                            "manifest_sha256": manifest.sha256 if manifest else None,
                        }
                        fh.write(json.dumps(row, ensure_ascii=False) + "\n")
                        rows.append(row)
                        if progress:
                            print(f"  {cell['cell']:<24} {gm_name:<14} "
                                  f"snr={s:>5} rec={i:>3} "
                                  f"ref={out['reference']['total_s']*1e3:8.1f}ms "
                                  f"cert={out['certified']['total_s']*1e3:7.2f}ms "
                                  f"solved={out['certified']['n_windows_exact_solved']:<5} "
                                  f"agree_k={agr['certified_k_equals_reference']}",
                                  flush=True)

    summary = _summarise(rows)
    summary["elapsed_s"] = time.perf_counter() - t_start
    summary["n_records_total"] = len(rows)
    summary["records_file"] = jsonl_path.name
    summary["manifest_sha256"] = manifest.sha256 if manifest else None
    if manifest is not None:
        summary["source_verification"] = verify_manifest(manifest)

    # Peak memory is a separate pass in a fresh interpreter per (cell, gain model,
    # method).  Running it inline would either distort the timings above or report
    # a process-wide high-water mark that cannot be attributed to one method.
    if progress:
        print("  measuring peak memory in fresh subprocesses ...", flush=True)
    summary["peak_memory"] = measure_all_peak_memory(cells, snr_db)

    (RESULTS_DIR / "stage3b_samplewise_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return summary


def measure_all_peak_memory(cells: Sequence[dict] = SAMPLEWISE_CELLS,
                            snr_db: Sequence[float] = SAMPLEWISE_SNR_DB) -> list[dict]:
    """One fresh-interpreter peak-memory probe per (cell, gain model, method).

    Uses the middle SNR of the preregistered grid and record index 0, so the probe
    is itself reproducible from the frozen manifest.  Failures are returned as
    records with an ``error`` key rather than dropped: a configuration that could
    not be measured is a result.
    """
    from .memprobe import measure_peak_memory
    probe_snr = float(snr_db[len(snr_db) // 2])
    out = []
    for cell in cells:
        for gm_name in ("complex", "positive_real"):
            seed = _seed_for(cell["cell"], gm_name, probe_snr, 0)
            for method in ("reference", "certified", "stage3a_plain"):
                r = measure_peak_memory(cell["cell"], gm_name, probe_snr, seed, method)
                r["probe_snr_db"] = probe_snr
                out.append(r)
                print(f"    {cell['cell']:<24} {gm_name:<14} {method:<14} "
                      f"peak={r.get('peak_mib_attributable', float('nan')):8.2f} MiB "
                      f"floor={r.get('interpreter_floor_mib', float('nan')):6.2f} MiB"
                      + ("  ERROR" if "error" in r else ""), flush=True)
    return out


def _summarise(rows: list[dict]) -> dict:
    """Aggregate per (cell, gain model, SNR) and overall."""
    from collections import defaultdict
    groups = defaultdict(list)
    for r in rows:
        groups[(r["cell"], r["gain_model"], r["snr_db"])].append(r)

    per_cell = []
    for key in sorted(groups):
        g = groups[key]
        cell, gm, snr = key
        n = len(g)
        agree = sum(1 for r in g if r["agreement"]["certified_k_equals_reference"])
        plain_agree = sum(1 for r in g if r["agreement"]["plain_k_equals_reference"])
        sym = sum(1 for r in g
                  if r["agreement"]["certified_symbols_gauge_fixed_match"])
        hit = sum(1 for r in g if r["agreement"]["certified_delay_exact_hit"])
        solved = np.array([r["methods"]["certified"]["n_windows_exact_solved"] for r in g])
        L = g[0]["L"]
        t_ref = np.array([r["methods"]["reference"]["total_s"] for r in g])
        t_cert = np.array([r["methods"]["certified"]["total_s"] for r in g])
        t_plain = np.array([r["methods"]["stage3a_plain"]["total_s"] for r in g])
        per_cell.append({
            "cell": cell, "gain_model": gm, "snr_db": snr, "n_records": n, "L": L,
            "k_agreement_with_reference": agree,
            "k_agreement_rate": agree / n,
            "plain_b1_k_agreement": plain_agree,
            "symbol_agreement_gauge_fixed": sym,
            "delay_exact_hits": hit,
            "mean_exact_solved": float(solved.mean()),
            "max_exact_solved": int(solved.max()),
            "mean_exact_solve_fraction": float(solved.mean() / L),
            "mean_pruning_ratio": float(1.0 - solved.mean() / L),
            "reference_total_ms_mean": float(t_ref.mean() * 1e3),
            "certified_total_ms_mean": float(t_cert.mean() * 1e3),
            "plain_total_ms_mean": float(t_plain.mean() * 1e3),
            "speedup_certified_mean": float(np.mean(t_ref / np.maximum(t_cert, 1e-12))),
            "speedup_certified_median": float(np.median(t_ref / np.maximum(t_cert, 1e-12))),
            "speedup_plain_mean": float(np.mean(t_ref / np.maximum(t_plain, 1e-12))),
            "reference_total_ms_p95": float(np.percentile(t_ref, 95) * 1e3),
            "certified_total_ms_p95": float(np.percentile(t_cert, 95) * 1e3),
            "mean_correlation_ms": float(np.mean(
                [r["methods"]["certified"]["timings_s"]["correlation_s"] for r in g]) * 1e3),
            "mean_bound_ms": float(np.mean(
                [r["methods"]["certified"]["timings_s"]["bound_s"] for r in g]) * 1e3),
            "mean_sort_ms": float(np.mean(
                [r["methods"]["certified"]["timings_s"]["sort_s"] for r in g]) * 1e3),
            "mean_exact_solve_ms": float(np.mean(
                [r["methods"]["certified"]["timings_s"]["exact_solve_s"] for r in g]) * 1e3),
            "n_records_with_ties": int(sum(
                1 for r in g if not r["agreement"]["reference_is_unique_optimum"])),
            "max_explained_rel_diff": float(max(
                r["agreement"]["certified_explained_rel_diff"] for r in g)),
        })

    overall = {
        "n_records": len(rows),
        "k_agreement_total": sum(1 for r in rows
                                 if r["agreement"]["certified_k_equals_reference"]),
        "plain_agreement_total": sum(1 for r in rows
                                     if r["agreement"]["plain_k_equals_reference"]),
        "symbol_agreement_total": sum(
            1 for r in rows if r["agreement"]["certified_symbols_gauge_fixed_match"]),
        "disagreements": [
            {"cell": r["cell"], "gain_model": r["gain_model"], "snr_db": r["snr_db"],
             "seed": r["seed"], "k_ref": r["methods"]["reference"]["k"],
             "k_cert": r["methods"]["certified"]["k"],
             "n_tied": r["agreement"]["reference_n_tied_windows"]}
            for r in rows if not r["agreement"]["certified_k_equals_reference"]
        ],
    }
    overall["k_agreement_rate"] = (overall["k_agreement_total"] / len(rows)) if rows else None
    return {"per_cell": per_cell, "overall": overall}
