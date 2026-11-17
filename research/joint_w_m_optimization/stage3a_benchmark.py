"""Stage 3A benchmark driver: paired protocol, all metrics, reproducible JSON.

Run from the repository root::

    python research/joint_w_m_optimization/stage3a_benchmark.py --smoke
    python research/joint_w_m_optimization/stage3a_benchmark.py
    python research/joint_w_m_optimization/stage3a_benchmark.py --memory-probe

What this file does and does not decide
---------------------------------------
Every algorithm it runs is defined elsewhere: the three production baselines in
:mod:`stage3a_baselines`, the exact reference in :mod:`fast_scan`, the
multi-hypothesis strategies in :mod:`multihypothesis`, the configurations in
:mod:`stage3a_configs`.  This module only *orchestrates* them under one protocol
and measures them with one metric function, so no method can be favoured by the
harness.

Protocol (task section 6)
-------------------------
* one cell = (configuration, delay mode, gain model, SNR);
* record ``i`` of a cell is generated **once** from a fixed seed and passed
  unchanged to every method -- strict pairing;
* seeds derive from ``STAGE3A_PROTOCOL['seed_start']`` and a CRC of the cell key,
  so adding or removing a configuration never renumbers an existing cell;
* nothing is tuned on the reported cells: every algorithm parameter is either the
  frozen production preset or a value fixed in :mod:`stage3a_configs` before the
  first run;
* the actual per-cell sample count is stored in the results, never implied.

Outputs
-------
``stage3a_results.json``
    Aggregates with bootstrap confidence intervals, full provenance, the method
    catalogue (including asymptotic complexity and declared model mismatches) and
    the sha256 of the record file.
``stage3a_records.jsonl.gz``
    One line per (record, method): the complete raw audit trail.  Read it with
    ``gzip.open(path, 'rt')`` -- nothing is discarded to keep the JSON small.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import platform
import subprocess
import sys
import time
import zlib
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional, Sequence

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
for _p in (str(ROOT), str(ROOT / "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from research.joint_w_m_optimization import multihypothesis as mh  # noqa: E402
from research.joint_w_m_optimization import stage3a_baselines as bl  # noqa: E402
from research.joint_w_m_optimization.fast_scan import exact_ml_scan  # noqa: E402
from research.joint_w_m_optimization.model import (  # noqa: E402
    GainModel, SimulationRecord, simulate_record,
)
from research.joint_w_m_optimization.stage3a_configs import (  # noqa: E402
    STAGE3A_CONFIGS, STAGE3A_PROTOCOL, DelayMode, RadarConfig, config_by_name,
)
from research.joint_w_m_optimization.validation import environment_snapshot  # noqa: E402

__all__ = [
    "AGGREGATED_METRICS",
    "ASYMPTOTIC_COMPLEXITY",
    "DELAY_MODES_BY_CONFIG",
    "MULTIHYPOTHESIS_CONFIGS",
    "aggregate_rows",
    "bootstrap_mean_ci",
    "cell_key",
    "cell_seed_base",
    "complexity_family",
    "make_record",
    "measure_peak_memory",
    "multihypothesis_variants",
    "peak_memory_bytes",
    "run_cell_stage3a1",
    "run_multihypothesis_variants",
    "run_stage3a",
]

HERE = Path(__file__).resolve().parent
DEFAULT_RESULTS = HERE / "stage3a_results.json"
DEFAULT_RECORDS = HERE / "stage3a_records.jsonl.gz"

#: Configurations also run in the fully blind ``uniform`` delay mode.  ``range``
#: mode reproduces the production range gate (5--6 km) and is run for *every*
#: configuration; ``uniform`` mode draws the delay over all ``L`` windows and is
#: the harder, worst-case blind search.  Running it on the two largest window
#: counts keeps the total cell count reportable in one session; the choice is
#: recorded in the results file rather than left implicit.
DELAY_MODES_BY_CONFIG = {
    "production": (DelayMode.RANGE, DelayMode.UNIFORM),
    "long_pulse": (DelayMode.RANGE, DelayMode.UNIFORM),
}
DEFAULT_DELAY_MODES = (DelayMode.RANGE,)

#: Stage 3A-2 configurations.  Section 5.1 leaves the configuration choice to
#: computational feasibility; these three span B=16 uniform, B=14 non-uniform
#: with a short tail, and M=640 with B=32.
MULTIHYPOTHESIS_CONFIGS = ("production", "short_tail", "long_pulse")

#: Strategy C parameters, fixed before any run and never tuned on reported cells.
STRATEGY_C_REFINE_RADIUS = 4
STRATEGY_C_MIN_SEPARATION = STRATEGY_C_REFINE_RADIUS + 1
STRATEGY_C_ROUNDS = 2

AGGREGATED_METRICS = (
    "delay_hit", "delay_abs_error", "ser", "ser_raw", "ser_gauge_resolved",
    "frame_correct", "joint_success", "gain_nmse", "gain_nmse_product",
    "explained", "profile_likelihood", "residual_own_gain", "runtime_s",
    "n_windows_scored", "n_windows_demodulated", "n_windows_exact_solved",
    "n_tied_windows", "per_sample_accuracy_percent_production",
    "recalled_global_optimum", "recalled_true_delay", "n_candidates",
    "n_prunable", "bound_looseness_at_global_optimum",
    "bound_rank_of_global_optimum", "pruning_ratio", "exact_solve_fraction",
)

#: Metrics whose uncertainty can change a conclusion (task section 6): stored
#: with a percentile bootstrap interval over the paired records.
CI_METRICS = (
    "delay_hit", "delay_abs_error", "ser", "frame_correct", "joint_success",
    "gain_nmse", "explained", "profile_likelihood", "runtime_s",
    "recalled_global_optimum", "recalled_true_delay",
)

#: Secondary metrics: the mean is reported, and the interval is deliberately
#: omitted rather than implied.  ``ser_raw``/``ser_gauge_resolved`` are the two
#: gauge readings of which ``ser`` selects the physically valid one for the gain
#: model in use, so they are kept for transparency but not doubly intervalled.
MEAN_ONLY_METRICS = (
    "ser_raw", "ser_gauge_resolved", "gain_nmse_product", "residual_own_gain",
    "per_sample_accuracy_percent_production", "n_candidates", "n_tied_windows",
    "n_prunable", "bound_looseness_at_global_optimum",
    "bound_rank_of_global_optimum", "pruning_ratio", "exact_solve_fraction",
)

#: Window-budget bookkeeping (section 7).  These are *counts of work performed*,
#: not samples of a random variable, so bootstrapping them would be meaningless;
#: mean/min/max over records is the honest summary (min == max for every method
#: whose budget does not depend on the data).
COUNTER_METRICS = ("n_windows_scored", "n_windows_demodulated",
                   "n_windows_exact_solved")

assert set(AGGREGATED_METRICS) == set(CI_METRICS) | set(MEAN_ONLY_METRICS) | set(COUNTER_METRICS)

#: Per-row keys that are constant for a method and therefore live in the
#: catalogue instead of in every one of the ~200k record lines.
ROW_COMPRESSION_DROP = ("model_mismatch", "gain_model_capability",
                        "supports_positive_real", "gain_source",
                        "coarse_rule", "demodulator", "strategy", "coarse_mode",
                        "role")

#: Metrics for which the full percentile set is stored in the results JSON.
#: Section 4.2 explicitly requires P50/P95 runtimes; the others are the
#: quantities whose spread (not just mean) changes the conclusion.  Every metric
#: keeps its mean and bootstrap interval, so nothing required is dropped -- this
#: only keeps a 108-cell results file reviewable instead of tens of megabytes.
PERCENTILE_METRICS = ("runtime_s", "delay_abs_error", "gain_nmse", "explained",
                      "profile_likelihood")

#: Bytes in one ``complex128`` sample, taken from numpy rather than written as a
#: literal: the sliding-window matrix cost is ``L * M * itemsize``.
_COMPLEX128_BYTES = int(np.dtype(np.complex128).itemsize)

#: Read chunk for hashing multi-megabyte artefacts (1 MiB).
_SHA256_CHUNK_BYTES = 1024 * 1024


def _round6(value: float) -> float:
    """Round to six significant digits: far beyond any precision claimed here."""
    if not np.isfinite(value):
        return float(value)
    return float(f"{value:.6g}")


#: Asymptotic cost per record, with ``L = N - M + 1`` legal windows (section 7).
ASYMPTOTIC_COMPLEXITY = {
    "direct_search": {
        "time": "O(L M) matched filter + O(M) demodulation",
        "memory": "O(L M) sliding-window matrix",
        "depends_on": {"L": 1, "M": 2, "B": 0, "K": 0},
        "windows_scored": "L", "windows_exact_solved": "0",
    },
    "expp_1d": {
        "time": "O(L M) STCI + O(L M) gated EXPP correlations + T projected-gradient "
                "steps with simplex projection O(L log L)",
        "memory": "O(L M) sliding-window matrix + O(L) distribution",
        "depends_on": {"L": 1, "M": 2, "B": 0, "K": 0},
        "windows_scored": "2 L", "windows_exact_solved": "0",
    },
    "topk_candidate_search": {
        "time": "O(L M) STCI + am_iter * ( O(L M) EXPP + O(top_k * (M B_per_sample + "
                "inner * M)) LS-EXPP-I )",
        "memory": "O(L M) sliding-window matrix",
        "depends_on": {"L": 1, "M": 2, "B": 0, "K": 0},
        "windows_scored": "L + am_iter * (2 * search_half + 1)",
        "windows_exact_solved": "0",
    },
    "exact_ml_full_window": {
        "time": "O(L M) block correlations + O(L B) (positive real) or O(L B^2) (complex)",
        "memory": "O(chunk * B^2) with chunked evaluation; O(L B) for the correlations",
        "depends_on": {"L": 1, "M": 1, "B": 2, "K": 0},
        "windows_scored": "L", "windows_exact_solved": "L",
    },
    "stci_direct": {
        "time": "O(L M) STCI + O(M) demodulation",
        "memory": "O(L M) sliding-window matrix",
        "depends_on": {"L": 1, "M": 2, "B": 0, "K": 0},
        "windows_scored": "L", "windows_exact_solved": "0",
    },
    "stci_ls_expp": {
        "time": "O(L M) STCI + O(outer * inner * M) LS-EXPP-I",
        "memory": "O(L M) sliding-window matrix",
        "depends_on": {"L": 1, "M": 2, "B": 0, "K": 0},
        "windows_scored": "L", "windows_exact_solved": "0",
    },
    "mh_A_*": {
        "time": "coarse score (matched filter O(N log N), STCI O(L M), block energy "
                "O(L M)) + O(K M + K B^2) exact re-ranking",
        "memory": "O(L) scores + O(K B^2) chunked re-ranking",
        "depends_on": {"L": 1, "M": 1, "B": 2, "K": 1},
        "windows_scored": "L", "windows_exact_solved": "K",
    },
    "mh_B_subset_bound": {
        "time": "O(L q_R) partial correlations with q_R = sum of the subset block "
                "lengths + O(L) bound + O(K M + K B^2) exact re-ranking",
        "memory": "O(L) bound + O(K B^2)",
        "depends_on": {"L": 1, "M": 1, "B": 2, "K": 1},
        "windows_scored": "L", "windows_exact_solved": "K",
    },
    "mh_B1_branch_and_bound": {
        "time": "O(L M + L B) for all block correlations and bound (B1) + "
                "O(n_solved * B^2) exact solves, n_solved << L in practice",
        "memory": "O(L B) correlations + O(L) bounds",
        "depends_on": {"L": 1, "M": 1, "B": 2, "K": 0},
        "windows_scored": "L", "windows_exact_solved": "adaptive, measured",
    },
    "mh_C_*": {
        "time": "coarse score + O(rounds * K * (2 Delta + 1) * (M + B^2)) exact "
                "refinement",
        "memory": "O(L) scores + O(L) hypothesis map",
        "depends_on": {"L": 1, "M": 1, "B": 2, "K": 1},
        "windows_scored": "L", "windows_exact_solved": "K + rounds * K * (2 Delta + 1)",
    },
}


# ----------------------------------------------------------------------
# Cells, seeds and records
# ----------------------------------------------------------------------
def cell_key(cfg_name: str, delay_mode: str, gain_model: str, snr_db: float) -> str:
    """Stable string identity of one experimental cell."""
    return f"{cfg_name}|{delay_mode}|{gain_model}|{snr_db:g}"


def cell_seed_base(key: str, seed_start: int) -> int:
    """Deterministic seed base for a cell, independent of the cell enumeration.

    A CRC of the cell key keeps seeds stable when configurations are added or
    removed, so a rerun of one cell reproduces exactly the same records.
    """
    return int(seed_start) + int(zlib.crc32(key.encode("utf-8")) % 10000) * 1000


def make_record(cfg: RadarConfig, delay_mode: str, gain_model: GainModel,
                snr_db: float, seed: int) -> SimulationRecord:
    """Generate one record: the true delay from physical timing, then the model."""
    rng = np.random.default_rng([int(seed), 1])
    k_true = cfg.draw_delay(rng, delay_mode)
    return simulate_record(seg=cfg.segmentation, n_len=cfg.N, x=cfg.reference(),
                           gain_model=GainModel(gain_model), snr_db=float(snr_db),
                           seed=int(seed), sigma=float(STAGE3A_PROTOCOL["sigma"]),
                           k_true=k_true)


# ----------------------------------------------------------------------
# Uncertainty
# ----------------------------------------------------------------------
def bootstrap_mean_ci(values, *, n_boot: int, seed: int,
                      confidence: float, percentiles: bool = False) -> Optional[dict]:
    """Percentile bootstrap CI for a mean, matching the production convention.

    The returned dict is deliberately small -- mean, interval, ``n`` -- because it
    is emitted once per (cell, method, metric).  ``percentiles=True`` adds the
    p50/p95/min/max spread for the metrics that need it.
    """
    arr = np.asarray(values, dtype=np.float64).ravel()
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return None
    tail = 100.0 * (1.0 - float(confidence)) / 2.0
    if n_boot > 0 and arr.size > 1:
        idx = np.random.default_rng(int(seed)).integers(0, arr.size, size=(int(n_boot), arr.size))
        lo, hi = np.percentile(arr[idx].mean(axis=1), [tail, 100.0 - tail])
    else:  # a single record: no resampling information available
        lo = hi = float(arr.mean())
    out = {"mean": _round6(float(arr.mean())), "ci_lo": _round6(float(lo)),
           "ci_hi": _round6(float(hi)), "n": int(arr.size)}
    if percentiles:
        out.update({"p50": _round6(float(np.percentile(arr, 50))),
                    "p95": _round6(float(np.percentile(arr, 95))),
                    "min": _round6(float(arr.min())),
                    "max": _round6(float(arr.max())),
                    "sd": _round6(float(arr.std(ddof=1))) if arr.size > 1 else 0.0})
    return out


def aggregate_rows(rows: Sequence[dict], boot: dict) -> dict:
    """Per-cell, per-method aggregate of every metric in section 4.2."""
    out: dict = {"n_records": len(rows)}

    def values_of(name: str) -> list[float]:
        return [float(row[name]) for row in rows if row.get(name) is not None]

    for name in CI_METRICS:
        values = values_of(name)
        if not values:
            continue
        stat = bootstrap_mean_ci(values, percentiles=name in PERCENTILE_METRICS,
                                 **boot)
        if stat is not None:
            out[name] = stat
    for name in MEAN_ONLY_METRICS:
        values = values_of(name)
        if values:
            out[name] = _round6(float(np.mean(values)))
    for name in COUNTER_METRICS:
        values = values_of(name)
        if values:
            out[name] = {"mean": _round6(float(np.mean(values))),
                         "min": _round6(float(np.min(values))),
                         "max": _round6(float(np.max(values)))}
    errors = np.asarray([int(row["delay_error"]) for row in rows], dtype=np.int64)
    if errors.size:
        unique, counts = np.unique(errors, return_counts=True)
        out["delay_error_histogram"] = {str(int(u)): int(c) for u, c in zip(unique, counts)}
        out["delay_error_within_1"] = _round6(float(np.mean(np.abs(errors) <= 1)))
        out["delay_error_within_2"] = _round6(float(np.mean(np.abs(errors) <= 2)))
        out["delay_error_mode"] = int(unique[int(np.argmax(counts))])
    return out


# ----------------------------------------------------------------------
# Peak memory
# ----------------------------------------------------------------------
def peak_memory_bytes() -> tuple[Optional[int], str]:
    """Best available process high-water mark, with the source named.

    ``psutil`` is used when present (``peak_wset`` on Windows, ``ru_maxrss``
    elsewhere) and the answer degrades gracefully to current RSS or to
    ``tracemalloc``; it never raises, because a missing optional dependency must
    not invalidate an experiment.  The source string is stored in the results so
    the reader knows exactly which quantity was measured.
    """
    try:
        import psutil  # noqa: PLC0415 - optional dependency, probed at runtime
    except ImportError:
        psutil = None
    if psutil is not None:
        try:
            info = psutil.Process().memory_info()
            peak = int(getattr(info, "peak_wset", 0) or 0)
            if peak > 0:
                return peak, "psutil memory_info().peak_wset (Windows working-set peak)"
        except Exception:  # pragma: no cover - platform dependent
            pass
    try:
        import resource  # noqa: PLC0415 - POSIX only
        ru = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        scale = 1 if sys.platform == "darwin" else 1024
        if ru > 0:
            return ru * scale, "resource.getrusage().ru_maxrss (POSIX peak RSS)"
    except Exception:
        pass
    if psutil is not None:
        try:
            rss = int(psutil.Process().memory_info().rss)
            if rss > 0:
                return rss, "psutil memory_info().rss (CURRENT, not a peak)"
        except Exception:  # pragma: no cover
            pass
    if sys.gettrace() is None:
        try:
            import tracemalloc  # noqa: PLC0415
            if tracemalloc.is_tracing():
                return int(tracemalloc.get_traced_memory()[1]), \
                    "tracemalloc peak (Python allocations only)"
        except Exception:  # pragma: no cover
            pass
    return None, "unavailable on this platform"


#: Phases measured in *separate* subprocesses.  A process high-water mark is
#: monotonic, so measuring baselines and multi-hypothesis in one interpreter
#: would report ``max(peak_baselines, peak_multihypothesis)`` for both and hide
#: which phase actually allocates.  One subprocess per phase makes each number
#: attributable to a single phase.
MEMORY_PROBE_PHASES = ("baselines", "multihypothesis")


def _memory_probe_payload(cfg_name: str, gain_model: GainModel, phase: str,
                          n_records: int, snr_db: float) -> dict:
    """Run inside a fresh subprocess: measure one phase's high-water mark.

    Returns the peak of the whole process (interpreter + imports + work).  The
    caller subtracts the separately measured ``interpreter_and_imports`` peak so
    that the reported figure is the memory attributable to the algorithm rather
    than to importing numpy.
    """
    cfg = config_by_name(cfg_name)
    for i in range(n_records):
        rec = make_record(cfg, DelayMode.RANGE, gain_model, snr_db, 20261117 + i)
        if phase == "baselines":
            bl.run_all_methods(rec)
        elif phase == "multihypothesis":
            ref = exact_ml_scan(rec.y, rec.x, rec.seg, gain_model)
            # K = 64 is the largest K the benchmark reports; memory is dominated
            # by the O(L B) correlation array and the O(L M) sliding-window
            # matrix, not by K, so one K value per phase is enough.
            run_multihypothesis_variants(rec, ref.k, ks=(1, 64))
        else:  # pragma: no cover - guarded by MEMORY_PROBE_PHASES
            raise ValueError(f"unknown probe phase {phase!r}")
    peak, source = peak_memory_bytes()
    return {"config": cfg_name, "gain_model": gain_model.value, "phase": phase,
            "peak": peak, "source": source,
            "L": cfg.L, "M": cfg.M, "B": cfg.B,
            "windows_matrix_bytes": int(cfg.L * cfg.M * _COMPLEX128_BYTES),
            "platform": platform.platform(), "python": sys.version.split()[0]}


def _probe_subprocess(extra_args: Sequence[str]) -> Optional[dict]:
    """Start one clean interpreter, return its ``MEMORY_PROBE_JSON`` payload."""
    cmd = [sys.executable, str(HERE / "stage3a_benchmark.py"), "--memory-probe",
           *extra_args]
    proc = subprocess.run(cmd, capture_output=True, text=True, cwd=str(ROOT))
    for line in proc.stdout.splitlines():
        if line.startswith("MEMORY_PROBE_JSON "):
            return json.loads(line[len("MEMORY_PROBE_JSON "):])
    return {"error": "probe produced no payload", "returncode": proc.returncode,
            "stderr_tail": proc.stderr[-2000:]}


def measure_peak_memory(configs: Sequence[str], n_records: int = 1,
                        snr_db: float = 4.0) -> dict:
    """Measure peak memory in *fresh subprocesses* so each number is attributable.

    The parent process has already imported everything and run experiments, so
    its high-water mark says nothing about one method.  Each
    ``(config, gain model, phase)`` therefore gets its own clean interpreter, and
    the interpreter-plus-imports peak is measured once more and subtracted, so
    what remains is the memory the algorithm itself allocates.
    """
    started = time.perf_counter()
    baseline_payload = _probe_subprocess(["--probe-phase", "interpreter"])
    base = int(baseline_payload.get("peak") or 0)
    source = baseline_payload.get("source", "unavailable on this platform")
    cells: dict = {}
    for cfg_name in configs:
        for gain_model in (GainModel.COMPLEX, GainModel.POSITIVE_REAL):
            entry: dict = {}
            for phase in MEMORY_PROBE_PHASES:
                payload = _probe_subprocess([
                    "--probe-configs", cfg_name,
                    "--probe-gain-model", gain_model.value,
                    "--probe-phase", phase,
                    "--probe-records", str(int(n_records)),
                    "--probe-snr", str(float(snr_db))])
                if "peak" not in payload:
                    entry[phase] = {"available": False, **payload}
                    continue
                peak = int(payload["peak"])
                entry[phase] = {
                    "available": True,
                    "peak_bytes": peak,
                    "peak_mib": peak / (1024.0 ** 2),
                    "attributable_bytes": peak - base,
                    "attributable_mib": (peak - base) / (1024.0 ** 2),
                    "L": payload["L"], "M": payload["M"], "B": payload["B"],
                    "windows_matrix_bytes": payload["windows_matrix_bytes"],
                    "windows_matrix_mib": payload["windows_matrix_bytes"] / (1024.0 ** 2),
                }
            cells[f"{cfg_name}|{gain_model.value}"] = entry
    worst = max((v[p]["peak_bytes"] for v in cells.values() for p in v
                 if v[p].get("available")), default=0)
    return {"available": bool(cells), "source": source,
            "platform": baseline_payload.get("platform"),
            "python": baseline_payload.get("python"),
            "isolation": "one fresh subprocess per (config, gain model, phase)",
            "interpreter_and_imports_bytes": base,
            "interpreter_and_imports_mib": base / (1024.0 ** 2),
            "elapsed_s": time.perf_counter() - started,
            "probe_configs": list(configs),
            "probe_records_per_stage": int(n_records), "probe_snr_db": snr_db,
            "worst_peak_bytes": worst, "worst_peak_mib": worst / (1024.0 ** 2),
            "cells": cells}


# ----------------------------------------------------------------------
# Stage 3A-1: the four required competitors
# ----------------------------------------------------------------------
def run_cell_stage3a1(record: SimulationRecord, methods: Sequence[str]) -> list[dict]:
    """Run every baseline on one record and score them with one metric function."""
    outputs = bl.run_all_methods(record, methods)
    return [bl.evaluate_method(outputs[name], record) for name in methods]


# ----------------------------------------------------------------------
# Stage 3A-2: multi-hypothesis variants
# ----------------------------------------------------------------------
def multihypothesis_variants(ks: Sequence[int]) -> list[tuple[str, dict]]:
    """The named variant list: (label, kwargs for the dispatcher)."""
    variants: list[tuple[str, dict]] = []
    for mode in (mh.CoarseScore.MATCHED_FILTER, mh.CoarseScore.STCI,
                 mh.CoarseScore.BLOCK_ENERGY):
        for K in ks:
            variants.append((f"mh_A_{mode.value}_K{K}",
                             {"strategy": "A", "K": int(K), "score_mode": mode}))
    for K in ks:
        variants.append((f"mh_B_subset_bound_K{K}", {"strategy": "B", "K": int(K)}))
    variants.append(("mh_B1_branch_and_bound", {"strategy": "B1"}))
    for K in ks:
        variants.append((f"mh_C_sequential_K{K}", {"strategy": "C", "K": int(K)}))
    return variants


def run_multihypothesis_variants(record: SimulationRecord, k_global: int,
                                 ks: Sequence[int]) -> list[dict]:
    """Run every Stage 3A-2 variant on one record against a known global optimum.

    ``k_global`` is the window returned by the exact full scan; **Candidate
    Recall@K** is defined against it, not against the true delay, because the
    question in section 5 is how closely a cheap candidate set can approach the
    exact algorithm.  Recall against the true delay is reported alongside.
    """
    y, x, seg = record.y, record.x, record.seg
    gain_model = GainModel(record.gain_model)
    rows: list[dict] = []
    for label, spec in multihypothesis_variants(ks):
        strategy = spec["strategy"]
        if strategy == "A":
            res = mh.strategy_a_coarse_rerank(
                y, x, seg, gain_model, spec["K"], spec["score_mode"],
                sigma=record.sigma, k_global=k_global, k_true=record.k_true)
        elif strategy == "B":
            res = mh.strategy_b_bound_pruning(
                y, x, seg, gain_model, spec["K"], sigma=record.sigma,
                k_global=k_global, k_true=record.k_true)
        elif strategy == "B1":
            res = mh.bound_driven_full_prune(
                y, x, seg, gain_model, sigma=record.sigma,
                k_global=k_global, k_true=record.k_true)
        elif strategy == "C":
            res = mh.strategy_c_sequential(
                y, x, seg, gain_model, spec["K"],
                score_mode=mh.CoarseScore.STCI,
                refine_radius=STRATEGY_C_REFINE_RADIUS,
                min_separation=STRATEGY_C_MIN_SEPARATION,
                n_rounds=STRATEGY_C_ROUNDS, sigma=record.sigma,
                k_global=k_global, k_true=record.k_true)
        else:  # pragma: no cover - guarded by multihypothesis_variants
            raise ValueError(f"unknown strategy {strategy!r}")
        out = bl.method_output_from_multihypothesis(res, seg, label)
        rows.append(bl.evaluate_method(out, record))
    return rows


# ----------------------------------------------------------------------
# Provenance
# ----------------------------------------------------------------------
def _git_provenance() -> dict:
    def run(*args: str) -> Optional[str]:
        try:
            proc = subprocess.run(("git",) + args, capture_output=True, text=True,
                                  cwd=str(ROOT), timeout=30)
        except Exception:
            return None
        return proc.stdout.strip() if proc.returncode == 0 else None

    return {"branch": run("branch", "--show-current"),
            "head": run("log", "-1", "--format=%H"),
            "head_subject": run("log", "-1", "--format=%s"),
            "status_short": run("status", "--short", "--branch")}


def _sha256(path: Path) -> Optional[str]:
    if not path.is_file():
        return None
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(_SHA256_CHUNK_BYTES), b""):
            digest.update(block)
    return digest.hexdigest()


#: Variant labels are ``<family>_K<n>``; these two families carry several coarse
#: modes (A) or several refinement budgets (C) under one cost expression, so the
#: family key keeps the ``*`` wildcard.  ``mh_B_subset_bound`` and
#: ``mh_B1_branch_and_bound`` are separate strategies with separate costs and are
#: therefore their own families.
_WILDCARD_FAMILIES = ("mh_A_", "mh_C_")


def complexity_family(name: str) -> str:
    """Map a concrete variant label onto its :data:`ASYMPTOTIC_COMPLEXITY` key."""
    for prefix in _WILDCARD_FAMILIES:
        if name.startswith(prefix):
            return prefix + "*"
    if name.startswith("mh_B_subset_bound"):
        return "mh_B_subset_bound"
    return name


def method_catalogue(sample_rows: dict[str, dict]) -> dict:
    """Static per-method facts, taken from a real run so they cannot drift.

    Every variant gets an entry (its ``K`` is part of the name), while the
    asymptotic cost is stored once per *family* in ``complexity_families`` so the
    same ``O(...)`` string is not repeated dozens of times.
    """
    catalogue: dict = {}
    for name, row in sample_rows.items():
        family = complexity_family(name)
        if family not in ASYMPTOTIC_COMPLEXITY:  # pragma: no cover - guard
            raise KeyError(
                f"method {name!r} maps to complexity family {family!r}, which has "
                "no entry in ASYMPTOTIC_COMPLEXITY; section 7 requires the "
                "asymptotic cost of every reported method"
            )
        catalogue[name] = {
            "complexity_family": family,
            "coarse_rule": row.get("coarse_rule"),
            "demodulator": row.get("demodulator"),
            "gain_source": row.get("gain_source"),
            "role": row.get("role") or (
                "required competitor (task section 4.1)" if name in bl.PRIMARY_METHODS
                else ("auxiliary attribution diagnostic" if name in bl.AUXILIARY_METHODS
                      else "multi-hypothesis variant (task section 5)")),
            "supports_positive_real": bool(row.get("supports_positive_real", True)),
            # ``gain_model_capability`` is the method's static declaration and is
            # always present; ``model_mismatch`` is record-specific and is empty
            # for cells whose gain model the method is on (section 4.1).
            "gain_model_capability": row.get("gain_model_capability", ""),
            "model_mismatch": row.get("model_mismatch", ""),
            "K": row.get("K"),
            "uses_full_record_profile_likelihood": True,
            "final_ranking_criterion": "exact full-record profile likelihood J_k(b)",
        }
    return catalogue


# ----------------------------------------------------------------------
# Orchestration
# ----------------------------------------------------------------------
def _compact(row: dict) -> dict:
    return {key: value for key, value in row.items() if key not in ROW_COMPRESSION_DROP}


#: Cells between checkpoint writes.  A full run takes hours; if it is
#: interrupted, the aggregates of every completed cell are already on disk next
#: to the streaming per-record JSONL, so progress is inspectable and the partial
#: result is usable rather than lost.
CHECKPOINT_EVERY = 10


def _checkpoint_path(results_path: Path) -> Path:
    return results_path.with_name(results_path.stem + ".partial.json")


def _write_checkpoint(results_path: Path, cell_results: Sequence[dict]) -> None:
    """Dump the cells completed so far beside the final results file."""
    _checkpoint_path(results_path).write_text(
        json.dumps({"n_cells_completed": len(cell_results),
                    "cells": _jsonable(cell_results)},
                   separators=(",", ":"), allow_nan=False),
        encoding="utf-8")


def _jsonable(value):
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, np.ndarray):
        return [_jsonable(v) for v in value.tolist()]
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, (bool, int, float, str)) or value is None:
        return value
    return str(value)


def run_stage3a(args) -> dict:
    """Execute the requested cells and return the complete results dictionary."""
    started = time.perf_counter()
    boot = dict(STAGE3A_PROTOCOL["bootstrap"])
    boot["n_boot"] = int(args.n_boot)

    config_names = ([c.strip() for c in args.configs.split(",") if c.strip()]
                    if args.configs else [c.name for c in STAGE3A_CONFIGS])
    configs = [config_by_name(name) for name in config_names]
    snrs = ([float(v) for v in args.snr.split(",")] if args.snr
            else list(STAGE3A_PROTOCOL["snr_db"]))
    gain_models = ([GainModel(v.strip()) for v in args.gain_models.split(",")]
                   if args.gain_models
                   else [GainModel(v) for v in STAGE3A_PROTOCOL["gain_models"]])
    n_records = int(args.n_records)
    ks = tuple(int(v) for v in args.candidate_k.split(",")) if args.candidate_k \
        else tuple(STAGE3A_PROTOCOL["candidate_K"])
    methods = ([m.strip() for m in args.methods.split(",")] if args.methods
               else list(bl.ALL_METHODS))
    mh_config_names = ([c.strip() for c in args.mh_configs.split(",")]
                       if args.mh_configs else list(MULTIHYPOTHESIS_CONFIGS))
    mh_config_names = [c for c in mh_config_names if c in config_names]

    cells: list[dict] = []
    for cfg in configs:
        for delay_mode in (DELAY_MODES_BY_CONFIG.get(cfg.name, DEFAULT_DELAY_MODES)
                           if not args.delay_modes else
                           tuple(args.delay_modes.split(","))):
            for gain_model in gain_models:
                for snr in snrs:
                    cells.append({"cfg": cfg, "delay_mode": str(delay_mode),
                                  "gain_model": gain_model, "snr_db": float(snr)})
    if args.limit_cells:
        cells = cells[:int(args.limit_cells)]

    records_path = Path(args.records)
    results_path = Path(args.results)
    records_path.parent.mkdir(parents=True, exist_ok=True)

    print(f"[stage3a] {len(cells)} cells x {n_records} records x "
          f"{len(methods)} baselines; stage3a2 on {len(mh_config_names)} configs "
          f"x {len(multihypothesis_variants(ks))} variants", flush=True)

    sample_rows: dict[str, dict] = {}
    n_rows = 0
    cell_results: list[dict] = []
    total_records = 0

    with gzip.open(records_path, "wt", encoding="utf-8", compresslevel=6) as stream:
        for cell_index, cell in enumerate(cells):
            cfg = cell["cfg"]
            gain_model = cell["gain_model"]
            key = cell_key(cfg.name, cell["delay_mode"], gain_model.value, cell["snr_db"])
            seed_base = cell_seed_base(key, int(STAGE3A_PROTOCOL["seed_start"]))
            cell_started = time.perf_counter()
            baseline_rows: dict[str, list[dict]] = {name: [] for name in methods}
            mh_rows: dict[str, list[dict]] = {}
            do_mh = (not args.skip_multihypothesis) and cfg.name in mh_config_names
            k_true_list: list[int] = []

            for i in range(n_records):
                seed = seed_base + i
                record = make_record(cfg, cell["delay_mode"], gain_model,
                                     cell["snr_db"], seed)
                k_true_list.append(int(record.k_true))
                rows = run_cell_stage3a1(record, methods)
                for name, row in zip(methods, rows):
                    row.update({"cell": key, "stage": "3a1", "config": cfg.name,
                                "delay_mode": cell["delay_mode"],
                                "gain_model": gain_model.value,
                                "snr_db": cell["snr_db"], "seed": int(seed),
                                "record_index": i, "k_true": int(record.k_true),
                                "L": cfg.L, "M": cfg.M, "B": cfg.B,
                                "method": name})
                    baseline_rows[name].append(row)
                    sample_rows.setdefault(name, row)
                    stream.write(json.dumps(_compact(row), default=_jsonable) + "\n")
                    n_rows += 1
                if do_mh:
                    reference = [r for r in rows if r["method"] == "exact_ml_full_window"]
                    k_global = int(reference[0]["k_est"]) if reference else \
                        int(exact_ml_scan(record.y, record.x, record.seg, gain_model).k)
                    for row in run_multihypothesis_variants(record, k_global, ks):
                        name = row["method"]
                        row.update({"cell": key, "stage": "3a2", "config": cfg.name,
                                    "delay_mode": cell["delay_mode"],
                                    "gain_model": gain_model.value,
                                    "snr_db": cell["snr_db"], "seed": int(seed),
                                    "record_index": i, "k_true": int(record.k_true),
                                    "L": cfg.L, "M": cfg.M, "B": cfg.B,
                                    "k_global_exact_ml": k_global,
                                    "method": name})
                        mh_rows.setdefault(name, []).append(row)
                        sample_rows.setdefault(name, row)
                        stream.write(json.dumps(_compact(row), default=_jsonable) + "\n")
                        n_rows += 1
                total_records += 1

            entry = {
                "cell": key, "config": cfg.name, "delay_mode": cell["delay_mode"],
                "gain_model": gain_model.value, "snr_db": cell["snr_db"],
                "n_records": n_records, "seed_base": seed_base,
                "L": cfg.L, "M": cfg.M, "B": cfg.B,
                "k_true_min": int(min(k_true_list)), "k_true_max": int(max(k_true_list)),
                "k_true_distinct": int(len(set(k_true_list))),
                "cell_elapsed_s": time.perf_counter() - cell_started,
                "baselines": {name: aggregate_rows(rows, boot)
                              for name, rows in baseline_rows.items() if rows},
            }
            if mh_rows:
                entry["multihypothesis"] = {name: aggregate_rows(rows, boot)
                                            for name, rows in mh_rows.items()}
            entry["paired_vs_exact_ml"] = _paired_differences(
                baseline_rows, mh_rows, "exact_ml_full_window", boot)
            cell_results.append(entry)
            done = cell_index + 1
            elapsed = time.perf_counter() - started
            eta = elapsed / done * (len(cells) - done)
            exact = entry["baselines"].get("exact_ml_full_window", {})
            print(f"[stage3a] cell {done}/{len(cells)} {key} "
                  f"{time.perf_counter() - cell_started:.1f}s "
                  f"(elapsed {elapsed / 60:.1f} min, ETA {eta / 60:.1f} min) "
                  f"exact_ml joint={exact.get('joint_success', {}).get('mean')}",
                  flush=True)
            if done % CHECKPOINT_EVERY == 0:
                _write_checkpoint(results_path, cell_results)

    records_sha = _sha256(records_path)
    results = {
        "schema_version": "stage3a-1.0",
        "generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "provenance": {
            **environment_snapshot(seeds=[int(STAGE3A_PROTOCOL["seed_start"])]),
            "git": _git_provenance(),
            "source_files_sha256": {
                name: _sha256(HERE / name) for name in (
                    "stage3a_configs.py", "fast_scan.py", "multihypothesis.py",
                    "stage3a_baselines.py", "stage3a_benchmark.py",
                    "exact_ml.py", "phase_sweep.py", "model.py", "segmentation.py")
            },
        },
        "protocol": {
            **STAGE3A_PROTOCOL,
            "n_records_actual": n_records,
            "candidate_K_actual": list(ks),
            "configs_requested": config_names,
            "snr_db_actual": snrs,
            "gain_models_actual": [g.value for g in gain_models],
            "methods_actual": methods,
            "multihypothesis_configs": mh_config_names,
            "delay_modes_by_config": {k: list(v) for k, v in DELAY_MODES_BY_CONFIG.items()},
            "strategy_c": {"refine_radius": STRATEGY_C_REFINE_RADIUS,
                           "min_separation": STRATEGY_C_MIN_SEPARATION,
                           "n_rounds": STRATEGY_C_ROUNDS,
                           "coarse_mode": mh.CoarseScore.STCI.value},
            "bootstrap_actual": boot,
            "no_hyperparameter_tuning_on_reported_cells": True,
        },
        "configs": {cfg.name: cfg.describe() for cfg in configs},
        "method_catalogue": method_catalogue(sample_rows),
        "complexity_families": ASYMPTOTIC_COMPLEXITY,
        "cells": cell_results,
        "records_file": records_path.name,
        "records_sha256": records_sha,
        "n_record_rows": n_rows,
        "n_records_total": total_records,
        "elapsed_s": time.perf_counter() - started,
    }
    if not args.skip_memory_probe:
        probe_configs = [c for c in (args.probe_configs.split(",") if args.probe_configs
                                     else ["production", "long_pulse"])
                         if c in config_names]
        results["peak_memory"] = measure_peak_memory(probe_configs,
                                                     n_records=int(args.probe_records),
                                                     snr_db=float(args.probe_snr))
    results_path.parent.mkdir(parents=True, exist_ok=True)
    # Compact separators rather than indentation: the full-run file holds every
    # cell x method x metric of section 4.2, and indenting it would roughly
    # double a multi-megabyte artefact that is read by scripts and summarised for
    # humans in STAGE3A_REPORT.md.
    results_path.write_text(json.dumps(_jsonable(results), separators=(",", ":"),
                                       allow_nan=False) + "\n", encoding="utf-8")
    print(f"[stage3a] wrote {results_path} ({results_path.stat().st_size / 1e6:.2f} MB) "
          f"and {records_path} ({records_path.stat().st_size / 1e6:.2f} MB), "
          f"{n_rows} record rows in {results['elapsed_s'] / 60:.1f} min", flush=True)
    # The complete file supersedes the checkpoints; leaving them behind would
    # invite a reader to use a truncated artefact by mistake.
    stale = _checkpoint_path(results_path)
    if stale.is_file():
        stale.unlink()
    return results


def _paired_differences(baseline_rows: dict, mh_rows: dict, reference: str,
                        boot: dict) -> dict:
    """Paired bootstrap difference of each method against exact full-window ML.

    Reuses the production ``paired_bootstrap_difference`` (read-only) so the
    interval convention matches the rest of the repository: the difference is
    ``method - exact_ml`` on the same records.
    """
    from ris_blind_sync.evaluation.metrics import paired_bootstrap_difference
    if reference not in baseline_rows or not baseline_rows[reference]:
        return {}
    ref_rows = baseline_rows[reference]

    def column(rows: Sequence[dict], field: str) -> list[float]:
        return [float(row[field]) for row in rows]

    out: dict = {}
    for name, rows in list(baseline_rows.items()) + list(mh_rows.items()):
        if name == reference or not rows or len(rows) != len(ref_rows):
            continue
        entry = {}
        for field in ("joint_success", "delay_hit", "ser"):
            try:
                raw = paired_bootstrap_difference(
                    column(ref_rows, field), column(rows, field),
                    n_boot=int(boot["n_boot"]), seed=int(boot["seed"]))
            except (KeyError, ValueError):
                continue
            entry[field] = {"mean_difference": _round6(raw["mean_difference"]),
                            "ci_lo": _round6(raw["ci95"][0]),
                            "ci_hi": _round6(raw["ci95"][1]), "n": int(raw["n"])}
        if entry:
            out[name] = entry
    return out


# ----------------------------------------------------------------------
# CLI
# ----------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--configs", default="",
                        help="comma-separated configuration names (default: all)")
    parser.add_argument("--snr", default="",
                        help="comma-separated SNR values in dB (default: protocol)")
    parser.add_argument("--gain-models", default="",
                        help="comma-separated: complex,positive_real (default: both)")
    parser.add_argument("--delay-modes", default="",
                        help="comma-separated: range,uniform (default: per-config table)")
    parser.add_argument("--methods", default="",
                        help="comma-separated baseline subset (default: all six)")
    parser.add_argument("--candidate-k", default="",
                        help="comma-separated K values (default: protocol)")
    parser.add_argument("--mh-configs", default="",
                        help="configurations that also run Stage 3A-2 (default: "
                             + ",".join(MULTIHYPOTHESIS_CONFIGS) + ")")
    parser.add_argument("--n-records", type=int, default=int(STAGE3A_PROTOCOL["n_records"]))
    parser.add_argument("--n-boot", type=int, default=int(STAGE3A_PROTOCOL["bootstrap"]["n_boot"]))
    parser.add_argument("--limit-cells", type=int, default=0)
    parser.add_argument("--skip-multihypothesis", action="store_true")
    parser.add_argument("--skip-memory-probe", action="store_true")
    parser.add_argument("--probe-configs", default="")
    parser.add_argument("--probe-gain-model", default=GainModel.COMPLEX.value,
                        choices=[g.value for g in GainModel])
    parser.add_argument("--probe-phase", default=MEMORY_PROBE_PHASES[0],
                        choices=[*MEMORY_PROBE_PHASES, "interpreter"])
    parser.add_argument("--probe-records", type=int, default=1)
    parser.add_argument("--probe-snr", type=float, default=4.0)
    parser.add_argument("--results", default=str(DEFAULT_RESULTS))
    parser.add_argument("--records", default=str(DEFAULT_RECORDS))
    parser.add_argument("--smoke", action="store_true",
                        help="tiny end-to-end run that writes to *.smoke.* files")
    parser.add_argument("--memory-probe", action="store_true",
                        help="internal: run the peak-memory measurement and exit")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(list(argv) if argv is not None else None)
    if args.memory_probe:
        if args.probe_phase == "interpreter":
            # Nothing has run yet, so this is the interpreter + imports floor
            # that every other phase's peak is measured against.
            peak, source = peak_memory_bytes()
            payload = {"peak": peak, "source": source,
                       "platform": platform.platform(),
                       "python": sys.version.split()[0]}
        else:
            configs = [c.strip() for c in args.probe_configs.split(",") if c.strip()] \
                or ["production"]
            payload = _memory_probe_payload(
                configs[0], GainModel(args.probe_gain_model), args.probe_phase,
                int(args.probe_records), float(args.probe_snr))
        print("MEMORY_PROBE_JSON " + json.dumps(payload), flush=True)
        return 0
    if args.smoke:
        args.configs = args.configs or "production"
        args.snr = args.snr or "0.0,12.0"
        args.gain_models = args.gain_models or "complex,positive_real"
        args.candidate_k = args.candidate_k or "1,4,16"
        args.n_records = min(args.n_records, 2)
        args.n_boot = min(args.n_boot, 200)
        args.results = str(DEFAULT_RESULTS).replace(".json", ".smoke.json")
        args.records = str(DEFAULT_RECORDS).replace(".jsonl.gz", ".smoke.jsonl.gz")
        args.skip_memory_probe = True
    run_stage3a(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
