"""sandbox/common.py

Shared utilities for sandbox experiments. Does NOT modify main workspace code.

All experiments here use the low-SNR BASE preset from README_DK_NOTE.md / paper Table I:
    alpha_tv=4.0, am_iter=3, expp_inner=60, gate_ratio=0.5,
    search_half=12, ls_outer=3, ls_inner=40, top_k=8, n_starts=3
which reproduces 40-seed results: -4dB 54.38%, 0dB 87.24%, 6dB 98.18%.

Design notes:
- Deterministic seeds matching paper: seed = 9999 + i, i in [0, num_samples).
- Multiprocessing over samples (numpy solver is single-threaded and CPU-bound).
- Every experiment writes JSON to sandbox/results/ with a stable schema so we
  can compare configs numerically without rerunning.
"""
from __future__ import annotations

import json
import os
import sys
import time
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Callable, Dict, List, Sequence

import numpy as np

# --- path setup: allow importing src/ modules from anywhere ---
ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

RESULTS = Path(__file__).resolve().parent / "results"
RESULTS.mkdir(parents=True, exist_ok=True)

# --- canonical BASE preset (paper Table I low-SNR config) ---
BASE_PRESET: Dict = dict(
    alpha_tv=4.0,
    am_iter=3,
    expp_inner=60,
    gate_ratio=0.5,
    search_half=12,
    ls_outer=3,
    ls_inner=40,
    top_k=8,
    n_starts=3,
)

# --- canonical fast preset (paper Sec. VI 100-sample sweep) ---
FAST_PRESET: Dict = dict(
    alpha_tv=4.0,
    am_iter=3,
    expp_inner=60,
    gate_ratio=0.5,
    search_half=8,
    ls_outer=3,
    ls_inner=40,
    # top_k and n_starts default in solve_joint: 5 and 1
)


def generate_case(snr_db: float, seed: int):
    """One synthetic case using the v2 signal model (matches paper)."""
    from v2_expp_unfolding.config_v2 import V2Config
    from v2_expp_unfolding.signal_model_v2 import generate_synthetic_case
    return generate_synthetic_case(V2Config(snr_db=float(snr_db), seed=int(seed)))


def seeds_for(n: int, start: int = 9999) -> List[int]:
    """Deterministic seed list matching the paper (9999..9999+n-1)."""
    return [start + i for i in range(n)]


def solve_one(y, x, solver_kwargs: Dict) -> Dict:
    """Run solve_joint on a single record. Returns dict with k_est/m_est_hard/score."""
    from solve_window_v3_solver import solve_joint
    return solve_joint(y=y, x=x, **solver_kwargs)


def metrics_from_records(records: Sequence[Dict]) -> Dict:
    """Aggregate per-record dicts {k_err, m_acc} into MAE/hit/m_acc_mean/m_acc@k_ok."""
    k_errs = np.array([r["k_err"] for r in records], dtype=float)
    m_accs = np.array([r["m_acc"] for r in records], dtype=float)
    hit_mask = k_errs == 0
    return {
        "n": int(len(records)),
        "win_MAE": float(k_errs.mean()),
        "win_hit": float(hit_mask.mean()),
        "m_acc_mean": float(m_accs.mean()),
        "m_acc_std": float(m_accs.std(ddof=1)) if len(m_accs) > 1 else 0.0,
        "m_acc_when_k_ok": float(m_accs[hit_mask].mean()) if hit_mask.any() else 0.0,
        "k_err_p50": float(np.percentile(k_errs, 50)),
        "k_err_p90": float(np.percentile(k_errs, 90)),
    }


def _worker_run_one(args):
    """Picklable worker: (snr, seed, solver_kwargs) -> record dict."""
    snr, seed, solver_kwargs = args
    from solve_window_v3_solver import solve_joint
    from solve_window_v3_core import best_phase_acc
    c = generate_case(snr, seed)
    r = solve_joint(y=c["y"], x=c["x"], **solver_kwargs)
    k_true = c["n_delay_true_1based"] - 1
    acc, _ = best_phase_acc(r["m_est_hard"], c["m_true"])
    return {
        "snr": float(snr),
        "seed": int(seed),
        "k_est": int(r["k_est"]),
        "k_true": int(k_true),
        "k_err": int(abs(r["k_est"] - k_true)),
        "m_acc": float(acc),
        "score": float(r["score"]),
    }


def run_sweep(
    solver_kwargs: Dict,
    snrs: Sequence[float],
    n_samples: int = 40,
    seed_start: int = 9999,
    n_workers: int = 0,
    verbose: bool = True,
    tag: str = "",
) -> Dict:
    """Run solver over all (snr, seed) pairs, parallelized over samples.

    n_workers=0 -> use max(1, cpu_count-2).
    Returns {"per_snr": {snr: metrics}, "all_records": [...], "wall_time_s": float}
    """
    if n_workers <= 0:
        n_workers = max(1, (os.cpu_count() or 2) - 2)

    tasks = []
    for snr in snrs:
        for s in seeds_for(n_samples, seed_start):
            tasks.append((float(snr), int(s), solver_kwargs))

    t0 = time.time()
    if n_workers == 1:
        records = [_worker_run_one(t) for t in tasks]
    else:
        # joblib is not in requirements.txt; use multiprocessing directly
        import multiprocessing as mp
        ctx = mp.get_context("spawn")  # spawn is safer on Windows
        with ctx.Pool(processes=n_workers) as pool:
            records = pool.map(_worker_run_one, tasks, chunksize=1)
    wall = time.time() - t0

    per_snr: Dict[str, Dict] = {}
    for snr in snrs:
        sub = [r for r in records if abs(r["snr"] - float(snr)) < 1e-6]
        per_snr[f"{snr:g}"] = metrics_from_records(sub)

    out = {
        "tag": tag,
        "solver_kwargs": solver_kwargs,
        "snrs": list(snrs),
        "n_samples": int(n_samples),
        "seed_start": int(seed_start),
        "n_workers": int(n_workers),
        "wall_time_s": wall,
        "per_snr": per_snr,
    }
    if verbose:
        print(f"[{tag or 'sweep'}] wall={wall:.1f}s  " +
              "  ".join(f"{s}dB m={per_snr[f'{s:g}']['m_acc_mean']:.2f}% "
                        f"hit={per_snr[f'{s:g}']['win_hit']*100:.1f}% "
                        f"MAE={per_snr[f'{s:g}']['win_MAE']:.2f}"
                        for s in snrs))
    return out


def save_json(name: str, obj) -> Path:
    p = RESULTS / name
    p.write_text(json.dumps(obj, indent=2, default=str), encoding="utf-8")
    return p


def load_json(name: str):
    return json.loads((RESULTS / name).read_text(encoding="utf-8"))
