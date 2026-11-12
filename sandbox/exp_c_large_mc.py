"""sandbox/exp_c_large_mc.py

Experiment C: large-Monte-Carlo validation of the configs discovered in A/A2,
on FRESH seeds disjoint from the 40-seed tuning set, with confidence intervals
and paired comparison against the paper BASE.

Why: A2 picked alpha_tv=6.0 / ls_outer=2 / ls_inner=60 / search_half=8 on only
40 seeds, where neighbouring values jumped by several points (e.g. alpha_tv 5.0
-> 47%, 6.0 -> 55.9%). That is small-sample noise territory. This script re-runs
the candidates on 200 fresh seeds per SNR across -4..6 dB and reports mean +- 95%
CI plus a paired bootstrap difference vs BASE, so we only merge back changes that
survive a properly powered test.

Configs compared (all share dead params expp_inner=60, gate_ratio=0.5, w_coh=0.2):
  BASE        : paper Table I low-SNR preset (n_starts=3, sh=12, tk=8, lo=3, li=40, atv=4)
  FAST_EQUIV  : BASE but n_starts=1 (must be ~identical; validates the 3x speedup)
  SH8_ONLY    : conservative -- only search_half 12->8 and n_starts 3->1
  A2_FINAL    : alpha_tv=6, sh=8, tk=8, n_starts=1, am=3, lo=2, li=60
  A2_FINAL_atv4: A2_FINAL but alpha_tv=4 (isolates the alpha_tv change)
"""
from __future__ import annotations

import json
import sys
import time
from typing import Dict, List, Sequence

import numpy as np

from common import BASE_PRESET, RESULTS, run_sweep, save_json

SNRS = (-4.0, -2.0, 0.0, 2.0, 4.0, 6.0)
N_SAMPLES = 200
SEED_START = 50000  # disjoint from tuning seeds 9999.. and 20000..

_LOG = RESULTS / "exp_c_log.txt"
_fh = open(_LOG, "w", encoding="utf-8")
_o = sys.stdout


class _Tee:
    def write(self, s):
        _o.write(s); _fh.write(s); _fh.flush()
    def flush(self):
        _o.flush(); _fh.flush()


sys.stdout = _Tee()


def _cfg(**ov) -> Dict:
    kw = dict(BASE_PRESET)
    kw.update(ov)
    return kw


CONFIGS: Dict[str, Dict] = {
    "BASE":         _cfg(),  # n_starts=3, sh=12, tk=8, lo=3, li=40, atv=4
    "FAST_EQUIV":   _cfg(n_starts=1),
    "SH8_ONLY":     _cfg(n_starts=1, search_half=8),
    "A2_FINAL":     _cfg(n_starts=1, search_half=8, top_k=8, ls_outer=2, ls_inner=60, alpha_tv=6.0),
    "A2_FINAL_atv4":_cfg(n_starts=1, search_half=8, top_k=8, ls_outer=2, ls_inner=60, alpha_tv=4.0),
}


def ci95(a: np.ndarray) -> float:
    """Half-width of 95% CI via normal approx (n=200 is large enough)."""
    if len(a) < 2:
        return 0.0
    return 1.96 * float(a.std(ddof=1)) / np.sqrt(len(a))


def paired_bootstrap_diff(x: np.ndarray, y: np.ndarray, n_boot: int = 2000,
                          seed: int = 0) -> Dict:
    """Paired bootstrap of mean(x) - mean(y). Returns diff mean and 95% percentile CI."""
    rng = np.random.default_rng(seed)
    d = x - y
    n = len(d)
    idx = rng.integers(0, n, size=(n_boot, n))
    boots = d[idx].mean(axis=1)
    return {
        "diff_mean": float(d.mean()),
        "ci_low": float(np.percentile(boots, 2.5)),
        "ci_high": float(np.percentile(boots, 97.5)),
        "significant": bool(np.percentile(boots, 2.5) > 0 or np.percentile(boots, 97.5) < 0),
    }


def run_config(name: str, kw: Dict) -> Dict:
    """Unused thin wrapper kept for ad-hoc single-config runs."""
    res = run_sweep(kw, snrs=SNRS, n_samples=N_SAMPLES, seed_start=SEED_START,
                    n_workers=0, verbose=True, tag=name)
    return res


def main():
    print("== Experiment C: large-MC validation (200 fresh seeds/SNR, -4..6 dB) ==")
    all_out = {"generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
               "snrs": list(SNRS), "n_samples": N_SAMPLES,
               "seed_start": SEED_START, "configs": {}}

    # We need raw per-record data for paired bootstrap; run_sweep aggregates only.
    # Re-implement a thin parallel runner that keeps records.
    import os
    import multiprocessing as mp
    from common import _worker_run_one, seeds_for

    n_workers = max(1, (os.cpu_count() or 2) - 2)
    raw: Dict[str, List[Dict]] = {}
    for name, kw in CONFIGS.items():
        tasks = [(float(s), int(sd), kw) for s in SNRS for sd in seeds_for(N_SAMPLES, SEED_START)]
        t0 = time.time()
        ctx = mp.get_context("spawn")
        with ctx.Pool(processes=n_workers) as pool:
            recs = pool.map(_worker_run_one, tasks, chunksize=1)
        wall = time.time() - t0
        raw[name] = recs
        per_snr = {}
        print(f"\n### config {name}  (wall {wall:.1f}s)")
        for snr in SNRS:
            sub = [r for r in recs if abs(r["snr"] - snr) < 1e-6]
            m = np.array([r["m_acc"] for r in sub])
            ke = np.array([r["k_err"] for r in sub])
            hit = (ke == 0)
            per_snr[f"{snr:g}"] = {
                "m_acc_mean": float(m.mean()), "m_acc_ci95": ci95(m),
                "win_hit": float(hit.mean()), "win_MAE": float(ke.mean()),
                "m_acc_when_k_ok": float(m[hit].mean()) if hit.any() else 0.0,
            }
            print(f"   {snr:>5}dB  m={m.mean():6.2f}+-{ci95(m):.2f}  hit={hit.mean()*100:5.1f}%"
                  f"  MAE={ke.mean():5.2f}  m@k_ok={per_snr[f'{snr:g}']['m_acc_when_k_ok']:6.2f}")
        all_out["configs"][name] = {"kwargs": kw, "wall_s": wall, "per_snr": per_snr}
        save_json("exp_c_large_mc.json", all_out)

    # ---- paired bootstrap vs BASE, per SNR, on m_acc ----
    print("\n=== Paired bootstrap vs BASE (m_acc difference, 95% CI) ===")
    base_recs = raw["BASE"]
    paired = {}
    for name in CONFIGS:
        if name == "BASE":
            continue
        recs = raw[name]
        # align by (snr, seed)
        base_map = {(r["snr"], r["seed"]): r["m_acc"] for r in base_recs}
        rows = {}
        for snr in SNRS:
            x = np.array([r["m_acc"] for r in recs if abs(r["snr"] - snr) < 1e-6])
            y = np.array([base_map[(snr, r["seed"])] for r in recs if abs(r["snr"] - snr) < 1e-6])
            rows[f"{snr:g}"] = paired_bootstrap_diff(x, y)
        # overall (pooled across SNR)
        x_all = np.array([r["m_acc"] for r in recs])
        y_all = np.array([base_map[(r["snr"], r["seed"])] for r in recs])
        rows["pooled"] = paired_bootstrap_diff(x_all, y_all)
        paired[name] = rows
        print(f"\n  {name}:")
        for k, v in rows.items():
            sig = "YES" if v["significant"] else "no"
            print(f"     {k:>7}dB  Δm={v['diff_mean']:+6.2f}  CI[{v['ci_low']:+6.2f},{v['ci_high']:+6.2f}]  sig={sig}")
    all_out["paired_vs_base"] = paired
    save_json("exp_c_large_mc.json", all_out)

    # ---- runtime comparison ----
    print("\n=== Runtime (wall s for 200x6=1200 records) ===")
    for name in CONFIGS:
        print(f"   {name:<16} {all_out['configs'][name]['wall_s']:.1f}s")

    print("\nDone. Saved -> results/exp_c_large_mc.json")


if __name__ == "__main__":
    main()
