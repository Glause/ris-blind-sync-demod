"""sandbox/exp_g_ablation.py

Regenerate the two ablation tables under the MERGED A2_FINAL preset:

  Table V  (tab:ablation)  : vary (S=n_starts, K=top_k) over {(1,3),(1,8),(3,3),(3,8)}
                             at -4 and 0 dB, 40 seeds, with per-record runtime.
  Table II (tab:heuristics): vary the transferred Matlab heuristics
                             {none, burn-in, xcorr-refine, burn-in+xcorr}
                             at -4, 0, 6 dB, 40 seeds.

Both hold every other A2_FINAL knob fixed (alpha_tv=6, search_half=8,
ls_outer=2, ls_inner=60, w_coh=0). Single process so the per-record runtime is
not distorted by pool contention. Writes results/exp_g_ablation.json.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np

import common as C
from solve_window_v3_solver import solve_joint, A2_FINAL_PRESET
from solve_window_v3_core import best_phase_acc

N = 40
SEED0 = 9999


def eval_config(kw, snrs, n=N, seed0=SEED0):
    rows = {}
    for snr in snrs:
        errs, accs, times = [], [], []
        for i in range(n):
            c = C.generate_case(snr, seed0 + i)
            y, x, mt = c["y"], c["x"], c["m_true"]
            kt = c["n_delay_true_1based"] - 1
            t0 = time.perf_counter()
            r = solve_joint(y=y, x=x, **kw)
            times.append(time.perf_counter() - t0)
            errs.append(abs(r["k_est"] - kt))
            accs.append(best_phase_acc(r["m_est_hard"], mt)[0])
        e = np.array(errs)
        rows[f"{snr:g}"] = {
            "MAE": float(e.mean()),
            "hit": float((e == 0).mean()) * 100.0,
            "m_acc": float(np.mean(accs)),
            "time_ms": float(1000.0 * np.mean(times)),
        }
        print(f"    {snr:>4}dB  MAE={rows[f'{snr:g}']['MAE']:.3f} "
              f"hit={rows[f'{snr:g}']['hit']:.1f}% m={rows[f'{snr:g}']['m_acc']:.2f}% "
              f"time={rows[f'{snr:g}']['time_ms']:.1f}ms", flush=True)
    return rows


def main():
    out = {"preset": A2_FINAL_PRESET, "n": N, "seed0": SEED0}

    # ---- Table V: (S,K) ablation ----
    print("== Table V: (S,K) ablation under A2_FINAL ==", flush=True)
    tableV = {}
    for S in (1, 3):
        for K in (3, 8):
            kw = dict(A2_FINAL_PRESET)
            kw["n_starts"] = S
            kw["top_k"] = K
            print(f"  (S={S},K={K}):", flush=True)
            tableV[f"S{S}_K{K}"] = eval_config(kw, (-4.0, 0.0))
    out["tableV"] = tableV
    C.save_json("exp_g_ablation.json", out)

    # ---- Table II: transferred heuristics ----
    print("\n== Table II: burn-in / xcorr heuristics under A2_FINAL ==", flush=True)
    tableII = {}
    variants = {
        "current":   dict(burnin=0, xcorr_refine=False),
        "burnin":    dict(burnin=2, xcorr_refine=False),
        "xcorr":     dict(burnin=0, xcorr_refine=True),
        "burnin_xc": dict(burnin=2, xcorr_refine=True),
    }
    for name, extra in variants.items():
        kw = dict(A2_FINAL_PRESET)
        kw.update(extra)
        print(f"  {name} {extra}:", flush=True)
        tableII[name] = eval_config(kw, (-4.0, 0.0, 6.0))
    out["tableII"] = tableII
    C.save_json("exp_g_ablation.json", out)

    print("\nDone -> results/exp_g_ablation.json", flush=True)


if __name__ == "__main__":
    main()
