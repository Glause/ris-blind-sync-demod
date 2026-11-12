"""sandbox/exp_f_paper_numbers.py

Generate ALL manuscript numbers under the MERGED configuration
(A2_FINAL pure-math preset + mixture CNN, checkpoint cnn1d_v2_mixture.pth),
from the same code paths the paper scripts use, into one reproducible JSON.

Fills:
  per_snr_40   -> Table III (math, 6 SNR) and Sec. V-A (CNN, 6 SNR), 40 seeds 9999..
  per_snr_200  -> robustness appendix, 200 seeds 9999.., with paired bootstrap CI
  pooled_*_ci  -> pooled modulation-accuracy 95% CI (math vs CNN)

Table I (the full 6-method baseline comparison + runtime) is produced separately
by src/experiments/compare_baselines.py, which now also runs on A2_FINAL.

Requires checkpoints_dk/cnn1d_v2_mixture.pth (train_cnn1d_v3.py output).
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))  # sandbox/ for common + exp_b
import numpy as np
import torch

import common as C
import exp_b_cnn_matched as B
from solve_window_v3_solver import A2_FINAL_PRESET

SNRS = (-4.0, -2.0, 0.0, 2.0, 4.0, 6.0)
CKPT = C.ROOT / "checkpoints_dk" / "cnn1d_v2_mixture.pth"
N_BOOT = 2000


def boot_ci(vals, seed: int = 0):
    vals = np.asarray(vals, dtype=float)
    rng = np.random.default_rng(seed)
    n = len(vals)
    means = np.empty(N_BOOT)
    for b in range(N_BOOT):
        means[b] = vals[rng.integers(0, n, n)].mean()
    lo, hi = np.percentile(means, [2.5, 97.5])
    return {"mean": float(vals.mean()), "ci_lo": float(lo), "ci_hi": float(hi), "n": int(n)}


def summarize(records, key):
    """Pooled + per-SNR bootstrap CI for one metric key (acc_math / acc_cnn)."""
    pooled = boot_ci([r[key] for r in records])
    per = {}
    for snr in SNRS:
        v = [r[key] for r in records if abs(r["snr"] - snr) < 1e-6]
        per[f"{snr:g}"] = boot_ci(v)
    return {"pooled": pooled, "per_snr": per}


def load_cnn():
    if not CKPT.exists():
        raise FileNotFoundError(f"missing checkpoint: {CKPT} (run train_cnn1d_v3.py first)")
    m = B.CNN1D()
    m.load_state_dict(torch.load(str(CKPT), map_location="cpu", weights_only=True))
    m.eval()
    return m


def main():
    t0 = time.time()
    print("== Experiment F: paper numbers under A2_FINAL + mixture CNN ==", flush=True)
    print(f"preset = {A2_FINAL_PRESET}", flush=True)
    print(f"ckpt   = {CKPT}", flush=True)

    model = load_cnn()
    B.SOLVER_KW = dict(A2_FINAL_PRESET)
    kw = dict(A2_FINAL_PRESET)

    out = {"preset": A2_FINAL_PRESET, "snrs": list(SNRS), "ckpt": str(CKPT)}

    # ---- 40 seeds (9999..10038): Table III + Sec V-A ----
    ev40 = B.evaluate_end2end(model, SNRS, 40, 9999, kw, tag="F-40", n_workers=0)
    out["per_snr_40"] = ev40["per_snr"]
    C.save_json("exp_f_paper_numbers.json", out)

    # ---- 200 seeds (9999..10198): robustness + bootstrap CI ----
    ev200 = B.evaluate_end2end(model, SNRS, 200, 9999, kw, tag="F-200", n_workers=0)
    out["per_snr_200"] = ev200["per_snr"]
    out["records_200"] = ev200["records"]
    out["math_ci"] = summarize(ev200["records"], "acc_math")
    out["cnn_ci"] = summarize(ev200["records"], "acc_cnn")
    C.save_json("exp_f_paper_numbers.json", out)

    # ---- console summary ----
    print("\n=== 40-seed (Table III math / Sec V-A cnn) ===", flush=True)
    print(f"{'SNR':>5} | {'math_m':>7} {'math_hit':>8} | {'cnn_m':>7} {'cnn_hit':>8} {'dm':>6}", flush=True)
    for snr in SNRS:
        p = ev40["per_snr"][f"{snr:g}"]
        print(f"{snr:>5} | {p['math_m_acc']:7.2f} {p['math_hit']*100:7.1f}% | "
              f"{p['cnn_m_acc']:7.2f} {p['cnn_hit']*100:7.1f}% "
              f"{p['cnn_m_acc']-p['math_m_acc']:+6.2f}", flush=True)

    print("\n=== 200-seed pooled m_acc with 95% CI ===", flush=True)
    mc, cc = out["math_ci"]["pooled"], out["cnn_ci"]["pooled"]
    print(f"  math : {mc['mean']:.2f} [{mc['ci_lo']:.2f}, {mc['ci_hi']:.2f}]  n={mc['n']}", flush=True)
    print(f"  cnn  : {cc['mean']:.2f} [{cc['ci_lo']:.2f}, {cc['ci_hi']:.2f}]  n={cc['n']}", flush=True)
    print(f"  gain : {cc['mean']-mc['mean']:+.2f} pts", flush=True)

    out["wall_s"] = time.time() - t0
    C.save_json("exp_f_paper_numbers.json", out)
    print(f"\nDone in {out['wall_s']:.1f}s -> results/exp_f_paper_numbers.json", flush=True)


if __name__ == "__main__":
    main()
