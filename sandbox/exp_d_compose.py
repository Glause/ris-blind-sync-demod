"""sandbox/exp_d_compose.py

Experiment D: composition test -- do the two independently-validated wins stack?

  (1) math config A2_FINAL   (exp_c: pooled +1.78 sig, -2dB +5.16 sig, 0dB +4.17
      sig, and 2x faster via n_starts=1)
  (2) CNN window-correction trained on MIXTURE centers with NO class weights
      (exp_b2 V3: -4dB math 47.5 -> cnn 66.2, pooled 81 -> 90)

exp_b2 evaluated the CNN on top of the BASE math config. If we adopt A2_FINAL the
math k_est distribution shifts (better windows), so to keep train/infer matched we
RETRAIN the mixture CNN on centers produced by A2_FINAL, then run the full pipeline:

      A2_FINAL math alone   vs   A2_FINAL + CNN_D

and print it side-by-side with exp_b2's  BASE math alone vs BASE + V3.

All numbers on 200 held-out seeds x 6 SNRs (-4..6 dB), test seeds 9999..
(disjoint from training seeds 20000..).

Robustness notes (learned from exp_b2/exp_c):
  - no module-level file handles (spawned workers re-import __main__ and would
    truncate them); we only print(flush=True) + save_json incrementally.
  - launch with ABSOLUTE redirect paths (see run note at bottom of README).
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from common import BASE_PRESET, RESULTS, save_json, load_json
import exp_b_cnn_matched as B   # reuse CNN1D, generate_dataset, evaluate_end2end

# A2_FINAL math config validated in exp_c (alpha_tv=6, sh=8, lo=2, li=60, n_starts=1)
A2_KW = dict(BASE_PRESET)
A2_KW.update(alpha_tv=6.0, search_half=8, ls_outer=2, ls_inner=60, n_starts=1)

SNRS_TRAIN = (-4.0, -2.0, 0.0, 2.0)
SNRS_TEST = (-4.0, -2.0, 0.0, 2.0, 4.0, 6.0)
N_TRAIN_PER_SNR = 600
N_TEST = 200
TRAIN_SEED_START = 20000
TEST_SEED_START = 9999
CACHE = RESULTS / "exp_d_mixture_a2_cache.npz"
LOW = (-4.0, -2.0, 0.0)


def get_mixture_data_a2():
    """Mixture dataset whose 'matched' centers come from A2_FINAL (not BASE)."""
    B.SOLVER_KW = A2_KW  # generate_dataset reads this module global for task build
    if CACHE.exists():
        print(f"[cache] loading {CACHE}", flush=True)
        d = np.load(CACHE)
        return d["X"], d["y"]
    X, y, _ = B.generate_dataset("mixture", SNRS_TRAIN, N_TRAIN_PER_SNR,
                                 TRAIN_SEED_START, tag="D-mixture-A2")
    np.savez_compressed(CACHE, X=X, y=y)
    print(f"[cache] saved {CACHE}", flush=True)
    return X, y


def train_no_weights(X, y, tag, epochs=15, seed=0):
    """Identical to exp_b2.train_no_weights (plain CrossEntropy, no class weights)."""
    torch.manual_seed(seed); np.random.seed(seed)
    n = len(y); idx = np.random.permutation(n); n_val = int(n * 0.15)
    va, tr = idx[:n_val], idx[n_val:]
    Xtr = torch.from_numpy(X[tr]); ytr = torch.from_numpy(y[tr])
    Xva = torch.from_numpy(X[va]); yva = torch.from_numpy(y[va])
    dl = DataLoader(TensorDataset(Xtr, ytr), batch_size=64, shuffle=True)
    model = B.CNN1D(); opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    ce = nn.CrossEntropyLoss()
    best, bs = -1.0, None
    for ep in range(epochs):
        model.train(); tot = 0.0
        for Xb, yb in dl:
            opt.zero_grad(); l = ce(model(Xb), yb); l.backward(); opt.step()
            tot += l.item() * len(Xb)
        model.eval()
        with torch.no_grad():
            pred = model(Xva).argmax(1).numpy()
        acc = float((pred == yva.numpy()).mean()); mae = float(np.abs(pred - yva.numpy()).mean())
        print(f"[{tag}] ep{ep+1:02d} loss={tot/len(tr):.4f} val_acc={acc:.3f} val_MAE={mae:.3f}", flush=True)
        if acc > best:
            best, bs = acc, {k: v.clone() for k, v in model.state_dict().items()}
    model.load_state_dict(bs)
    return model, {"best_val_acc": best}


def main():
    print("== Experiment D: composition (A2_FINAL math + retrained mixture CNN) ==", flush=True)
    print(f"A2_KW = {A2_KW}", flush=True)
    t0 = time.time()

    X, y = get_mixture_data_a2()
    print(f"mixture data X={X.shape} class_hist={np.bincount(y, minlength=17).tolist()}", flush=True)

    model, info = train_no_weights(X, y, tag="D-mixture-A2-noweight", epochs=15)
    torch.save(model.state_dict(), RESULTS / "exp_d_cnn_a2_mixture.pth")

    # full pipeline eval with A2 math (evaluate_end2end reports math_* and cnn_* cols)
    B.SOLVER_KW = A2_KW
    ev = B.evaluate_end2end(model, SNRS_TEST, N_TEST, TEST_SEED_START, A2_KW,
                            tag="D-A2+CNN", n_workers=0)

    out = {
        "config": {"A2_KW": A2_KW, "snrs_test": list(SNRS_TEST), "n_test": N_TEST,
                   "test_seed_start": TEST_SEED_START, "train_info": info},
        "per_snr": ev["per_snr"],
        "wall_s": time.time() - t0,
    }

    # load exp_b2 for BASE+V3 comparison (if present)
    v3 = None
    if (RESULTS / "exp_b2_validate.json").exists():
        b2 = load_json("exp_b2_validate.json")
        v3 = b2.get("models", {}).get("V3_mixture_noweight")
        out["compare_base_v3"] = v3
        out["compare_base_math_only"] = b2.get("math_only")
    save_json("exp_d_compose.json", out)

    # ---- side-by-side table ----
    print("\n=== D vs B2: end-to-end cnn m_acc (200 seeds x 6 SNR) ===", flush=True)
    hdr = f"{'SNR':>5} | {'A2 math':>8} {'A2+CNN_D':>9} {'dD':>6}"
    if v3:
        hdr += f" | {'BASEmath':>8} {'BASE+V3':>8} {'dV3':>6}"
    print(hdr, flush=True)
    for snr in SNRS_TEST:
        p = ev["per_snr"][f"{snr:g}"]
        row = (f"{snr:>5} | {p['math_m_acc']:8.2f} {p['cnn_m_acc']:9.2f} "
               f"{p['cnn_m_acc']-p['math_m_acc']:+6.2f}")
        if v3 and f"{snr:g}" in v3:
            q = v3[f"{snr:g}"]
            row += (f" | {q['math_m_acc']:8.2f} {q['cnn_m_acc']:8.2f} "
                    f"{q['cnn_m_acc']-q['math_m_acc']:+6.2f}")
        print(row, flush=True)

    pooled_d = float(np.mean([ev["per_snr"][f"{s:g}"]["cnn_m_acc"] for s in SNRS_TEST]))
    low_d = float(np.mean([ev["per_snr"][f"{s:g}"]["cnn_m_acc"] for s in LOW]))
    print(f"\nA2+CNN_D   pooled(-4..6)={pooled_d:6.2f}  low(-4,-2,0)={low_d:6.2f}  "
          f"-4dB={ev['per_snr']['-4']['cnn_m_acc']:6.2f} hit={ev['per_snr']['-4']['cnn_hit']*100:5.1f}", flush=True)
    if v3:
        pv3 = float(np.mean([v3[f"{s:g}"]["cnn_m_acc"] for s in SNRS_TEST]))
        lv3 = float(np.mean([v3[f"{s:g}"]["cnn_m_acc"] for s in LOW]))
        print(f"BASE+V3    pooled(-4..6)={pv3:6.2f}  low(-4,-2,0)={lv3:6.2f}  "
              f"-4dB={v3['-4']['cnn_m_acc']:6.2f} hit={v3['-4']['cnn_hit']*100:5.1f}", flush=True)
        out["pooled"] = {"A2_CNN_D": pooled_d, "A2_CNN_D_low": low_d,
                         "BASE_V3": pv3, "BASE_V3_low": lv3,
                         "D_minus_V3_pooled": pooled_d - pv3,
                         "D_minus_V3_low": low_d - lv3}
        save_json("exp_d_compose.json", out)

    print(f"\nDone in {time.time()-t0:.1f}s -> results/exp_d_compose.json", flush=True)


if __name__ == "__main__":
    main()
