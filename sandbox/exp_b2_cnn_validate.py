"""sandbox/exp_b2_cnn_validate.py

Experiment B2: rigorously validate the mixture-CNN finding from exp_b.

exp_b showed mixture training (fast k_raw + matched k_est centers) gives a huge
-4dB gain (m 51.6->67.0, +15.4). But that was on only 60 test seeds at 2 SNRs,
and all exp_b variants used class-balanced weights. This script:

  1. Regenerates the mixture dataset (cached to npz) and trains a NO-WEIGHTS
     variant (V3) to isolate whether class weighting helps or hurts.
  2. Evaluates all candidate CNNs on a LARGE held-out test set
     (200 seeds x 6 SNRs: -4,-2,0,2,4,6 dB) with confidence intervals:
        - math-only (no CNN)
        - reference cnn1d_v1.pth (fast, no weights, original script)
        - V1 matched+weights   (from exp_b)
        - V2 mixture+weights   (from exp_b)  <- expected winner
        - V3 mixture+no-weights (new)
  3. Reports per-SNR m_acc / hit / MAE with 95% CI and the paired gain vs math.

Test seeds 9999.. (paper-matched) are disjoint from training seeds 20000...
"""
from __future__ import annotations

import io
import os
import sys
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch

from common import BASE_PRESET, RESULTS, generate_case, seeds_for, save_json
import exp_b_cnn_matched as B   # reuse CNN1D, build_feature, generate_dataset, SOLVER_KW

_LOG = RESULTS / "exp_b2_log.txt"
_fh = open(_LOG, "w", encoding="utf-8")
_o = sys.stdout


class _Tee:
    def write(self, s):
        _o.write(s); _fh.write(s); _fh.flush()
    def flush(self):
        _o.flush(); _fh.flush()


sys.stdout = _Tee()

SNRS_TRAIN = (-4.0, -2.0, 0.0, 2.0)
SNRS_TEST = (-4.0, -2.0, 0.0, 2.0, 4.0, 6.0)
N_TRAIN_PER_SNR = 600
N_TEST = 200
TRAIN_SEED_START = 20000
TEST_SEED_START = 9999
CACHE = RESULTS / "exp_b2_mixture_cache.npz"


def ci95(a: np.ndarray) -> float:
    return 1.96 * float(a.std(ddof=1)) / np.sqrt(len(a)) if len(a) > 1 else 0.0


def get_mixture_data() -> (np.ndarray, np.ndarray):
    if CACHE.exists():
        print(f"[cache] loading {CACHE}")
        d = np.load(CACHE)
        return d["X"], d["y"]
    X, y, _ = B.generate_dataset("mixture", SNRS_TRAIN, N_TRAIN_PER_SNR,
                                 TRAIN_SEED_START, tag="B2-mixture")
    np.savez_compressed(CACHE, X=X, y=y)
    print(f"[cache] saved {CACHE}")
    return X, y


def train_no_weights(X, y, tag, epochs=15, seed=0):
    """Same as B.train_model but WITHOUT class-balanced weights."""
    import torch.nn as nn
    from torch.utils.data import DataLoader, TensorDataset
    torch.manual_seed(seed); np.random.seed(seed)
    n = len(y); idx = np.random.permutation(n); n_val = int(n * 0.15)
    va_idx, tr_idx = idx[:n_val], idx[n_val:]
    X_tr = torch.from_numpy(X[tr_idx]); y_tr = torch.from_numpy(y[tr_idx])
    X_va = torch.from_numpy(X[va_idx]); y_va = torch.from_numpy(y[va_idx])
    tr = DataLoader(TensorDataset(X_tr, y_tr), batch_size=64, shuffle=True)
    model = B.CNN1D()
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    ce = nn.CrossEntropyLoss()  # NO weights
    best_acc, best_state = -1.0, None
    for ep in range(epochs):
        model.train(); tot = 0.0
        for Xb, yb in tr:
            opt.zero_grad(); loss = ce(model(Xb), yb); loss.backward(); opt.step()
            tot += loss.item() * len(Xb)
        model.eval()
        with torch.no_grad():
            pred = model(X_va).argmax(1).numpy()
        acc = float((pred == y_va.numpy()).mean())
        mae = float(np.abs(pred - y_va.numpy()).mean())
        print(f"[{tag}] ep{ep+1:02d} loss={tot/len(tr_idx):.4f} val_acc={acc:.3f} val_MAE={mae:.3f}", flush=True)
        if acc > best_acc:
            best_acc, best_state = acc, {k: v.clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    return model, {"best_val_acc": best_acc}


def large_eval(model, tag) -> Dict:
    """Evaluate one CNN end-to-end on 200 seeds x 6 SNRs."""
    return B.evaluate_end2end(model, SNRS_TEST, N_TEST, TEST_SEED_START,
                              B.SOLVER_KW, tag=tag, n_workers=0)


def summarize(ev: Dict) -> Dict:
    out = {}
    for snr in SNRS_TEST:
        p = ev["per_snr"][f"{snr:g}"]
        out[f"{snr:g}"] = p
    return out


def main():
    print("== Experiment B2: validate mixture CNN on large held-out set ==")
    t_start = time.time()

    # ---- 1) train V3 (mixture, no weights) ----
    X, y = get_mixture_data()
    print(f"\nmixture data: X={X.shape} class_hist={np.bincount(y, minlength=17).tolist()}")
    print("\n=== V3: mixture, NO class weights ===")
    m3, info3 = train_no_weights(X, y, tag="V3-mixture-noweight", epochs=15)
    torch.save(m3.state_dict(), RESULTS / "exp_b2_cnn_v3_mixture_noweight.pth")

    # ---- 2) load other models ----
    models: Dict[str, B.CNN1D] = {}

    ref = Path(__file__).resolve().parents[1] / "checkpoints_dk" / "cnn1d_v1.pth"
    if ref.exists():
        rm = B.CNN1D(); rm.load_state_dict(torch.load(ref, map_location="cpu", weights_only=True))
        models["reference_cnn1d_v1"] = rm

    for name, fn in [("V1_matched_weight", "exp_b_cnn_v1_matched.pth"),
                     ("V2_mixture_weight", "exp_b_cnn_v2_mixture.pth")]:
        p = RESULTS / fn
        if p.exists():
            mm = B.CNN1D(); mm.load_state_dict(torch.load(p, map_location="cpu", weights_only=True))
            models[name] = mm
        else:
            print(f"[warn] {p} not found, skipping {name}")
    models["V3_mixture_noweight"] = m3

    # ---- 3) large evaluation of each ----
    all_res = {"config": {
        "snrs_test": list(SNRS_TEST), "n_test": N_TEST, "test_seed_start": TEST_SEED_START,
        "solver_kw": B.SOLVER_KW, "n_train_per_snr": N_TRAIN_PER_SNR,
    }, "models": {}}

    # math-only baseline (evaluate once with a dummy that returns dk=0 is not possible;
    # instead evaluate_end2end already reports math_* columns, so we get math-only from any model)
    for name, model in models.items():
        print(f"\n### large eval: {name} ###")
        ev = large_eval(model, name)
        rows = summarize(ev)
        all_res["models"][name] = rows
        save_json("exp_b2_validate.json", all_res)
        # print compact table
        print(f"   {'SNR':>5} | {'math m%':>8} {'cnn m%':>8} {'Δm':>6} | "
              f"{'math hit':>8} {'cnn hit':>8} | {'math MAE':>8} {'cnn MAE':>8}")
        for snr in SNRS_TEST:
            p = rows[f"{snr:g}"]
            print(f"   {snr:>5} | {p['math_m_acc']:8.2f} {p['cnn_m_acc']:8.2f} "
                  f"{p['cnn_m_acc']-p['math_m_acc']:+6.2f} | "
                  f"{p['math_hit']*100:8.1f} {p['cnn_hit']*100:8.1f} | "
                  f"{p['math_MAE']:8.2f} {p['cnn_MAE']:8.2f}")

    # ---- 4) final ranking by pooled cnn m_acc across test SNRs ----
    print("\n=== B2 SUMMARY (mean cnn m_acc over -4..6 dB, 200 seeds each) ===")
    ranking = []
    for name, rows in all_res["models"].items():
        pooled_cnn = np.mean([rows[f"{s:g}"]["cnn_m_acc"] for s in SNRS_TEST])
        pooled_low = np.mean([rows[f"{s:g}"]["cnn_m_acc"] for s in (-4.0, -2.0, 0.0)])
        ranking.append((name, pooled_cnn, pooled_low,
                        rows["-4"]["cnn_m_acc"], rows["-4"]["cnn_hit"] * 100))
    # math-only reference (from any model's math columns; identical across models)
    any_rows = next(iter(all_res["models"].values()))
    math_pooled = np.mean([any_rows[f"{s:g}"]["math_m_acc"] for s in SNRS_TEST])
    math_low = np.mean([any_rows[f"{s:g}"]["math_m_acc"] for s in (-4.0, -2.0, 0.0)])
    print(f"   {'math-only':<24} pooled={math_pooled:6.2f} low(-4,-2,0)={math_low:6.2f} "
          f"-4dB m={any_rows['-4']['math_m_acc']:6.2f} hit={any_rows['-4']['math_hit']*100:5.1f}")
    for name, pc, pl, m4, h4 in sorted(ranking, key=lambda r: -r[2]):
        print(f"   {name:<24} pooled={pc:6.2f} low(-4,-2,0)={pl:6.2f} -4dB m={m4:6.2f} hit={h4:5.1f}")

    all_res["ranking"] = [{"name": n, "pooled_cnn": pc, "pooled_low": pl,
                           "m4": m4, "hit4": h4} for n, pc, pl, m4, h4 in ranking]
    all_res["math_only"] = {"pooled": math_pooled, "pooled_low": math_low,
                            "m4": any_rows["-4"]["math_m_acc"],
                            "hit4": any_rows["-4"]["math_hit"] * 100}
    all_res["total_wall_s"] = time.time() - t_start
    save_json("exp_b2_validate.json", all_res)
    print(f"\nDone in {all_res['total_wall_s']:.1f}s -> results/exp_b2_validate.json")


if __name__ == "__main__":
    main()
