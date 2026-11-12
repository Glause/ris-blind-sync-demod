"""sandbox/exp_b_cnn_matched.py

Experiment B: fix the CNN window-correction head's train/infer distribution
mismatch identified in README_DK_NOTE.md.

The existing checkpoints_dk/cnn1d_v1.pth is trained on data centered at
`k_raw = EXPP-1D(single-STCI-peak, n_iter=30)`, but at inference time
(test_cnn_e2e.py) it is applied centered at `k_est` returned by the full
`solve_joint` (multi-start + AM + candidate sweep). These distributions differ,
which caps the end-to-end gain.

This script trains three variants with the SAME architecture and evaluates all
three on the SAME end-to-end pipeline:

  V0 "reproduce": center = fast k_raw (mimics train_cnn1d_v3.py)
  V1 "matched"  : center = final k_est from solve_joint(BASE_PRESET)
  V2 "mixture"  : 50% fast + 50% matched, labeled relative to own center

Evaluation: 60 held-out records per SNR at -4dB / 0dB, using seeds disjoint
from the training seeds. Metric: end-to-end window MAE / hit / m accuracy
before and after CNN correction.

Costs (16-core CPU): data gen ~5 min, training ~3 min per variant, eval ~1 min.
"""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

from common import BASE_PRESET, RESULTS, generate_case, seeds_for

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

# Paper-matched solver config for the math stage. exp_a proved n_starts=1 gives
# IDENTICAL output to n_starts=3 (exact match on all 40 seeds), so we use
# n_starts=1 for a ~3x speedup without changing any result. search_half=12 and
# top_k=8 are kept to match test_cnn_e2e.py / paper Table I exactly.
SOLVER_KW = dict(BASE_PRESET)
SOLVER_KW["n_starts"] = 1

# ---- CNN architecture: identical to src/experiments/train_cnn1d_v3.py ----
CTX = 160


class CNN1D(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(2, 32, 9, padding=4), nn.ReLU(), nn.MaxPool1d(2),
            nn.Conv1d(32, 64, 7, padding=3), nn.ReLU(), nn.MaxPool1d(2),
            nn.Conv1d(64, 128, 5, padding=2), nn.ReLU(), nn.AdaptiveMaxPool1d(16),
        )
        self.fc = nn.Sequential(
            nn.Linear(128 * 16, 128), nn.ReLU(), nn.Dropout(0.2),
            nn.Linear(128, 17),
        )

    def forward(self, x):
        return self.fc(self.conv(x).flatten(1))


# ---------------------------------------------------------------------------
# Feature extraction (identical to test_cnn_e2e.py, kept local to avoid imports)
# ---------------------------------------------------------------------------

def build_feature(y: np.ndarray, x: np.ndarray, k_center: int) -> np.ndarray:
    """Dechirp y with x placed at k_center; take +-CTX taps around window center.

    Exactly matches cnn_correct() in src/experiments/test_cnn_e2e.py so the
    feature distribution seen at inference is reproduced at training time.
    """
    L = len(y) - len(x) + 1
    M = len(x)
    pad = np.concatenate([
        np.zeros(k_center),
        x,
        np.zeros(max(0, L - 1 - k_center)),
    ])[:len(y)]
    z = y * np.conj(pad)
    c0 = k_center + M // 2
    seg = np.zeros(2 * CTX + 1, dtype=np.complex128)
    lo, hi = max(0, c0 - CTX), min(len(y), c0 + CTX + 1)
    s0 = lo - (c0 - CTX)
    seg[s0:s0 + (hi - lo)] = z[lo:hi]
    feat = np.stack([seg.real, seg.imag]).astype(np.float32)
    feat = (feat - feat.mean()) / (feat.std() + 1e-12)
    return feat


# ---------------------------------------------------------------------------
# Data generation (parallel over samples)
# ---------------------------------------------------------------------------

def _gen_worker(args):
    """Returns list of (feat, label, snr, seed, k_center, k_true, source)."""
    snr, seed, mode, solver_kwargs = args
    from solve_window_v3_solver import solve_joint
    from solve_window_v3_core import (
        build_sliding_matrix, stci_coarse, expp_1d, m_sign_init,
    )
    c = generate_case(snr, seed)
    y, x = c["y"], c["x"]
    k_true = c["n_delay_true_1based"] - 1
    M = len(x)

    centers: List[Tuple[int, str]] = []
    if mode in ("fast", "mixture"):
        Y = build_sliding_matrix(y, M)
        k_init = stci_coarse(Y, x)
        m_cur = m_sign_init(Y[:, k_init], x)
        _, k_raw = expp_1d(Y, x, m_cur, k_init, max(1, int(M * 0.5)), n_iter=30)
        centers.append((int(k_raw), "fast"))
    if mode in ("matched", "mixture"):
        r = solve_joint(y=y, x=x, **solver_kwargs)
        centers.append((int(r["k_est"]), "matched"))

    out = []
    for k_center, src in centers:
        dk = int(np.clip(k_true - k_center, -8, 8))
        feat = build_feature(y, x, k_center)
        out.append((feat, dk + 8, float(snr), int(seed), int(k_center),
                    int(k_true), src))
    return out


def generate_dataset(mode: str, snrs: Tuple[float, ...], n_per_snr: int,
                     seed_start: int, n_workers: int = 0,
                     tag: str = "") -> Tuple[np.ndarray, np.ndarray, List[Dict]]:
    """Parallel dataset generation. Returns (X [N,2,2*CTX+1], y [N], meta)."""
    if n_workers <= 0:
        n_workers = max(1, (os.cpu_count() or 2) - 2)

    tasks = []
    for snr in snrs:
        for s in seeds_for(n_per_snr, seed_start):
            tasks.append((float(snr), int(s), mode, SOLVER_KW))

    print(f"[{tag}] generating {len(tasks)} records, mode={mode}, workers={n_workers}...")
    t0 = time.time()
    if n_workers == 1:
        results = [_gen_worker(t) for t in tasks]
    else:
        import multiprocessing as mp
        ctx = mp.get_context("spawn")
        with ctx.Pool(processes=n_workers) as pool:
            results = pool.map(_gen_worker, tasks, chunksize=1)
    flat = [r for sublist in results for r in sublist]
    X = np.stack([r[0] for r in flat]).astype(np.float32)
    y = np.array([r[1] for r in flat], dtype=np.int64)
    meta = [{"snr": r[2], "seed": r[3], "k_center": r[4], "k_true": r[5], "src": r[6]}
            for r in flat]
    print(f"[{tag}] done in {time.time()-t0:.1f}s -> X={X.shape}, y={y.shape}, "
          f"class_hist={np.bincount(y, minlength=17).tolist()}")
    return X, y, meta


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

def train_model(X: np.ndarray, y: np.ndarray, tag: str,
                val_frac: float = 0.15, epochs: int = 15,
                batch_size: int = 64, lr: float = 1e-3,
                seed: int = 0) -> Tuple[CNN1D, Dict]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    n = len(y)
    idx = np.random.permutation(n)
    n_val = int(n * val_frac)
    va_idx, tr_idx = idx[:n_val], idx[n_val:]

    X_tr = torch.from_numpy(X[tr_idx]); y_tr = torch.from_numpy(y[tr_idx])
    X_va = torch.from_numpy(X[va_idx]); y_va = torch.from_numpy(y[va_idx])

    # class-balanced weights (helps when hit rate is high and Δk=0 dominates)
    counts = np.bincount(y[tr_idx], minlength=17).astype(np.float32)
    weights = 1.0 / np.maximum(counts, 1.0)
    weights = weights / weights.sum() * 17.0
    class_w = torch.from_numpy(weights.astype(np.float32))

    tr_loader = DataLoader(TensorDataset(X_tr, y_tr), batch_size=batch_size,
                           shuffle=True, drop_last=False)

    model = CNN1D()
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    ce = nn.CrossEntropyLoss(weight=class_w)

    hist = []
    best_val = -1.0
    best_state = None
    for ep in range(epochs):
        model.train()
        tot = 0.0
        for Xb, yb in tr_loader:
            opt.zero_grad()
            loss = ce(model(Xb), yb)
            loss.backward()
            opt.step()
            tot += loss.item() * len(Xb)
        model.eval()
        with torch.no_grad():
            pred = model(X_va).argmax(1).numpy()
        target = y_va.numpy()
        acc = float((pred == target).mean())
        mae = float(np.abs(pred - target).mean())
        hist.append({"epoch": ep + 1, "train_loss": tot / len(tr_idx),
                     "val_acc": acc, "val_MAE": mae})
        print(f"[{tag}] ep{ep+1:02d} loss={tot/len(tr_idx):.4f} "
              f"val_acc={acc:.3f} val_MAE={mae:.3f}", flush=True)
        if acc > best_val:
            best_val = acc
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
    if best_state is not None:
        model.load_state_dict(best_state)
    return model, {"history": hist, "best_val_acc": best_val,
                   "n_train": len(tr_idx), "n_val": n_val,
                   "class_weights": weights.tolist()}


# ---------------------------------------------------------------------------
# End-to-end evaluation: math solver + CNN correction
# ---------------------------------------------------------------------------

def _e2e_worker(args):
    """Solve one record, apply CNN, re-run LS at corrected k. Returns metrics row."""
    snr, seed, solver_kwargs, state_dict_bytes = args
    from solve_window_v3_solver import solve_joint
    from solve_window_v3_core import (
        ls_expp_i, m_sign_init, hard_quantize, best_phase_acc,
    )
    import io
    c = generate_case(snr, seed)
    y, x, m_true = c["y"], c["x"], c["m_true"]
    k_true = c["n_delay_true_1based"] - 1
    L = len(y) - len(x) + 1

    r = solve_joint(y=y, x=x, **solver_kwargs)
    k_math = int(r["k_est"])
    m_math = hard_quantize(r["m_est_cont"])
    acc_math, _ = best_phase_acc(m_math, m_true)

    # CNN correction
    model = CNN1D()
    model.load_state_dict(torch.load(io.BytesIO(state_dict_bytes),
                                     map_location="cpu", weights_only=True))
    model.eval()
    feat = build_feature(y, x, k_math)
    with torch.no_grad():
        dk = int(model(torch.from_numpy(feat[None])).argmax(1).item()) - 8
    k_cnn = int(np.clip(k_math + dk, 0, L - 1))
    y_win = y[k_cnn:k_cnn + len(x)]
    m_cnn_cont, _ = ls_expp_i(y_win, x, m_sign_init(y_win, x),
                              alpha_tv=solver_kwargs["alpha_tv"],
                              outer_iter=solver_kwargs["ls_outer"],
                              inner_iter=solver_kwargs["ls_inner"])
    acc_cnn, _ = best_phase_acc(hard_quantize(m_cnn_cont), m_true)

    return {
        "snr": float(snr), "seed": int(seed),
        "k_true": k_true, "k_math": k_math, "k_cnn": k_cnn,
        "err_math": abs(k_math - k_true), "err_cnn": abs(k_cnn - k_true),
        "acc_math": float(acc_math), "acc_cnn": float(acc_cnn),
    }


def evaluate_end2end(model: CNN1D, snrs: Tuple[float, ...], n_test: int,
                     seed_start: int, solver_kwargs: Dict,
                     tag: str = "", n_workers: int = 0) -> Dict:
    if n_workers <= 0:
        n_workers = max(1, (os.cpu_count() or 2) - 2)
    import io
    buf = io.BytesIO()
    torch.save(model.state_dict(), buf)
    sd_bytes = buf.getvalue()

    tasks = []
    for snr in snrs:
        for s in seeds_for(n_test, seed_start):
            tasks.append((float(snr), int(s), solver_kwargs, sd_bytes))

    t0 = time.time()
    if n_workers == 1:
        records = [_e2e_worker(t) for t in tasks]
    else:
        import multiprocessing as mp
        ctx = mp.get_context("spawn")
        with ctx.Pool(processes=n_workers) as pool:
            records = pool.map(_e2e_worker, tasks, chunksize=1)
    wall = time.time() - t0

    per_snr: Dict[str, Dict] = {}
    for snr in snrs:
        sub = [r for r in records if abs(r["snr"] - float(snr)) < 1e-6]
        em = np.array([r["err_math"] for r in sub])
        ec = np.array([r["err_cnn"] for r in sub])
        am = np.array([r["acc_math"] for r in sub])
        ac = np.array([r["acc_cnn"] for r in sub])
        per_snr[f"{snr:g}"] = {
            "n": len(sub),
            "math_MAE": float(em.mean()), "math_hit": float((em == 0).mean()),
            "math_m_acc": float(am.mean()),
            "math_m_acc_at_k_ok": float(am[em == 0].mean()) if (em == 0).any() else 0.0,
            "cnn_MAE": float(ec.mean()), "cnn_hit": float((ec == 0).mean()),
            "cnn_m_acc": float(ac.mean()),
            "cnn_m_acc_at_k_ok": float(ac[ec == 0].mean()) if (ec == 0).any() else 0.0,
        }
    print(f"[{tag}] e2e wall={wall:.1f}s")
    for snr in snrs:
        p = per_snr[f"{snr:g}"]
        print(f"    {snr:>5}dB  math: MAE={p['math_MAE']:.2f} hit={p['math_hit']*100:5.1f}% m={p['math_m_acc']:5.2f}%"
              f"   cnn: MAE={p['cnn_MAE']:.2f} hit={p['cnn_hit']*100:5.1f}% m={p['cnn_m_acc']:5.2f}%"
              f"   Δm={p['cnn_m_acc']-p['math_m_acc']:+5.2f}")
    return {"per_snr": per_snr, "records": records, "wall_s": wall, "tag": tag}


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    import json
    from common import save_json

    SNRS_TRAIN = (-4.0, -2.0, 0.0, 2.0)
    SNRS_TEST = (-4.0, 0.0)
    N_TRAIN_PER_SNR = 600     # -> 2400 records for "fast"/"matched", 4800 for "mixture"
    N_TEST = 60               # per SNR; seeds disjoint from training
    TRAIN_SEED_START = 20000  # different from paper's 9999 to avoid leakage
    TEST_SEED_START = 9999    # matches paper for direct comparability

    print("== Experiment B: CNN window-correction head, matched distribution ==")
    print(f"solver preset (math stage): {SOLVER_KW}")
    print(f"train seeds {TRAIN_SEED_START}.., test seeds {TEST_SEED_START}.. (paper-matched)")

    all_results = {"config": {
        "solver_kw": SOLVER_KW, "snrs_train": SNRS_TRAIN, "snrs_test": SNRS_TEST,
        "n_train_per_snr": N_TRAIN_PER_SNR, "n_test": N_TEST,
        "train_seed_start": TRAIN_SEED_START, "test_seed_start": TEST_SEED_START,
        "ctx": CTX,
    }, "variants": {}}

    # ---- also evaluate the pre-existing cnn1d_v1.pth for reference ----
    ref_ckpt = Path(__file__).resolve().parents[1] / "checkpoints_dk" / "cnn1d_v1.pth"
    if ref_ckpt.exists():
        print(f"\n[reference] loading existing {ref_ckpt}")
        ref_model = CNN1D()
        ref_model.load_state_dict(torch.load(ref_ckpt, map_location="cpu", weights_only=True))
        ref_eval = evaluate_end2end(ref_model, SNRS_TEST, N_TEST, TEST_SEED_START,
                          SOLVER_KW, tag="reference_cnn1d_v1")
        all_results["variants"]["reference_cnn1d_v1"] = {
            "note": "existing checkpoint trained on fast k_raw (mismatched)",
            "eval": ref_eval["per_snr"],
        }
        # save ref eval details
        save_json("exp_b_ref_eval.json", ref_eval["per_snr"])
    else:
        print(f"[reference] {ref_ckpt} not found, skipping")

    # ---- V0: reproduce "fast" training (mismatched baseline) ----
    print("\n=== V0: reproduce fast-k_raw training ===")
    X0, y0, meta0 = generate_dataset("fast", SNRS_TRAIN, N_TRAIN_PER_SNR,
                                     TRAIN_SEED_START, tag="V0-fast")
    m0, info0 = train_model(X0, y0, tag="V0-fast", epochs=15)
    torch.save(m0.state_dict(), RESULTS / "exp_b_cnn_v0_fast.pth")
    e0 = evaluate_end2end(m0, SNRS_TEST, N_TEST, TEST_SEED_START,
                          SOLVER_KW, tag="V0-fast")
    all_results["variants"]["V0_fast_k_raw"] = {
        "train_info": info0, "eval": e0["per_snr"],
        "class_hist": np.bincount(y0, minlength=17).tolist(),
    }

    # ---- V1: matched training (fix) ----
    print("\n=== V1: matched k_est training ===")
    X1, y1, meta1 = generate_dataset("matched", SNRS_TRAIN, N_TRAIN_PER_SNR,
                                     TRAIN_SEED_START, tag="V1-matched")
    m1, info1 = train_model(X1, y1, tag="V1-matched", epochs=15)
    torch.save(m1.state_dict(), RESULTS / "exp_b_cnn_v1_matched.pth")
    e1 = evaluate_end2end(m1, SNRS_TEST, N_TEST, TEST_SEED_START,
                          SOLVER_KW, tag="V1-matched")
    all_results["variants"]["V1_matched_k_est"] = {
        "train_info": info1, "eval": e1["per_snr"],
        "class_hist": np.bincount(y1, minlength=17).tolist(),
    }

    # ---- V2: mixture training (robustness) ----
    print("\n=== V2: mixture (fast + matched) training ===")
    X2, y2, meta2 = generate_dataset("mixture", SNRS_TRAIN, N_TRAIN_PER_SNR,
                                     TRAIN_SEED_START, tag="V2-mixture")
    m2, info2 = train_model(X2, y2, tag="V2-mixture", epochs=15)
    torch.save(m2.state_dict(), RESULTS / "exp_b_cnn_v2_mixture.pth")
    e2 = evaluate_end2end(m2, SNRS_TEST, N_TEST, TEST_SEED_START,
                          SOLVER_KW, tag="V2-mixture")
    all_results["variants"]["V2_mixture"] = {
        "train_info": info2, "eval": e2["per_snr"],
        "class_hist": np.bincount(y2, minlength=17).tolist(),
    }

    save_json("exp_b_cnn_matched.json", all_results)

    # ---- final ranking ----
    print("\n=== SUMMARY: end-to-end m accuracy after CNN correction ===")
    print(f"{'variant':<26} {'-4dB m%':>9} {'-4dB hit%':>10} {'0dB m%':>9} {'0dB hit%':>10} {'joint':>7}")
    for name, v in all_results["variants"].items():
        ev = v["eval"]
        m4 = ev["-4"]["cnn_m_acc"]; h4 = ev["-4"]["cnn_hit"] * 100
        m0_ = ev["0"]["cnn_m_acc"]; h0_ = ev["0"]["cnn_hit"] * 100
        joint = 0.5 * (m4 + m0_)
        print(f"{name:<26} {m4:>9.2f} {h4:>10.1f} {m0_:>9.2f} {h0_:>10.1f} {joint:>7.2f}")

    # math-only baseline for reference
    ev0 = all_results["variants"]["V0_fast_k_raw"]["eval"]
    print(f"{'math-only (no CNN)':<26} "
          f"{ev0['-4']['math_m_acc']:>9.2f} {ev0['-4']['math_hit']*100:>10.1f} "
          f"{ev0['0']['math_m_acc']:>9.2f} {ev0['0']['math_hit']*100:>10.1f} "
          f"{0.5*(ev0['-4']['math_m_acc']+ev0['0']['math_m_acc']):>7.2f}")


if __name__ == "__main__":
    main()
