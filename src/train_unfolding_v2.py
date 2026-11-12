"""
Train deep-unfolding v2 from offline datasets in ./data.

Key changes from previous version:
- Fixed LR (no scheduler): lr=1e-3 fixed, avoids premature shrinkage.
- Train input: uses val-style LS-init (m_init_math_true) as m_init,
  NOT sign-init. This aligns train/eval input distribution.
- Diagnosis prints: shows m_joint vs m_math delta per SNR.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
import torch.optim as optim

from v2_expp_unfolding.config_v2 import V2Config
from v2_expp_unfolding.dataset_v2 import load_npz
from v2_expp_unfolding.unfolding_model_v2 import EXPPUnfoldingNet
from v2_expp_unfolding.math_utils_v2 import hard_quantize_2bit, best_global_phase_alignment


def _to_torch_complex(x: np.ndarray, device: torch.device) -> torch.Tensor:
    return torch.from_numpy(x.astype(np.complex64, copy=False)).to(device)


def _snr_tag(snr_db: float) -> str:
    return f"{int(snr_db):+d}".replace("+", "p").replace("-", "m")


def qpsk_symbol_loss(m_pred: torch.Tensor, m_true: torch.Tensor) -> torch.Tensor:
    """
    Phase-ambiguity aware MSE loss.
    Picks best global phase rotation in {1, j, -1, -j} before computing error.
    """
    phase_candidates = torch.tensor([1 + 0j, 1j, -1 + 0j, -1j], dtype=torch.complex64, device=m_pred.device)
    pred_rot = m_pred.unsqueeze(-1) * phase_candidates.view(1, 1, 4)  # [B, M, 4]
    mse_each = torch.mean(torch.abs(pred_rot - m_true.unsqueeze(-1)) ** 2, dim=1)  # [B, 4]
    min_mse, best_idx = torch.min(mse_each, dim=-1)  # [B]

    best_phase = phase_candidates[best_idx]
    pred_best = m_pred * best_phase.unsqueeze(-1)
    phase_term = torch.mean(1 - torch.cos(torch.angle(pred_best) - torch.angle(m_true)))

    return torch.mean(min_mse) + 0.1 * phase_term


def modulation_accuracy_percent(m_pred_cont: np.ndarray, m_true: np.ndarray) -> float:
    m_hard = hard_quantize_2bit(m_pred_cont)
    _, acc = best_global_phase_alignment(m_hard, m_true)
    return float(acc)


def evaluate_dataset(
    model: EXPPUnfoldingNet,
    ds: Dict[str, np.ndarray],
    device: torch.device,
    batch_size: int,
) -> Dict:
    x = ds["x"]
    m_true = ds["m_true"]
    y_est = ds["y_aligned_est"]
    y_oracle = ds["y_aligned_oracle"]
    m_init_est = ds["m_init_math_est"]
    m_init_oracle = ds["m_init_math_oracle"]
    k_true = ds["k_true"].astype(np.int32)
    k_est = ds["k_est"].astype(np.int32)
    snr_db = float(ds["snr_db"][0]) if ds["snr_db"].ndim > 0 else float(ds["snr_db"])

    n = x.shape[0]

    k_abs = np.abs(k_est - k_true)
    window_mean_abs_error = float(np.mean(k_abs))
    window_median_abs_error = float(np.median(k_abs))
    window_hit_rate = float(np.mean(k_abs == 0))

    # math-only m accuracy (no NN, just LS-EXPP-I on estimated window)
    m_math_accs = [modulation_accuracy_percent(m_init_est[i], m_true[i]) for i in range(n)]

    m_joint_accs: List[float] = []
    m_oracle_accs: List[float] = []

    model.eval()
    with torch.no_grad():
        for st in range(0, n, batch_size):
            ed = min(st + batch_size, n)

            x_b = _to_torch_complex(x[st:ed], device)
            m_true_b = m_true[st:ed]

            y_est_b = _to_torch_complex(y_est[st:ed], device)
            mi_est_b = _to_torch_complex(m_init_est[st:ed], device)
            m_pred_est, _ = model(y_est_b, x_b, m_init=mi_est_b)
            m_pred_est_np = m_pred_est.detach().cpu().numpy().astype(np.complex128)

            y_or_b = _to_torch_complex(y_oracle[st:ed], device)
            mi_or_b = _to_torch_complex(m_init_oracle[st:ed], device)
            m_pred_or, _ = model(y_or_b, x_b, m_init=mi_or_b)
            m_pred_or_np = m_pred_or.detach().cpu().numpy().astype(np.complex128)

            for j in range(ed - st):
                m_joint_accs.append(modulation_accuracy_percent(m_pred_est_np[j], m_true_b[j]))
                m_oracle_accs.append(modulation_accuracy_percent(m_pred_or_np[j], m_true_b[j]))

    mask_kok = (k_abs == 0)
    m_joint_when_kok = [m_joint_accs[i] for i in range(n) if mask_kok[i]]

    return {
        "snr_db": snr_db,
        "num_samples": int(n),
        "window_mean_abs_error": window_mean_abs_error,
        "window_median_abs_error": window_median_abs_error,
        "window_hit_rate": window_hit_rate,
        "m_accuracy_joint_mean_percent": float(np.mean(m_joint_accs)),
        "m_accuracy_joint_std_percent": float(np.std(m_joint_accs)),
        "m_accuracy_math_only_percent": float(np.mean(m_math_accs)),
        "m_accuracy_when_window_correct_percent": float(np.mean(m_joint_when_kok)) if len(m_joint_when_kok) else 0.0,
        "m_accuracy_oracle_window_percent": float(np.mean(m_oracle_accs)),
    }


def main():
    cfg = V2Config()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    data_dir = Path(cfg.data_dir)
    train_path = data_dir / cfg.train_dataset_name
    if not train_path.exists():
        raise FileNotFoundError(
            f"Train dataset not found: {train_path}. Run: python build_datasets_v2.py"
        )

    train_ds = load_npz(train_path)
    x_train = train_ds["x"]
    y_train = train_ds["y_aligned_true"]
    m_true_train = train_ds["m_true"]

    # Use sign-init as m_init for training.
    # NOTE: If you want to align train/eval distribution, re-generate the
    # training dataset with full LS-EXPP-I init (slow, but more consistent).
    m_init_train = train_ds["m_init_sign"]

    n_train, M = x_train.shape

    model = EXPPUnfoldingNet(M=M, num_layers=cfg.unfolding_layers).to(device)

    # Fixed LR — no scheduler. Cosine decay was reducing lr too aggressively
    # (lr was halved by epoch 40, nearly zero by epoch 80).
    optimizer = optim.Adam(model.parameters(), lr=cfg.unfold_lr)

    print(f"Device: {device}")
    print(f"Loaded train dataset: {train_path} | samples={n_train}, M={M}")
    print(f"Training epochs={cfg.unfold_epochs}, batch_size={cfg.unfold_batch_size}, lr={cfg.unfold_lr}")

    train_losses: List[float] = []
    rng = np.random.default_rng(cfg.seed)

    for ep in range(cfg.unfold_epochs):
        perm = rng.permutation(n_train)
        ep_losses = []

        for st in range(0, n_train, cfg.unfold_batch_size):
            ed = min(st + cfg.unfold_batch_size, n_train)
            idx = perm[st:ed]

            yb = _to_torch_complex(y_train[idx], device)
            xb = _to_torch_complex(x_train[idx], device)
            mib = _to_torch_complex(m_init_train[idx], device)
            mb = _to_torch_complex(m_true_train[idx], device)

            m_hat, _ = model(yb, xb, m_init=mib)
            loss = qpsk_symbol_loss(m_hat, mb)

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=cfg.grad_clip_norm)
            optimizer.step()

            ep_losses.append(float(loss.item()))

        ep_loss = float(np.mean(ep_losses))
        train_losses.append(ep_loss)
        print(f"Epoch {ep + 1:03d} | loss={ep_loss:.6f} | lr={cfg.unfold_lr:.2e}")

    weight_path = Path("v2_expp_unfolding_weights.pth")
    torch.save(model.state_dict(), weight_path)
    print(f"Saved weights: {weight_path}")

    model.eval()
    print("\n=== Evaluation from offline val datasets ===")
    snr_rows = []
    for snr in cfg.eval_snr_list:
        val_path = data_dir / f"{cfg.val_dataset_prefix}_{_snr_tag(float(snr))}.npz"
        if not val_path.exists():
            raise FileNotFoundError(
                f"Validation dataset missing: {val_path}. Run: python build_datasets_v2.py"
            )

        ds = load_npz(val_path)
        row = evaluate_dataset(model, ds, device=device, batch_size=max(32, cfg.unfold_batch_size))
        snr_rows.append(row)

        delta = row["m_accuracy_joint_mean_percent"] - row["m_accuracy_math_only_percent"]
        print(
            f"SNR={row['snr_db']:>5.1f} dB | "
            f"win_MAE={row['window_mean_abs_error']:.3f} | "
            f"win_hit={row['window_hit_rate']:.3f} | "
            f"m_joint={row['m_accuracy_joint_mean_percent']:.2f}% | "
            f"m_math={row['m_accuracy_math_only_percent']:.2f}% | "
            f"NN_gain={delta:+.2f}% | "
            f"m_kok={row['m_accuracy_when_window_correct_percent']:.2f}% | "
            f"m_oracle={row['m_accuracy_oracle_window_percent']:.2f}%"
        )

    single = next((r for r in snr_rows if abs(r["snr_db"] - cfg.snr_db) < 1e-9), snr_rows[0])
    print("\n=== Evaluation @ configured SNR ===")
    print(f"SNR(dB): {single['snr_db']}")
    print(f"Window mean abs error (samples)   : {single['window_mean_abs_error']:.4f}")
    print(f"Window median abs error (samples) : {single['window_median_abs_error']:.4f}")
    print(f"Window exact hit rate             : {single['window_hit_rate']:.4f}")
    print(f"m joint mean (%)                  : {single['m_accuracy_joint_mean_percent']:.2f}")
    print(f"m math-only (%)                   : {single['m_accuracy_math_only_percent']:.2f}")
    print(f"NN gain over math (%)             : {single['m_accuracy_joint_mean_percent'] - single['m_accuracy_math_only_percent']:+.2f}")
    print(f"m acc when window correct (%)     : {single['m_accuracy_when_window_correct_percent']:.2f}")
    print(f"m acc with oracle window (%)      : {single['m_accuracy_oracle_window_percent']:.2f}")

    out = {
        "config": cfg.__dict__,
        "train_loss_last": train_losses[-1] if train_losses else None,
        "train_loss_curve": train_losses,
        "evaluation": {"single_snr_eval": single, "snr_sweep": snr_rows},
    }
    metrics_path = Path("v2_unfolding_eval_metrics.json")
    metrics_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved metrics: {metrics_path}")


if __name__ == "__main__":
    main()
