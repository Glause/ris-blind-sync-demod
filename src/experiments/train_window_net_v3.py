"""train_window_net_v3.py -- Δk window-correction classifier (17 classes, ±8 + overflow bins).

Features per sample (all centered at k_raw from fast single-start solve):
  - fast scores of 25 candidates in [k_raw-12, k_raw+12] (normalized)
  - STCI energies J of same 25 candidates (normalized)
  - |v| EXPP correlation magnitudes of same 25 (normalized)
Label: Δk = k_true - k_raw, clipped to [-8, 8]; |Δk|>8 mapped to nearest edge (rare).
Model: MLP 75 -> 128 -> 64 -> 17. Integration: after sweep, shift k by argmax Δk and re-run LS once.
"""
from __future__ import annotations
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

from v2_expp_unfolding.config_v2 import V2Config
from v2_expp_unfolding.signal_model_v2 import generate_synthetic_case
from solve_window_v3_core import (
    build_sliding_matrix, stci_coarse, expp_1d, m_sign_init,
    score_window_fast, ls_expp_i, hard_quantize, best_phase_acc,
)

HALF = 12
NCLS = 17  # Δk in [-8, 8]


def extract_features(y, x, k_raw, m_cur, Y, J_full, v_full):
    L = Y.shape[1]
    idx = [min(max(k_raw + d, 0), L - 1) for d in range(-HALF, HALF + 1)]
    fs = np.array([score_window_fast(Y[:, k], x, m_cur) for k in idx])
    js = J_full[idx]
    vs = np.abs(v_full[idx])
    # raw dechirped patch around k_raw: 33 complex taps -> 66 real
    M = len(x)
    z_win = Y[:, min(max(k_raw, 0), L - 1)] * np.conj(x)
    patch = z_win[len(z_win) // 2 - 16:len(z_win) // 2 + 17]
    raw = np.concatenate([patch.real, patch.imag]).astype(float)
    raw = (raw - raw.mean()) / (raw.std() + 1e-12)

    def norm(a):
        a = np.asarray(a, float)
        mu, sd = a.mean(), a.std() + 1e-12
        return (a - mu) / sd
    return np.concatenate([norm(fs), norm(js), norm(vs), raw]).astype(np.float32)


def stci_energy(Y, x):
    M, L = Y.shape
    win = max(1, int(np.fix(M / 50)))
    Z = (Y * np.conj(x)[:, None]).T
    cs = np.cumsum(Z, axis=1)
    if win > 1:
        Zmov = cs[:, win - 1:] - np.concatenate(
            [np.zeros((L, 1), dtype=cs.dtype), cs[:, :-win]], axis=1)
    else:
        Zmov = cs
    return np.sum(np.abs(Zmov) ** 2, axis=1).real


class WinDataset(Dataset):
    def __init__(self, n_per_snr=400, snrs=(-4, -2, 0, 2), seed0=1000):
        feats, labels = [], []
        rng_i = 0
        for snr in snrs:
            for i in range(n_per_snr):
                cfg = V2Config(snr_db=float(snr), seed=seed0 + rng_i)
                rng_i += 1
                c = generate_synthetic_case(cfg)
                y, x = c["y"], c["x"]
                k_true = c["n_delay_true_1based"] - 1
                M = len(x)
                Y = build_sliding_matrix(y, M)
                L = Y.shape[1]
                k_init = stci_coarse(Y, x)
                m_cur = m_sign_init(Y[:, k_init], x)
                gate = max(1, int(M * 0.5))
                _, k_raw = expp_1d(Y, x, m_cur, k_init, gate, n_iter=30)
                J = stci_energy(Y, x)
                v = np.abs(Y.conj().T @ (x * m_cur))
                feats.append(extract_features(y, x, k_raw, m_cur, Y, J, v))
                dk = int(np.clip(k_true - k_raw, -8, 8)) + 8
                labels.append(dk)
        self.X = np.stack(feats)
        self.y = np.array(labels, dtype=np.int64)

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        return torch.from_numpy(self.X[i]), torch.tensor(self.y[i])


class DKNet(nn.Module):
    def __init__(self, din=141):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(din, 128), nn.ReLU(), nn.Dropout(0.1),
            nn.Linear(128, 64), nn.ReLU(),
            nn.Linear(64, NCLS))

    def forward(self, x):
        return self.net(x)


def train(epochs=15, batch=128, n_per_snr=400, device=None):
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    ds = WinDataset(n_per_snr=n_per_snr)
    n = len(ds)
    tr, va = torch.utils.data.random_split(
        ds, [int(n * 0.85), n - int(n * 0.85)],
        generator=torch.Generator().manual_seed(0))
    tl = DataLoader(tr, batch_size=batch, shuffle=True)
    vl = DataLoader(va, batch_size=512)
    model = DKNet().to(device)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    cnt = np.bincount(ds.y, minlength=NCLS).astype(float) + 1.0
    w = torch.tensor((cnt.sum() / NCLS) / cnt, dtype=torch.float32).to(device)
    ce = nn.CrossEntropyLoss(weight=w)
    for ep in range(epochs):
        model.train()
        tot = 0.0
        for Xb, yb in tl:
            Xb, yb = Xb.to(device), yb.to(device)
            opt.zero_grad()
            loss = ce(model(Xb), yb)
            loss.backward()
            opt.step()
            tot += loss.item() * len(Xb)
        model.eval()
        correct = total = 0
        mae = 0.0
        with torch.no_grad():
            for Xb, yb in vl:
                p = model(Xb.to(device)).argmax(1).cpu().numpy() - 8
                t = yb.numpy() - 8
                correct += int((p == t).sum())
                total += len(t)
                mae += float(np.abs(p - t).sum())
        print(f"ep{ep+1}: loss={tot/len(tr):.4f} val_acc={correct/total:.3f} val_MAE={mae/total:.3f}")
    torch.save(model.state_dict(), "checkpoints_dk/wincorr_v1.pth")
    print("saved checkpoints_dk/wincorr_v1.pth")
    return model


if __name__ == "__main__":
    import os
    os.makedirs("checkpoints_dk", exist_ok=True)
    train()
