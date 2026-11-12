"""1D-CNN window head: full dechirped context (±160 taps around k_raw) -> Δk 17-class."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from v2_expp_unfolding.config_v2 import V2Config
from v2_expp_unfolding.signal_model_v2 import generate_synthetic_case
from solve_window_v3_core import build_sliding_matrix, stci_coarse, expp_1d, m_sign_init
from solve_window_v3_solver import solve_joint, A2_FINAL_PRESET

CTX = 160


def build_feature(y, x, k_center):
    """Dechirp y with x placed at k_center; take +-CTX taps around window center.
    Identical to cnn_correct() in test_cnn_e2e.py so train/infer features match."""
    L = len(y) - len(x) + 1
    M = len(x)
    pad = np.concatenate([np.zeros(k_center), x,
                          np.zeros(max(0, L - 1 - k_center))])[:len(y)]
    z = y * np.conj(pad)
    c0 = k_center + M // 2
    seg = np.zeros(2 * CTX + 1, dtype=np.complex128)
    lo, hi = max(0, c0 - CTX), min(len(y), c0 + CTX + 1)
    s0 = lo - (c0 - CTX)
    seg[s0:s0 + (hi - lo)] = z[lo:hi]
    feat = np.stack([seg.real, seg.imag]).astype(np.float32)
    return (feat - feat.mean()) / (feat.std() + 1e-12)


class CNNDataset(Dataset):
    """Mixture centers: each case yields TWO samples, one centered on the fast
    EXPP-1D estimate k_raw and one on the matched solver estimate k_est (A2_FINAL),
    each labeled by its own center's offset to k_true. This aligns the training
    distribution with inference (which corrects k_raw) and balances the label
    histogram -- the fix for the train/infer candidate mismatch noted in Sec. V-A."""
    def __init__(self, n_per_snr=600, snrs=(-4, -2, 0, 2), seed0=20000):
        Xs, ys = [], []
        r = 0
        for snr in snrs:
            for i in range(n_per_snr):
                c = generate_synthetic_case(V2Config(snr_db=float(snr), seed=seed0 + r))
                r += 1
                y, x = c["y"], c["x"]
                k_true = c["n_delay_true_1based"] - 1
                M = len(x)
                Y = build_sliding_matrix(y, M)
                # center 1: fast EXPP-1D estimate (matches inference-time input)
                k_init = stci_coarse(Y, x)
                m_cur = m_sign_init(Y[:, k_init], x)
                _, k_raw = expp_1d(Y, x, m_cur, k_init, max(1, int(M * 0.5)), n_iter=30)
                # center 2: matched solver estimate under the A2_FINAL preset
                k_est = int(solve_joint(y=y, x=x, **A2_FINAL_PRESET)["k_est"])
                for k_center in (int(k_raw), k_est):
                    Xs.append(build_feature(y, x, k_center))
                    ys.append(int(np.clip(k_true - k_center, -8, 8)) + 8)
        self.X = np.stack(Xs)
        self.y = np.array(ys, dtype=np.int64)

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        return torch.from_numpy(self.X[i]), torch.tensor(self.y[i])


class CNN1D(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(2, 32, 9, padding=4), nn.ReLU(), nn.MaxPool1d(2),
            nn.Conv1d(32, 64, 7, padding=3), nn.ReLU(), nn.MaxPool1d(2),
            nn.Conv1d(64, 128, 5, padding=2), nn.ReLU(), nn.AdaptiveMaxPool1d(16))
        self.fc = nn.Sequential(nn.Linear(128 * 16, 128), nn.ReLU(), nn.Dropout(0.2),
                                nn.Linear(128, 17))

    def forward(self, x):
        return self.fc(self.conv(x).flatten(1))


def train(epochs=15):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    ds = CNNDataset()
    n = len(ds)
    tr, va = torch.utils.data.random_split(
        ds, [int(n * 0.85), n - int(n * 0.85)],
        generator=torch.Generator().manual_seed(0))
    tl = DataLoader(tr, batch_size=64, shuffle=True)
    vl = DataLoader(va, batch_size=256)
    model = CNN1D().to(device)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    ce = nn.CrossEntropyLoss()   # no class weights: mixture already balances the histogram
    best_acc, best_state = -1.0, None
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
        corr = tot_n = 0
        mae = 0.0
        with torch.no_grad():
            for Xb, yb in vl:
                p = model(Xb.to(device)).argmax(1).cpu().numpy() - 8
                t = yb.numpy() - 8
                corr += int((p == t).sum())
                tot_n += len(t)
                mae += float(np.abs(p - t).sum())
        acc = corr / tot_n
        print(f"ep{ep+1}: loss={tot/len(tr):.4f} val_acc={acc:.3f} val_MAE={mae/tot_n:.3f}", flush=True)
        if acc > best_acc:
            best_acc = acc
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    if best_state is not None:
        model.load_state_dict(best_state)
    torch.save(model.state_dict(), "checkpoints_dk/cnn1d_v2_mixture.pth")
    print(f"saved checkpoints_dk/cnn1d_v2_mixture.pth (best val_acc={best_acc:.3f})")


if __name__ == "__main__":
    import os
    os.makedirs("checkpoints_dk", exist_ok=True)
    train()
