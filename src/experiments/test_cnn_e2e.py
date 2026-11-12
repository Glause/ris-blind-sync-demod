"""End-to-end: math solver + CNN Δk correction at -4dB."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
from v2_expp_unfolding.config_v2 import V2Config
from v2_expp_unfolding.signal_model_v2 import generate_synthetic_case
from solve_window_v3_core import ls_expp_i, m_sign_init, hard_quantize, best_phase_acc
from solve_window_v3_solver import solve_joint, A2_FINAL_PRESET
from train_cnn1d_v3 import CNN1D, CTX

BASE = dict(A2_FINAL_PRESET)
device = "cuda" if torch.cuda.is_available() else "cpu"
cnn = CNN1D().to(device)
cnn.load_state_dict(torch.load("checkpoints_dk/cnn1d_v2_mixture.pth", map_location=device))
cnn.eval()


def cnn_correct(y, x, k_raw):
    L = len(y) - len(x) + 1
    M = len(x)
    z = y * np.conj(np.concatenate([np.zeros(k_raw), x, np.zeros(max(0, L - 1 - k_raw))])[:len(y)])
    c0 = k_raw + M // 2
    seg = np.zeros(2 * CTX + 1, dtype=np.complex128)
    lo, hi = max(0, c0 - CTX), min(len(y), c0 + CTX + 1)
    s0 = lo - (c0 - CTX)
    seg[s0:s0 + (hi - lo)] = z[lo:hi]
    feat = np.stack([seg.real, seg.imag]).astype(np.float32)
    feat = (feat - feat.mean()) / (feat.std() + 1e-12)
    with torch.no_grad():
        dk = int(cnn(torch.from_numpy(feat[None]).to(device)).argmax(1).item()) - 8
    return int(np.clip(k_raw + dk, 0, L - 1))


errs, accs, errs_c, accs_c = [], [], [], []
for i in range(40):
    c = generate_synthetic_case(V2Config(snr_db=-4.0, seed=9999 + i))
    y, x, m_true = c["y"], c["x"], c["m_true"]
    k_true = c["n_delay_true_1based"] - 1
    r = solve_joint(y, x, **BASE)
    errs.append(abs(r["k_est"] - k_true))
    a, _ = best_phase_acc(r["m_est_hard"], m_true)
    accs.append(a)
    k_fix = cnn_correct(y, x, r["k_est"])
    y_win = y[k_fix:k_fix + len(x)]
    m_c, _ = ls_expp_i(y_win, x, m_sign_init(y_win, x),
                       alpha_tv=BASE["alpha_tv"], outer_iter=BASE["ls_outer"],
                       inner_iter=BASE["ls_inner"])
    errs_c.append(abs(k_fix - k_true))
    a2, _ = best_phase_acc(hard_quantize(m_c), m_true)
    accs_c.append(a2)
print("math-only : MAE=", round(float(np.mean(errs)), 2), "hit=", round(float(np.mean(np.array(errs) == 0)), 2), "m=", round(float(np.mean(accs)), 1))
print("math+cnn  : MAE=", round(float(np.mean(errs_c)), 2), "hit=", round(float(np.mean(np.array(errs_c) == 0)), 2), "m=", round(float(np.mean(accs_c)), 1))
