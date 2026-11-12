"""Compare synchronization baselines and measure per-record CPU time."""
import sys
from pathlib import Path
from time import perf_counter
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from v2_expp_unfolding.config_v2 import V2Config
from v2_expp_unfolding.signal_model_v2 import generate_synthetic_case
from solve_window_v3_core import (build_sliding_matrix, stci_coarse, best_phase_acc,
                                 m_sign_init, ls_expp_i, hard_quantize)
from solve_window_v3_solver import solve_joint, A2_FINAL_PRESET
from v2_expp_unfolding.solver_optimization_v2 import run_optimization_v2

KW = dict(A2_FINAL_PRESET)
# LS-EXPP-I demodulation params shared by every window-based method so that
# STCI+LS / candidate-search / oracle-window differ ONLY in how the window is
# found (fair ablation of the localization strategy, demodulator held fixed).
LS = (KW["alpha_tv"], KW["ls_outer"], KW["ls_inner"])
METHODS = ("matched-x", "STCI", "STCI+LS", "V2-math", "candidate-search", "oracle-window")
for snr in (-4., 0., 6.):
    errs = {name: [] for name in METHODS}
    accs = {name: [] for name in METHODS}
    times = {name: [] for name in METHODS}
    for i in range(40):
        c = generate_synthetic_case(V2Config(snr_db=snr, seed=9999+i))
        y, x, mt = c["y"], c["x"], c["m_true"]
        kt = c["n_delay_true_1based"] - 1

        t0 = perf_counter()
        Y = build_sliding_matrix(y, len(x))
        prep_time = perf_counter() - t0
        t0 = perf_counter()
        k_mf = int(np.argmax(np.abs(Y.conj().T @ x) ** 2))
        times["matched-x"].append(prep_time + perf_counter() - t0)
        errs["matched-x"].append(abs(k_mf-kt))

        t0 = perf_counter()
        k_stci = stci_coarse(Y, x)
        times["STCI"].append(prep_time + perf_counter() - t0)
        errs["STCI"].append(abs(k_stci-kt))

        t0 = perf_counter()
        k_stci_ls = stci_coarse(Y, x)
        mh, _ = ls_expp_i(Y[:, k_stci_ls], x, m_sign_init(Y[:, k_stci_ls], x), *LS)
        times["STCI+LS"].append(prep_time + perf_counter() - t0)
        errs["STCI+LS"].append(abs(k_stci_ls-kt))
        accs["STCI+LS"].append(best_phase_acc(hard_quantize(mh), mt)[0])

        t0 = perf_counter()
        v2 = run_optimization_v2(V2Config(snr_db=snr, seed=9999+i))
        times["V2-math"].append(perf_counter() - t0)
        errs["V2-math"].append(abs(v2["k_est_1based"] - v2["k_true_1based"]))
        accs["V2-math"].append(v2["acc_percent"])

        t0 = perf_counter()
        r = solve_joint(y, x, **KW)
        times["candidate-search"].append(perf_counter() - t0)
        errs["candidate-search"].append(abs(r["k_est"]-kt))
        accs["candidate-search"].append(best_phase_acc(r["m_est_hard"], mt)[0])

        t0 = perf_counter()
        mo, _ = ls_expp_i(Y[:, kt], x, m_sign_init(Y[:, kt], x), *LS)
        times["oracle-window"].append(prep_time + perf_counter() - t0)
        errs["oracle-window"].append(0)
        accs["oracle-window"].append(best_phase_acc(hard_quantize(mo), mt)[0])

    print(f"SNR={snr:g} dB")
    for name in METHODS:
        hit = float(np.mean(np.asarray(errs[name]) == 0))
        acc = float(np.mean(accs[name])) if accs[name] else float("nan")
        runtime = 1000 * float(np.mean(times[name]))
        print(f"{name:18s} MAE={np.mean(errs[name]):.3f} hit={hit:.3f} "
              f"mAcc={acc:.2f}% time={runtime:.2f} ms/record")
