"""Matched-seed ablation of V3 multi-start and top-K settings."""
import sys
from pathlib import Path
from time import perf_counter
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from v2_expp_unfolding.config_v2 import V2Config
from v2_expp_unfolding.signal_model_v2 import generate_synthetic_case
from solve_window_v3_solver import evaluate_batch, A2_FINAL_PRESET

# A2_FINAL backbone (matches paper Table V); S/K are swept on top of it below.
BASE = dict(A2_FINAL_PRESET)
VARIANTS = {
    "S=1,K=3": {"n_starts": 1, "top_k": 3},
    "S=1,K=8": {"n_starts": 1, "top_k": 8},
    "S=3,K=3": {"n_starts": 3, "top_k": 3},
    "S=3,K=8": {"n_starts": 3, "top_k": 8},
}
for snr in (-4., 0.):
    cases = []
    for i in range(40):
        c = generate_synthetic_case(V2Config(snr_db=snr, seed=9999+i))
        cases.append({"y": c["y"], "x": c["x"], "m_true": c["m_true"],
                      "n_delay_true_1based": c["n_delay_true_1based"]})
    print(f"SNR={snr:g} dB")
    for name, params in VARIANTS.items():
        t0 = perf_counter()
        m = evaluate_batch(cases, solver_kwargs={**BASE, **params})
        ms = 1000 * (perf_counter() - t0) / len(cases)
        print(f"{name:8s} MAE={m['window_mean_abs_error']:.3f} "
              f"hit={m['window_hit_rate']:.3f} m={m['m_acc_mean_percent']:.2f}% "
              f"m@k={m['m_acc_when_k_ok']:.2f}% time={ms:.1f}ms")
