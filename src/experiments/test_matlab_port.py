"""Compare Python solver against Matlab V2/V3 ideas."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from v2_expp_unfolding.config_v2 import V2Config
from v2_expp_unfolding.signal_model_v2 import generate_synthetic_case
from solve_window_v3_solver import evaluate_batch, A2_FINAL_PRESET

# A2_FINAL backbone (matches paper Table II); heuristics toggled on top below.
BASE = dict(A2_FINAL_PRESET)
VARIANTS = {
    "python_current": {},
    "matlab_burnin": {"burnin": 2},
    "matlab_xcorr": {"xcorr_refine": True},
    "burnin_plus_xcorr": {"burnin": 2, "xcorr_refine": True},
}

for snr in (-4.0, 0.0, 6.0):
    cases = []
    for i in range(40):
        c = generate_synthetic_case(V2Config(snr_db=snr, seed=9999 + i))
        cases.append({"y": c["y"], "x": c["x"], "m_true": c["m_true"],
                      "n_delay_true_1based": c["n_delay_true_1based"]})
    print(f"=== SNR={snr:g} dB ===")
    for name, extra in VARIANTS.items():
        result = evaluate_batch(cases, solver_kwargs={**BASE, **extra})
        print(f"{name:20s} MAE={result['window_mean_abs_error']:.3f} "
              f"hit={result['window_hit_rate']:.3f} "
              f"m={result['m_acc_mean_percent']:.2f}% "
              f"m@k={result['m_acc_when_k_ok']:.2f}%")
