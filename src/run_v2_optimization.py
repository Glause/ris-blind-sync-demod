"""
Run V2 pure-optimization solver (Matlab-to-Python upgraded).
"""

from v2_expp_unfolding.config_v2 import V2Config
from v2_expp_unfolding.solver_optimization_v2 import run_optimization_v2


def main():
    cfg = V2Config(
        snr_db=0.0,
        centroid_half_width=2,
        local_search_half_width=4,
        seed=42,
    )

    out = run_optimization_v2(cfg)

    print("=== V2 Optimization Result ===")
    print(f"True delay (1-based): {out['k_true_1based']}")
    print(f"Est. delay (1-based): {out['k_est_1based']}")
    print(f"2-bit accuracy (%): {out['acc_percent']:.2f}")


if __name__ == "__main__":
    main()
