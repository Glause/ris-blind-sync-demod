"""run_solver_v3.py

运行并验证纯数学求解器（无网络）：
  STCI → EXPP-1D → 候选窗遍历 → LS-EXPP-I → 最优(k,m)

两种用法：
  python run_solver_v3.py               # 单样本 demo
  python run_solver_v3.py --eval 300    # 批量评估300个样本
"""
from __future__ import annotations

import argparse
import numpy as np
from typing import List, Dict

from v2_expp_unfolding.config_v2 import V2Config
from v2_expp_unfolding.signal_model_v2 import generate_synthetic_case
from solve_window_v3_core import hard_quantize, best_phase_acc
from solve_window_v3_solver import solve_joint, A2_FINAL_PRESET


def run_demo(snr_db: float = 0.0, seed: int = 42, verbose: bool = True):
    cfg = V2Config(snr_db=snr_db, seed=seed)
    case = generate_synthetic_case(cfg)

    res = solve_joint(
        y=case["y"], x=case["x"],
        verbose=verbose,
        **A2_FINAL_PRESET,
    )

    k_true = case["n_delay_true_1based"] - 1
    k_est  = res["k_est"]
    acc, _ = best_phase_acc(res["m_est_hard"], case["m_true"])

    print(f"\n=== Demo SNR={snr_db} dB ===")
    print(f"k_true={k_true+1} (1-based)  k_est={k_est+1}  err={abs(k_est-k_true)}")
    print(f"m accuracy: {acc:.2f}%")
    return res


def run_eval(
    num_samples: int = 300,
    snr_list: tuple = (-4, -2, 0, 2, 4, 6),
    search_half: int = 8,
):
    from solve_window_v3_solver import evaluate_batch

    solver_kw = dict(A2_FINAL_PRESET)
    solver_kw["search_half"] = search_half

    print(f"Evaluating {num_samples} samples per SNR, search_half={search_half}")
    print(f"{'':-<72}")

    for snr in snr_list:
        cases: List[Dict] = []
        for i in range(num_samples):
            cfg  = V2Config(snr_db=float(snr), seed=9999 + i)
            case = generate_synthetic_case(cfg)
            cases.append({
                "y":                     case["y"],
                "x":                     case["x"],
                "m_true":                case["m_true"],
                "n_delay_true_1based":   case["n_delay_true_1based"],
            })

        metrics = evaluate_batch(cases, solver_kwargs=solver_kw, verbose=False)
        print(
            f"SNR={snr:>4} dB | "
            f"win_MAE={metrics['window_mean_abs_error']:.3f} | "
            f"win_hit={metrics['window_hit_rate']:.3f} | "
            f"m_acc={metrics['m_acc_mean_percent']:.2f}% | "
            f"m_acc@k_ok={metrics['m_acc_when_k_ok']:.2f}%"
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--eval", type=int, default=0,
                        help="Number of samples per SNR for batch eval (0 = demo only)")
    parser.add_argument("--snr", type=float, default=0.0,
                        help="SNR for single demo")
    parser.add_argument("--search_half", type=int, default=8,
                        help="Candidate sweep half-width (samples)")
    args = parser.parse_args()

    if args.eval > 0:
        run_eval(num_samples=args.eval, search_half=args.search_half)
    else:
        run_demo(snr_db=args.snr)
