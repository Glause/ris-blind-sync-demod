"""Matched-seed evaluation of mathematical and CNN-assisted estimators."""
import argparse
import json
from pathlib import Path
import numpy as np
from ..config import SimulationConfig
from ..simulation import generate_synthetic_case
from ..solver.candidate_search import A2_FINAL_PRESET, solve_joint
from ..solver.core import best_phase_acc, hard_quantize, ls_expp_i, m_sign_init
from ..learning.inference import load_correction_model, correct_window
from ..evaluation.metrics import paired_bootstrap_difference


def run(samples=200, checkpoint=None, seed_start=9999, output=None):
    model = device = None
    if checkpoint:
        model, device = load_correction_model(checkpoint)
    records = []
    for snr in (-4, -2, 0, 2, 4, 6):
        current = []
        for i in range(samples):
            case = generate_synthetic_case(SimulationConfig(snr_db=float(snr), seed=seed_start + i))
            y, x, truth = case["y"], case["x"], case["m_true"]
            k_true = int(case["n_delay_true_1based"]) - 1
            result = solve_joint(y, x, **A2_FINAL_PRESET)
            acc_math, _ = best_phase_acc(result["m_est_hard"], truth)
            row = {"snr": snr, "seed": seed_start + i, "k_true": k_true,
                   "k_math": int(result["k_est"]), "acc_math": float(acc_math)}
            if model is not None:
                k_cnn, delta = correct_window(model, device, y, x, result["k_est"])
                y_window = y[k_cnn:k_cnn + len(x)]
                m_cont, _ = ls_expp_i(y_window, x, m_sign_init(y_window, x),
                    alpha_tv=A2_FINAL_PRESET["alpha_tv"],
                    outer_iter=A2_FINAL_PRESET["ls_outer"],
                    inner_iter=A2_FINAL_PRESET["ls_inner"])
                acc_cnn, _ = best_phase_acc(hard_quantize(m_cont), truth)
                row.update(k_cnn=int(k_cnn), delta=int(delta), acc_cnn=float(acc_cnn))
            current.append(row)
            records.append(row)
        message = f"SNR={snr:>3} dB math_acc={np.mean([r['acc_math'] for r in current]):.3f}%"
        if model is not None:
            message += f" cnn_acc={np.mean([r['acc_cnn'] for r in current]):.3f}%"
            ci = paired_bootstrap_difference([r["acc_math"] for r in current],
                                             [r["acc_cnn"] for r in current])
            message += f" paired_delta={ci['mean_difference']:.3f} CI95={ci['ci95']}"
        print(message)

    summary = {"samples_per_snr": samples, "seed_start": seed_start,
               "solver_preset": A2_FINAL_PRESET, "records": records}
    if model is not None:
        summary["pooled_paired_bootstrap"] = paired_bootstrap_difference(
            [r["acc_math"] for r in records], [r["acc_cnn"] for r in records])
        print("pooled paired bootstrap:", summary["pooled_paired_bootstrap"])
    if output:
        output = Path(output)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print("saved evaluation:", output)
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--samples", type=int, default=200)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--seed-start", type=int, default=9999)
    parser.add_argument("--output", type=Path, default=Path("results/evaluation.json"))
    args = parser.parse_args()
    run(args.samples, args.checkpoint, args.seed_start, args.output)


if __name__ == "__main__":
    main()
