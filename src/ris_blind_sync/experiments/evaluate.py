"""Matched-seed evaluation with per-record outputs and reproducible uncertainty."""
import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import time

import numpy as np
from ..config import SimulationConfig
from ..provenance import environment, sha256
from ..simulation import generate_synthetic_case
from ..solver.candidate_search import A2_FINAL_PRESET, TAES_FINAL_PRESET, solve_joint
from ..solver.core import best_phase_acc, hard_quantize, ls_expp_i, m_sign_init
from ..learning.inference import load_correction_model, correct_window
from ..evaluation.metrics import summarize_records

TEST_SNRS = (-4, -2, 0, 2, 4, 6)


def run(samples=200, checkpoint=None, seed_start=9999, output=None, *, preset="historical"):
    if samples < 1:
        raise ValueError("samples must be positive")
    started = time.monotonic()
    if preset not in ('historical','confirmed'):
        raise ValueError('Unknown receiver preset')
    solver_preset = A2_FINAL_PRESET if preset=='historical' else TAES_FINAL_PRESET
    provenance = environment()
    model = device = None
    if checkpoint:
        model, device = load_correction_model(checkpoint)
    output = Path(output) if output else None
    if output:
        output.parent.mkdir(parents=True, exist_ok=True)
        record_file = output.with_suffix(".records.jsonl").open("w")
    else:
        record_file = None
    records, signals = [], []
    try:
        for snr in TEST_SNRS:
            current = []
            for i in range(samples):
                case = generate_synthetic_case(SimulationConfig(snr_db=float(snr), seed=seed_start + i))
                y, x, truth = case["y"], case["x"], case["m_true"]
                k_true = int(case["n_delay_true_1based"]) - 1
                result = solve_joint(y, x, **solver_preset)
                acc_math, _ = best_phase_acc(result["m_est_hard"], truth)
                row = {"snr": snr, "seed": seed_start + i, "k_true": k_true,
                       "k_math": int(result["k_est"]), "acc_math": float(acc_math),
                       "sample_sha256": hashlib.sha256(y.tobytes() + x.tobytes() + truth.tobytes()).hexdigest()}
                signal = {"y": y, "x": x, "truth": truth, "m_math": result["m_est_hard"]}
                if model is not None:
                    k_cnn, delta = correct_window(model, device, y, x, result["k_est"])
                    window = y[k_cnn:k_cnn + len(x)]
                    modulation, _ = ls_expp_i(window, x, m_sign_init(window, x),
                        alpha_tv=A2_FINAL_PRESET["alpha_tv"],
                        outer_iterations=A2_FINAL_PRESET["ls_outer"],
                        inner_iterations=A2_FINAL_PRESET["ls_inner"])
                    hard = hard_quantize(modulation)
                    acc_cnn, _ = best_phase_acc(hard, truth)
                    row.update(k_cnn=int(k_cnn), delta=int(delta), acc_cnn=float(acc_cnn))
                    signal["m_cnn"] = hard
                current.append(row)
                records.append(row)
                if output:
                    signals.append(signal)
                    record_file.write(json.dumps(row) + "\n")
                    record_file.flush()
            message = f"SNR={snr:>3} dB math_acc={np.mean([r['acc_math'] for r in current]):.3f}%"
            if model is not None:
                message += f" cnn_acc={np.mean([r['acc_cnn'] for r in current]):.3f}%"
            print(message, flush=True)
    finally:
        if record_file:
            record_file.close()
    summary = {"provenance": provenance, "samples_per_snr": samples,
               "snrs": list(TEST_SNRS), "seed_start": seed_start, "seed_end": seed_start + samples - 1,
               "simulation_config": asdict(SimulationConfig()), "solver_preset": solver_preset,
               "checkpoint": str(checkpoint) if checkpoint else None,
               "checkpoint_sha256": sha256(checkpoint) if checkpoint else None,
               "device": str(device), "records": records,
               "per_snr": {str(snr): summarize_records([r for r in records if r["snr"] == snr]) for snr in TEST_SNRS},
               "pooled": summarize_records(records), "elapsed_seconds": time.monotonic() - started}
    if output:
        # Row order matches the JSON/JSONL; retain actual test signals and symbol estimates.
        signal_path = output.with_suffix(".signals.npz")
        np.savez_compressed(signal_path, **{key: np.stack([row[key] for row in signals]) for key in signals[0]})
        summary["signal_archive_sha256"] = sha256(signal_path)
        output.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        print("saved evaluation:", output, flush=True)
    print("pooled:", json.dumps(summary["pooled"]), flush=True)
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--samples", type=int, default=200)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--seed-start", type=int, default=9999)
    parser.add_argument("--output", type=Path, default=Path("results/evaluation.json"))
    parser.add_argument("--preset",choices=('historical','confirmed'),default='confirmed')
    args = parser.parse_args()
    run(args.samples, args.checkpoint, args.seed_start, args.output, preset=args.preset)


if __name__ == "__main__":
    main()
