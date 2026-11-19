"""Run from the repository root with PYTHONPATH=src and OPENBLAS_NUM_THREADS=1."""
import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from ris_blind_sync import SimulationConfig, TAES_FINAL_PRESET, generate_synthetic_case, solve_joint
from ris_blind_sync.solver.core import best_phase_acc, hard_quantize, ls_expp_i, m_sign_init


def evaluate_seed(seed):
    case = generate_synthetic_case(SimulationConfig(seed=seed, snr_db=0.0))
    x = case["x"]
    length = len(x)
    delay = case["n_delay_true_1based"] - 1
    window = slice(delay, delay + length)
    noise = case["y"].copy()
    noise[window] -= x * case["m_true"]
    symbol_rng, duration_rng = (np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(2))
    symbols = np.array([1, 1j, -1, -1j])[symbol_rng.integers(4, size=length)]
    jitter = duration_rng.integers(10, 31, size=length)
    rows = []
    for holding, duration in [("10", 10), ("20", 20), ("40", 40), ("jitter", jitter)]:
        truth = np.repeat(symbols, duration)[:length]
        for snr in [-4, -2]:
            y = noise.copy()
            y[window] += 10 ** (snr / 20) * x * truth
            result = solve_joint(y, x, **TAES_FINAL_PRESET)
            aligned, _ = ls_expp_i(y[window], x, m_sign_init(y[window], x),
                                  TAES_FINAL_PRESET["alpha_tv"], TAES_FINAL_PRESET["ls_outer"],
                                  TAES_FINAL_PRESET["ls_inner"])
            rows.append(dict(seed=seed, snr_db=snr, holding=holding, true_delay=delay,
                             estimated_delay=result["k_est"], hit=int(delay == result["k_est"]),
                             accuracy=best_phase_acc(result["m_est_hard"], truth)[0],
                             true_window_accuracy=best_phase_acc(hard_quantize(aligned), truth)[0]))
    return rows


def summarize(rows):
    """Print manuscript estimates and paired accuracy differences from the 20-sample hold."""
    by_condition = {}
    for row in rows:
        key = (int(row["snr_db"]), row["holding"])
        seed = int(row["seed"])
        condition = by_condition.setdefault(key, {})
        if seed in condition:
            raise ValueError(f"Duplicate record {key}, seed {seed}")
        condition[seed] = [100 * int(row["hit"]), float(row["accuracy"]), float(row["true_window_accuracy"])]
    seeds = range(26111900, 26112000)
    weights = np.random.default_rng(1729).multinomial(len(seeds), np.full(len(seeds), 1 / len(seeds)), size=10000)
    print("SNR  hold    hit%  accuracy%  aligned%  accuracy difference [95% interval], pp")
    for snr in [-4, -2]:
        control = np.array([by_condition[snr, "20"][seed][1] for seed in seeds])
        for hold in ["10", "20", "40", "jitter"]:
            values = np.array([by_condition[snr, hold][seed] for seed in seeds])
            delta = values[:, 1] - control
            low, high = np.quantile(weights @ delta / len(seeds), [.025, .975])
            hit, accuracy, aligned = values.mean(axis=0)
            print(f"{snr:3} {hold:6} {hit:5.1f} {accuracy:9.2f} {aligned:9.2f} "
                  f"{delta.mean():+6.2f} [{low:+.2f}, {high:+.2f}]")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summarize-only", action="store_true", help="Read the saved per-record CSV.")
    args = parser.parse_args()
    output = Path(__file__).with_name("holding_records.csv")
    if args.summarize_only:
        with output.open() as stream:
            rows = list(csv.DictReader(stream))
    else:
        with ProcessPoolExecutor(max_workers=4) as pool:
            rows = [row for group in pool.map(evaluate_seed, range(26111900, 26112000)) for row in group]
        with output.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
    summarize(rows)
