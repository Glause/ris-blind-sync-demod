"""Repository command-line entry point."""
from pathlib import Path
import argparse
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))


def main():
    parser = argparse.ArgumentParser(description="RIS-AmBC blind synchronization and two-bit demodulation")
    commands = parser.add_subparsers(dest="command", required=True)

    demo = commands.add_parser("demo")
    demo.add_argument("--snr", type=float, default=0.0)
    demo.add_argument("--seed", type=int, default=42)
    demo.add_argument("--preset", choices=("confirmed","historical"), default="confirmed")

    evaluation = commands.add_parser("evaluate")
    evaluation.add_argument("--samples", type=int, default=200)
    evaluation.add_argument("--checkpoint", type=Path)
    evaluation.add_argument("--seed-start", type=int, default=9999)
    evaluation.add_argument("--output", type=Path, default=Path("results/evaluation.json"))
    evaluation.add_argument("--preset", choices=("confirmed","historical"), default="confirmed")

    training = commands.add_parser("train-cnn")
    training.add_argument("--output", type=Path, default=Path("checkpoints/cnn_delay_corrector.pth"))
    training.add_argument("--epochs", type=int, default=15)
    training.add_argument("--seed", type=int, default=0)
    training.add_argument("--dataset", type=Path)
    training.add_argument("--device", choices=("cpu", "cuda"))

    args = parser.parse_args()
    if args.command == "demo":
        from ris_blind_sync import SimulationConfig, generate_synthetic_case, A2_FINAL_PRESET, TAES_FINAL_PRESET, solve_joint
        from ris_blind_sync.solver.core import best_phase_acc
        case = generate_synthetic_case(SimulationConfig(snr_db=args.snr, seed=args.seed))
        result = solve_joint(case["y"], case["x"], **(TAES_FINAL_PRESET if args.preset=="confirmed" else A2_FINAL_PRESET))
        accuracy, _ = best_phase_acc(result["m_est_hard"], case["m_true"])
        print(f"true_delay={case['n_delay_true_1based']} estimated_delay={result['k_est'] + 1} "
              f"modulation_accuracy={accuracy:.3f}%")
    elif args.command == "evaluate":
        from ris_blind_sync.experiments.evaluate import run
        run(args.samples, args.checkpoint, args.seed_start, args.output, preset=args.preset)
    elif args.command == "train-cnn":
        from ris_blind_sync.learning.train import train
        train(args.output, args.epochs, args.seed, dataset=args.dataset, device=args.device)


if __name__ == "__main__":
    main()
