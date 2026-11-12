"""Unified command-line entry point for the signal-recovery project."""
from __future__ import annotations

import argparse
import runpy
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
sys.path.insert(0, str(SRC))


def run_math(args):
    from run_solver_v3 import run_demo, run_eval

    if args.samples:
        run_eval(num_samples=args.samples, search_half=args.search_half)
    else:
        run_demo(snr_db=args.snr, seed=args.seed)


def run_v2():
    from run_v2_optimization import main as run

    run()


def run_comparisons():
    for script in ("compare_baselines.py", "ablation_v3.py", "test_matlab_port.py"):
        path = SRC / "experiments" / script
        print(f"\n=== {script} ===", flush=True)
        runpy.run_path(str(path), run_name="__main__")


def run_cnn(args):
    script = SRC / "experiments" / ("train_cnn1d_v3.py" if args.train else "test_cnn_e2e.py")
    runpy.run_path(str(script), run_name="__main__")


def run_mlp():
    runpy.run_path(str(SRC / "experiments" / "train_window_net_v3.py"), run_name="__main__")


def run_unfolding():
    runpy.run_path(str(SRC / "train_unfolding_v2.py"), run_name="__main__")


def run_plots():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    out = ROOT / "results" / "plots"
    out.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "serif", "font.size": 9, "axes.grid": True, "grid.alpha": .25})

    snr = np.array([-4, 0, 6])
    names = ["Unmodulated MF", "STCI + LS", "V2 math", "Candidate search", "Oracle window"]
    acc = np.array([[np.nan, np.nan, np.nan], [52.09, 60.91, 81.07],
                    [51.73, 61.05, 81.41], [55.88, 89.89, 98.12],
                    [80.27, 96.38, 99.72]])
    hit = np.array([[10, 5, 5], [12.5, 17.5, 42.5], [12.5, 17.5, 42.5],
                    [32.5, 90.0, 97.5], [100, 100, 100]])
    fig, ax = plt.subplots(1, 2, figsize=(7.0, 2.8))
    for i, name in enumerate(names):
        ax[0].plot(snr, acc[i], marker="o", label=name)
        ax[1].plot(snr, hit[i], marker="o", label=name)
    ax[0].set(xlabel="SNR (dB)", ylabel="Modulation accuracy (%)", xticks=snr, ylim=(0, 105))
    ax[1].set(xlabel="SNR (dB)", ylabel="Window hit rate (%)", xticks=snr, ylim=(0, 105))
    ax[1].legend(fontsize=7, loc="lower right")
    fig.tight_layout()
    fig.savefig(out / "baseline_comparison.eps", format="eps", bbox_inches="tight")
    plt.close(fig)

    methods = ["Candidate search", "Burn-in", "XCorr", "Burn-in + XCorr"]
    modulation = np.array([[55.88, 89.89, 98.12], [51.87, 69.28, 78.39],
                           [55.97, 76.17, 56.02], [51.91, 59.87, 51.95]])
    fig, ax = plt.subplots(figsize=(4.3, 2.9))
    for i, name in enumerate(methods):
        ax.plot(snr, modulation[i], marker="o", label=name)
    ax.set(xlabel="SNR (dB)", ylabel="Modulation accuracy (%)", xticks=snr, ylim=(35, 103))
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out / "matlab_heuristics.eps", format="eps", bbox_inches="tight")
    plt.close(fig)

    mae = np.array([[12.55, 12.25, 11.70], [2.90, 1.75, .725],
                    [2.90, 1.75, .725], [3.475, 0.625, .125],
                    [0.0, 0.0, 0.0]])
    fig, ax = plt.subplots(figsize=(4.3, 2.9))
    for i, name in enumerate(names):
        ax.plot(snr, mae[i], marker="o", label=name)
    ax.set(xlabel="SNR (dB)", ylabel="Window MAE (samples)", xticks=snr)
    ax.set_yscale("symlog", linthresh=.1)
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out / "window_mae_comparison.eps", format="eps", bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(4.3, 2.9))
    for i, name in enumerate(names[1:]):
        ax.plot(snr, acc[i + 1], marker="o", label=name)
    ax.set(xlabel="SNR (dB)", ylabel="Modulation accuracy (%)", xticks=snr, ylim=(40, 103))
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out / "oracle_gap.eps", format="eps", bbox_inches="tight")
    plt.close(fig)

    runtime = np.array([8.81, 35.47, 39.14, 253.51, 146.28, 5.99])
    runtime_names = ["Matched filter", "STCI", "STCI + LS", "V2 math", "Candidate search", "Oracle window"]
    fig, ax = plt.subplots(figsize=(5.0, 2.9))
    ax.bar(np.arange(len(runtime)), runtime, color=["#8aa6c1", "#8aa6c1", "#7596b5", "#9b8ac4", "#d47a34", "#999999"])
    ax.set_ylabel("Mean CPU time (ms/record)")
    ax.set_xticks(np.arange(len(runtime)), runtime_names, rotation=20, ha="right")
    fig.tight_layout()
    fig.savefig(out / "runtime_comparison.eps", format="eps", bbox_inches="tight")
    plt.close(fig)

    configs = ["S1 K3", "S1 K8", "S3 K3", "S3 K8"]
    acc_ablation = np.array([[58.80, 75.15], [55.88, 89.89],
                             [58.80, 75.15], [55.88, 89.89]])
    time_ablation = np.array([[96.5, 97.2], [144.7, 146.2],
                              [216.1, 216.6], [367.1, 433.6]])
    fig, ax = plt.subplots(1, 2, figsize=(7.0, 2.8))
    xx = np.arange(len(configs))
    ax[0].bar(xx - .18, acc_ablation[:, 0], .36, label="-4 dB")
    ax[0].bar(xx + .18, acc_ablation[:, 1], .36, label="0 dB")
    ax[0].set(ylabel="Modulation accuracy (%)", xticks=xx, xticklabels=configs)
    ax[1].bar(xx - .18, time_ablation[:, 0], .36, label="-4 dB")
    ax[1].bar(xx + .18, time_ablation[:, 1], .36, label="0 dB")
    ax[1].set(ylabel="Runtime (ms/record)", xticks=xx, xticklabels=configs)
    ax[0].legend(fontsize=7)
    ax[1].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out / "search_ablation.eps", format="eps", bbox_inches="tight")
    plt.close(fig)
    import shutil
    paper_figures = ROOT / "manuscript" / "IEEE_TAES_regular_template_latex" / "figures"
    paper_figures.mkdir(parents=True, exist_ok=True)
    for figure in out.glob("*.eps"):
        shutil.copy2(figure, paper_figures / figure.name)
    print(f"EPS comparison figures saved to {out} and copied to {paper_figures}")


def main():
    parser = argparse.ArgumentParser(description="Unified solver, baseline comparison, and plotting entry point")
    parser.add_argument("--task", choices=("demo", "math", "v2", "compare", "cnn", "cnn-train", "mlp", "unfold", "plots", "all"), default="demo")
    parser.add_argument("--snr", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--samples", type=int, default=0, help="Per-SNR Monte Carlo samples; 0 runs one demo")
    parser.add_argument("--search-half", type=int, default=8)
    args = parser.parse_args()

    if args.task in ("demo", "math"):
        run_math(args)
    elif args.task == "v2":
        run_v2()
    elif args.task == "compare":
        run_comparisons()
        run_plots()
    elif args.task == "cnn":
        run_cnn(args)
    elif args.task == "cnn-train":
        args.train = True
        run_cnn(args)
    elif args.task == "mlp":
        run_mlp()
    elif args.task == "unfold":
        run_unfolding()
    elif args.task == "plots":
        run_plots()
    elif args.task == "all":
        run_math(args)
        run_v2()
        run_comparisons()
        weights = ROOT / "checkpoints_dk" / "cnn1d_v1.pth"
        if weights.exists():
            run_cnn(args)
        else:
            print("CNN end-to-end skipped: train with --task cnn-train first (weights missing).")
        run_plots()


if __name__ == "__main__":
    main()
