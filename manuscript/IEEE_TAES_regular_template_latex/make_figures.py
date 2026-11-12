"""Generate single-column TAES vector figures directly from reproduced results."""
import argparse
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
DEFAULT_RESULTS = ROOT / "results/reproduction_20261112/evaluation.json"
plt.rcParams.update({
    "font.family": "serif", "font.size": 8, "axes.labelsize": 8,
    "legend.fontsize": 7, "xtick.labelsize": 7, "ytick.labelsize": 7,
    "axes.spines.top": False, "axes.spines.right": False,
    "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.dpi": 300,
})
COLORS = ("#0072B2", "#D55E00")
METHODS = (("math", "Mathematical", "o-"), ("cnn", "With CNN", "s--"))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", type=Path, default=DEFAULT_RESULTS)
    parser.add_argument("--output-dir", type=Path, default=HERE / "figures")
    args = parser.parse_args()
    data = json.loads(args.results.read_text())
    snrs = np.asarray(data["snrs"])
    if data["samples_per_snr"] != 200 or data["snrs"] != [-4, -2, 0, 2, 4, 6]:
        raise ValueError("Publication figures require the frozen six-SNR, 200-record protocol.")
    if not data["checkpoint_sha256"]:
        raise ValueError("A reproduced CNN comparison is required.")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    manifest = {"results_sha256": hashlib.sha256(args.results.read_bytes()).hexdigest(),
                "checkpoint_sha256": data["checkpoint_sha256"],
                "matplotlib": matplotlib.__version__, "figures": {}}

    def values(method, key):
        return np.asarray([data["per_snr"][str(snr)][method][key] for snr in snrs])

    def save(fig, name):
        fig.canvas.draw()
        manifest["figures"][name] = {"size_inches": fig.get_size_inches().tolist(),
                                      "artifacts": {}}
        for suffix in ("pdf", "eps", "png"):
            path = args.output_dir / f"{name}.{suffix}"
            fig.savefig(path, facecolor="white")
            manifest["figures"][name]["artifacts"][suffix] = hashlib.sha256(path.read_bytes()).hexdigest()
        plt.close(fig)

    fig, ax = plt.subplots(figsize=(3.45, 2.45), layout="constrained")
    for color, (method, label, style) in zip(COLORS, METHODS):
        point = values(method, "modulation_accuracy_percent")
        interval = np.asarray([data["per_snr"][str(snr)][method]["marginal_bootstrap"]["modulation_accuracy_percent"]["ci95"] for snr in snrs])
        ax.errorbar(snrs, point, yerr=np.abs(interval.T - point), fmt=style,
                    color=color, lw=1.2, ms=3.5, capsize=2, label=label)
    ax.set(xlabel="SNR (dB)", ylabel="Modulation accuracy (%)", xticks=snrs, ylim=(25, 102))
    ax.grid(True, color="0.87", lw=.5)
    ax.legend(frameon=False, loc="lower right")
    save(fig, "modulation_accuracy_vs_snr")

    fig, axes = plt.subplots(2, 1, figsize=(3.45, 3.4), sharex=True, layout="constrained")
    for color, (method, label, style) in zip(COLORS, METHODS):
        axes[0].plot(snrs, values(method, "hit_rate_percent"), style, color=color, lw=1.2, ms=3.5, label=label)
        axes[1].plot(snrs, values(method, "delay_mae"), style, color=color, lw=1.2, ms=3.5)
    axes[0].set(ylabel="Exact-delay hit rate (%)", ylim=(0, 105))
    axes[0].legend(frameon=False, loc="lower right")
    axes[1].set(xlabel="SNR (dB)", ylabel="Delay MAE (samples)", xticks=snrs, ylim=(0, None))
    for ax in axes:
        ax.grid(True, color="0.87", lw=.5)
    save(fig, "synchronization_diagnostics")

    fig, ax = plt.subplots(figsize=(3.45, 2.45), layout="constrained")
    differences = [data["per_snr"][str(snr)]["paired_difference"]["modulation_accuracy_percent"] for snr in snrs]
    point = np.asarray([row["mean_difference"] for row in differences])
    interval = np.asarray([row["ci95"] for row in differences])
    ax.axhline(0, color="0.35", lw=.8)
    ax.errorbar(snrs, point, yerr=np.abs(interval.T - point), fmt="o-", color=COLORS[0], lw=1.2, ms=3.5, capsize=3)
    ax.set(xlabel="SNR (dB)", ylabel="Accuracy gain (percentage points)", xticks=snrs)
    ax.grid(True, color="0.87", lw=.5)
    save(fig, "paired_bootstrap_differences")
    (args.output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print("Publication figures saved to", args.output_dir)


if __name__ == "__main__":
    main()
