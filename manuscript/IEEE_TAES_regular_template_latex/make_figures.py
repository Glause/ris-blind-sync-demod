import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path

out = Path(__file__).parent / "figures"
out.mkdir(exist_ok=True)
plt.rcParams.update({"font.family": "serif", "font.size": 9, "axes.grid": True, "grid.alpha": .25})

snr = np.array([-4, 0, 6])
methods = ["Python solver", "Burn-in", "XCorr refine", "Burn-in+XCorr"]
hit = np.array([[32.5, 90.0, 97.5], [25.0,57.5,65.0], [32.5,67.5,27.5], [25.0,42.5,20.0]])
acc = np.array([[55.88,89.89,98.12],[51.87,69.28,78.39],[55.97,76.17,56.02],[51.91,59.87,51.95]])
fig, ax = plt.subplots(1, 2, figsize=(7.0, 2.7))
for i, name in enumerate(methods):
    ax[0].plot(snr, hit[i], "o-", label=name)
    ax[1].plot(snr, acc[i], "o-", label=name)
ax[0].set(xlabel="SNR (dB)", ylabel="Window hit rate (%)", xticks=snr)
ax[1].set(xlabel="SNR (dB)", ylabel="Modulation accuracy (%)", xticks=snr)
ax[1].legend(fontsize=7, loc="lower right")
fig.tight_layout()
fig.savefig(out / "method_comparison.eps", format="eps", bbox_inches="tight")
plt.close(fig)

snr2 = np.array([-4, -2, 0, 2, 4, 6])
acc2 = np.array([47.32, 62.46, 88.40, 97.02, 98.38, 99.35])
acc3 = np.array([55.88, 65.80, 89.89, 94.79, 97.54, 98.12])
fig, ax = plt.subplots(figsize=(4.1, 2.8))
ax.plot(snr2, acc2, "s--", label="200-trial Monte Carlo")
ax.plot(snr2, acc3, "o-", label="40-trial comparison set")
ax.set(xlabel="SNR (dB)", ylabel="Modulation accuracy (%)", xticks=snr2)
ax.set_ylim(35, 103)
ax.legend(fontsize=7)
fig.tight_layout()
fig.savefig(out / "snr_robustness.eps", format="eps", bbox_inches="tight")
plt.close(fig)

x = np.arange(3)
mae = np.array([3.475, 0.625, .125])
hit2 = np.array([32.5, 90.0, 97.5])
labels = ["-4 dB", "0 dB", "6 dB"]
fig, ax = plt.subplots(figsize=(4.1, 2.8))
ax2 = ax.twinx()
ax.bar(x-.18, mae, width=.36, color="#4472a8", label="Window MAE")
ax2.bar(x+.18, hit2, width=.36, color="#d47a34", label="Window hit")
ax.set_ylabel("Window MAE (samples)")
ax2.set_ylabel("Window hit rate (%)")
ax.set_xticks(x, labels)
ax2.set_ylim(0, 110)
handles, labels2 = ax.get_legend_handles_labels()
handles2, labels3 = ax2.get_legend_handles_labels()
ax.legend(handles+handles2, labels2+labels3, fontsize=7, loc="upper left")
fig.tight_layout()
fig.savefig(out / "window_metrics.eps", format="eps", bbox_inches="tight")
plt.close(fig)
