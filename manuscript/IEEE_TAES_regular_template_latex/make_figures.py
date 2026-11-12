from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np

OUT = Path(__file__).resolve().parent / "figures"
OUT.mkdir(parents=True, exist_ok=True)
SNR = np.array([-4, -2, 0, 2, 4, 6])
MATH = np.array([47.321875, 62.4640625, 88.3984375, 97.0171875, 98.3765625, 99.35])
CNN = np.array([67.9765625, 81.8140625, 94.475, 97.4015625, 99.046875, 99.6703125])
MATH_CI = np.array([[44.5091,50.1736],[58.6604,66.3082],[85.4484,90.9189],[95.9655,97.9594],[97.3718,99.0750],[98.6859,99.7047]])
CNN_CI = np.array([[64.6980,70.9448],[79.0891,84.4362],[93.1808,95.5282],[96.5530,98.0188],[98.9718,99.1204],[99.6250,99.7125]])
HIT = np.array([16.5,38.5,86.5,98.5,99.0,99.5])
MAE = np.array([3.93,2.45,0.625,0.14,0.06,0.025])

plt.rcParams.update({"font.family":"serif", "font.size":9, "axes.labelsize":9,
                     "axes.titlesize":10, "legend.fontsize":8,
                     "xtick.labelsize":8, "ytick.labelsize":8,
                     "axes.spines.top":False, "axes.spines.right":False,
                     "savefig.bbox":"tight"})
def save(fig, name):
    fig.savefig(OUT / (name + ".pdf"))
    fig.savefig(OUT / (name + ".eps"))
    plt.close(fig)

fig, ax = plt.subplots(figsize=(5.0,3.2))
ax.plot(SNR,MATH,"o-",lw=1.8,ms=5,label="Mathematical solver")
ax.plot(SNR,CNN,"s-",lw=1.8,ms=5,label="Mathematical solver + CNN")
ax.set(xlabel="SNR (dB)",ylabel="Modulation accuracy (%)",xticks=SNR,ylim=(35,102))
ax.grid(True,alpha=.25); ax.legend(frameon=False,loc="lower right")
save(fig,"modulation_accuracy_vs_snr")

fig, ax = plt.subplots(figsize=(5.2,3.3))
ax.errorbar(SNR,MATH,yerr=np.vstack((MATH-MATH_CI[:,0],MATH_CI[:,1]-MATH)),fmt="o-",capsize=3,lw=1.5,label="Mathematical solver")
ax.errorbar(SNR,CNN,yerr=np.vstack((CNN-CNN_CI[:,0],CNN_CI[:,1]-CNN)),fmt="s-",capsize=3,lw=1.5,label="Solver + CNN")
ax.set(xlabel="SNR (dB)",ylabel="Modulation accuracy (%)",xticks=SNR,ylim=(35,102))
ax.grid(True,alpha=.25); ax.legend(frameon=False,loc="lower right")
save(fig,"marginal_bootstrap_intervals")

fig, ax1 = plt.subplots(figsize=(5.0,3.2))
ax1.plot(SNR,HIT,"o-",lw=1.8,label="Exact-window hit rate")
ax1.set(xlabel="SNR (dB)",ylabel="Exact-window hit rate (%)",xticks=SNR,ylim=(0,105)); ax1.grid(True,alpha=.25)
ax2=ax1.twinx(); ax2.plot(SNR,MAE,"s--",lw=1.5,label="Window MAE"); ax2.set_ylabel("Window MAE (samples)")
lines=ax1.get_lines()+ax2.get_lines(); ax1.legend(lines,[v.get_label() for v in lines],frameon=False,loc="center right")
save(fig,"synchronization_diagnostics")
print("Publication figures saved to", OUT)
