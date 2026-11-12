"""sandbox/plot_recovery.py -- single-frame recovery visualization (ref-aligned).

Style follows the two reference papers' experiment sections:
  ref2 (Guo, Homotopy)  Fig.3/4 : true PMJ phase drawn as red dash-dot, recovered overlaid
  ref1 (Deconvolution)  Fig.2/3/4 : convergence curve, recovered-vs-original, spectrum

Generates three PNGs into results/plots/:
  1. single_frame_recovery.png : (a) 2-bit phase true-vs-recovered (b) constellation (c) window alignment
  2. convergence_curve.png     : AM outer objective + window trajectory
  3. spectrum_timefreq.png     : (a) recovered modulation spectrum (b) received-signal spectrogram

Usage:  python sandbox/plot_recovery.py --snr 0 --seed 42
"""
import sys
import argparse
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from v2_expp_unfolding.config_v2 import V2Config
from v2_expp_unfolding.signal_model_v2 import generate_synthetic_case
from solve_window_v3_core import (build_sliding_matrix, stci_topk, expp_1d,
                                  m_sign_init)
from solve_window_v3_solver import solve_joint, sweep_candidates, A2_FINAL_PRESET

OUT = ROOT / "results" / "plots"
OUT.mkdir(parents=True, exist_ok=True)
FIG = ROOT / "manuscript" / "IEEE_TAES_regular_template_latex" / "figures"
FIG.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"font.family": "serif", "font.size": 9,
                     "axes.grid": True, "grid.alpha": .25})


def align_phase(m_hat, m_true):
    """Resolve the four-fold global phase ambiguity; return (phase, accuracy%)."""
    best_acc, best_ph = -1.0, 1
    for ph in (1, 1j, -1, -1j):
        acc = float(np.mean(np.abs(m_hat * ph - m_true) < 1e-3) * 100)
        if acc > best_acc:
            best_acc, best_ph = acc, ph
    return best_ph, best_acc


def am_history(y, x, kw):
    """Replay the AM outer loop (same logic as _solve_single) recording scores."""
    M = len(x)
    Y = build_sliding_matrix(y, M)
    gate_half = max(1, int(M * kw["gate_ratio"]))
    k_cur = stci_topk(Y, x, k=1)[0]
    m_cur = m_sign_init(Y[:, k_cur], x)
    rows = [(0, k_cur + 1, np.nan)]
    for it in range(kw["am_iter"]):
        _, k_raw = expp_1d(Y=Y, x=x, m=m_cur, k_center=k_cur,
                           gate_half=gate_half, n_iter=kw["expp_inner"])
        k_best, m_best, sc = sweep_candidates(
            Y=Y, x=x, m_cur=m_cur, k_raw=k_raw,
            search_half=kw["search_half"], alpha_tv=kw["alpha_tv"],
            ls_outer=kw["ls_outer"], ls_inner=kw["ls_inner"],
            top_k=kw["top_k"], w_coh=kw["w_coh"], w_ncoh=kw["w_ncoh"])
        rows.append((it + 1, k_best + 1, float(sc)))
        k_cur, m_cur = k_best, m_best
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--snr", type=float, default=0.0)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    cfg = V2Config(snr_db=args.snr, seed=args.seed)
    case = generate_synthetic_case(cfg)
    y, x, m_true = case["y"], case["x"], case["m_true"]
    M, N = case["M"], case["N"]
    k_true = case["n_delay_true_1based"] - 1
    t_us = np.arange(M) / M * cfg.tp * 1e6  # microseconds

    kw = dict(A2_FINAL_PRESET)
    res = solve_joint(y=y, x=x, verbose=False, **kw)
    k_est = res["k_est"]
    ph, acc = align_phase(res["m_est_hard"], m_true)
    m_hard = res["m_est_hard"] * ph
    m_cont = res["m_est_cont"] * ph
    err = abs(k_est - k_true)
    tag = f"SNR={args.snr:g} dB, seed={args.seed}"
    print(f"{tag}: k_true={k_true+1} k_est={k_est+1} err={err} m_acc={acc:.2f}%")

    # ---- Fig 1: single-frame recovery ----
    fig, axs = plt.subplots(1, 3, figsize=(13.5, 3.3))
    ax = axs[0]
    true_ph, hard_ph = np.angle(m_true), np.angle(m_hard)
    ax.step(t_us, true_ph, "r-.", where="mid", lw=1.1, label="True PMJ")
    ax.plot(t_us, hard_ph, "b.", ms=3.5, label="Recovered (hard)")
    wrong = np.abs(m_hard - m_true) > 1e-3
    ax.plot(t_us[wrong], hard_ph[wrong], "ko", ms=6, mfc="none",
            label=f"Errors ({int(wrong.sum())})")
    ax.set_yticks([-np.pi, -np.pi/2, 0, np.pi/2, np.pi],
                  [r"$-\pi$", r"$-\pi/2$", "0", r"$\pi/2$", r"$\pi$"])
    ax.set(xlabel=r"Time ($\mu$s)", ylabel="Phase (rad)",
           title=f"(a) 2-bit phase recovery (acc={acc:.1f}%)")
    ax.legend(fontsize=7, loc="lower right")

    ax = axs[1]
    ax.plot(m_cont.real, m_cont.imag, ".", color="#4a90d9", ms=9, alpha=.85,
            label="Recovered (continuous)")
    ideal = np.array([1, 1j, -1, -1j])
    ax.plot(ideal.real, ideal.imag, "rx", ms=12, mew=2, label="Ideal 2-bit")
    th = np.linspace(0, 2*np.pi, 300)
    ax.plot(np.cos(th), np.sin(th), "k:", lw=.6, alpha=.5)
    ax.axhline(0, color="k", lw=.4); ax.axvline(0, color="k", lw=.4)
    ax.set(xlabel="In-phase", ylabel="Quadrature", aspect="equal",
           title="(b) 2-bit constellation")
    ax.legend(fontsize=7, loc="upper left")

    ax = axs[2]
    ax.plot(np.arange(N), np.abs(y), color="#888", lw=.4, label="|received y[n]|")
    ax.axvspan(k_true, k_true + M, color="green", alpha=.18,
               label=f"True window (k={k_true+1})")
    ax.axvspan(k_est, k_est + M, color="red", alpha=.18,
               label=f"Est window (k={k_est+1})")
    ax.set(xlabel="Sample index n", ylabel="Magnitude",
           title=f"(c) Window alignment (err={err})")
    ax.legend(fontsize=7, loc="upper right")
    fig.suptitle(f"Single-frame recovery -- {tag}", y=1.03, fontsize=10.5)
    fig.tight_layout()
    fig.savefig(OUT / "single_frame_recovery.png", dpi=170, bbox_inches="tight")
    fig.savefig(FIG / "single_frame_recovery.eps", format="eps", bbox_inches="tight")
    plt.close(fig)

    # ---- Fig 2: convergence (ref1 Fig.2 style) ----
    rows = am_history(y, x, kw)
    its = [r[0] for r in rows if not np.isnan(r[2])]
    scs = [r[2] for r in rows if not np.isnan(r[2])]
    kall = [r[1] for r in rows]
    fig, ax = plt.subplots(figsize=(4.8, 3.3))
    ax.plot(its, scs, "o-", color="#d47a34", lw=1.5, label="AM objective (sweep score)")
    ax.set_xlabel("AM outer iteration"); ax.set_ylabel("Score")
    ax2 = ax.twinx(); ax2.grid(None)
    ax2.plot(range(len(kall)), kall, "s--", color="#7596b5", alpha=.8,
             label="Window k (1-based)")
    ax2.axhline(k_true + 1, color="green", ls=":", lw=1.2, label="True k")
    ax2.set_ylabel("Window position k")
    ax.set_title(f"Convergence -- {tag}", fontsize=10)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, fontsize=7, loc="lower right")
    fig.tight_layout()
    fig.savefig(OUT / "convergence_curve.png", dpi=170, bbox_inches="tight")
    fig.savefig(FIG / "convergence_curve.eps", format="eps", bbox_inches="tight")
    plt.close(fig)

    # ---- Fig 3: spectrum + time-frequency (ref1 Fig.4-6 style) ----
    fig, axs = plt.subplots(1, 2, figsize=(10.5, 3.5))
    ax = axs[0]
    Mt, Mh = np.fft.fft(m_true), np.fft.fft(m_hard)
    f = np.fft.fftfreq(M)
    mt = np.abs(Mt) / np.max(np.abs(Mt)); mh = np.abs(Mh) / np.max(np.abs(Mh))
    ax.plot(f, mt, "r-.", lw=1, label="True PMJ")
    ax.plot(f, mh, "b-", lw=.9, alpha=.85, label="Recovered")
    ax.set(xlabel="Normalized frequency", ylabel="Normalized |DFT|",
           title="(a) Recovered modulation spectrum")
    ax.legend(fontsize=7)

    ax = axs[1]
    rec = x * m_hard  # recovered modulated echo within the estimated window
    ax.specgram(np.real(rec), NFFT=64, noverlap=48, Fs=1, cmap="viridis", scale="dB")
    ax.set(xlabel="In-window sample", ylabel="Normalized frequency",
           title="(b) Recovered-signal spectrogram")
    fig.suptitle(f"Spectrum & time-frequency -- {tag}", y=1.03, fontsize=10.5)
    fig.tight_layout()
    fig.savefig(OUT / "spectrum_timefreq.png", dpi=170, bbox_inches="tight")
    fig.savefig(FIG / "spectrum_timefreq.eps", format="eps", bbox_inches="tight")
    plt.close(fig)

    print(f"Saved 3 PNGs -> {OUT}")


if __name__ == "__main__":
    main()
