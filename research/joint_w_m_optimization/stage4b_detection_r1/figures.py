"""Stage 4B-R1 Task D: IEEE SPL double-column figures from the offline analyses.

All figures are built from the stored analysis / stratified / comparison results (no
re-running of the experiment).  Rendered with the Agg backend to PDF (vector, for the
paper) and PNG (preview).  Sizes target IEEE SPL: single column ~3.5 in, double column
~7.16 in, font ~8 pt.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from ..stage4_detection_r1.baselines import DETECTOR_NAMES

__all__ = ["make_figures"]

OUT = Path(__file__).resolve().parent / "results" / "figures"
SNRS = [-4.0, -2.0, 0.0, 2.0, 4.0, 8.0]
MODES = ("uniform_short", "uniform_medium", "uniform_long",
         "nonuniform", "random_blocks", "samplewise")
MODE_LABEL = {"uniform_short": "uniform q=2", "uniform_medium": "uniform q=4",
              "uniform_long": "uniform q=8", "nonuniform": "nonuniform",
              "random_blocks": "random blocks", "samplewise": "samplewise"}
DET_LABEL = {"glrt_T": "GLRT-T (proposed)", "matched_filter": "LFM matched filter",
             "energy_detector": "energy detector", "glrt_rho": "GLRT-rho",
             "genie_phase_aware": "genie-aided"}
COLOR = {"glrt_T": "#d62728", "matched_filter": "#1f77b4",
         "energy_detector": "#2ca02c", "glrt_rho": "#ff7f0e",
         "genie_phase_aware": "#7f7f7f"}


def _style():
    plt.rcParams.update({"font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8,
                         "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
                         "figure.dpi": 150, "savefig.dpi": 300, "axes.grid": True,
                         "grid.alpha": 0.3, "lines.markersize": 4})


def _save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(OUT / f"{name}.png", bbox_inches="tight")
    plt.close(fig)
    return str(OUT / f"{name}.pdf")


def _pd_curve(stored, gk, det, snrs):
    g = stored["geometries"][gk]
    return [g["p_d"][det]["0.05"][str(s)]["p_d"] for s in snrs]


def fig_pd_snr(stored):
    _style()
    geoms = list(stored["geometries"].keys())
    fig, axes = plt.subplots(2, 3, figsize=(7.16, 4.2), sharex=True, sharey=True)
    for ax, gk in zip(axes.ravel(), geoms):
        for det in ("glrt_T", "matched_filter", "energy_detector"):
            ax.plot(SNRS, _pd_curve(stored, gk, det, SNRS), "o-",
                    color=COLOR[det], label=DET_LABEL[det])
        ax.set_title(gk.replace("_", ", "))
        ax.set_ylim(-0.02, 1.02)
        ax.set_xlabel("SNR (dB)")
    axes[0, 0].set_ylabel("$P_D$ (target $P_{FA}=0.05$)")
    axes[1, 0].set_ylabel("$P_D$ (target $P_{FA}=0.05$)")
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, -0.02))
    fig.suptitle("Detection probability vs SNR (frozen thresholds, same H1 records)", y=1.0)
    fig.tight_layout()
    return _save(fig, "fig1_pd_snr")


def fig_mode_detection(stratified):
    _style()
    fig, axes = plt.subplots(1, 2, figsize=(7.16, 3.0))
    for ax, gk in zip(axes, ("M16_N80", "M32_N160")):
        for mode in MODES:
            ys = [stratified["strata"][gk][str(s)][mode]["detection"]["glrt_T"]["p_d"]
                  for s in SNRS]
            ax.plot(SNRS, ys, "o-", label=MODE_LABEL[mode])
        ax.set_title(f"GLRT-T $P_D$ by mode — {gk.replace('_', ', ')}")
        ax.set_xlabel("SNR (dB)")
        ax.set_ylim(-0.02, 1.02)
    axes[0].set_ylabel("$P_D$ (target $P_{FA}=0.05$)")
    axes[0].legend(frameon=False, fontsize=6.5, ncol=2)
    fig.suptitle("Modulation-mode stratification (descriptive; 60 / 250 records per cell)", y=1.02)
    fig.tight_layout()
    return _save(fig, "fig2_mode_detection")


def fig_mode_recovery(stratified):
    _style()
    fig, axes = plt.subplots(1, 2, figsize=(7.16, 3.0))
    gk = "M32_N160"
    x = np.arange(len(MODES))
    for ax, snr, title in ((axes[0], 0.0, "0 dB"), (axes[1], 8.0, "+8 dB")):
        ser = [stratified["strata"][gk][str(snr)][m]["recovery_glrt_T"]["mean_ser_gauge_aligned"]
               for m in MODES]
        wf = [stratified["strata"][gk][str(snr)][m]["recovery_glrt_T"]["whole_frame_recovery_rate"]
              for m in MODES]
        ax.bar(x - 0.2, ser, 0.4, label="gauge-aligned SER", color="#1f77b4")
        ax.bar(x + 0.2, wf, 0.4, label="whole-frame recovery", color="#d62728")
        ax.set_xticks(x)
        ax.set_xticklabels([MODE_LABEL[m] for m in MODES], rotation=30, ha="right", fontsize=6.5)
        ax.set_title(f"{gk.replace('_', ', ')} — {title}")
        ax.set_ylim(0, 1.0)
    axes[0].set_ylabel("rate")
    axes[0].legend(frameon=False, fontsize=7)
    fig.suptitle("Recovery by modulation mode (GLRT-T, unconditional)", y=1.02)
    fig.tight_layout()
    return _save(fig, "fig3_mode_recovery")


def fig_detection_vs_recovery(stored):
    _style()
    fig, ax = plt.subplots(figsize=(3.5, 3.2))
    for gk, g in stored["geometries"].items():
        for snr in SNRS:
            pd = g["p_d"]["glrt_T"]["0.05"][str(snr)]["p_d"]
            wf = g["recovery"][str(snr)]["whole_frame_recovery_rate"]
            ax.scatter(pd, wf, s=18, color=COLOR["glrt_T"], alpha=0.7)
    ax.plot([0, 1], [0, 1], "k--", lw=0.7, alpha=0.5)
    ax.set_xlabel("GLRT-T $P_D$ (target $P_{FA}=0.05$)")
    ax.set_ylabel("whole-frame recovery rate")
    ax.set_title("Detection $\\neq$ demodulation")
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-0.02, 1.02)
    fig.tight_layout()
    return _save(fig, "fig4_detection_vs_recovery")


def fig_paired_energy(comparisons):
    _style()
    fam = comparisons["families"]["glrt_T_vs_energy_detector"]
    rows = fam["rows"]
    fig, ax = plt.subplots(figsize=(7.16, 4.6))
    ylabels = []
    for i, r in enumerate(rows):
        y = len(rows) - 1 - i
        diff = r["p_d_diff"]
        lo, hi = r["ci_newcombe"]
        sig = r["significant_holm"]
        ax.errorbar(diff, y, xerr=[[diff - lo], [hi - diff]], fmt="o",
                    color=("#d62728" if sig else "#1f77b4"), capsize=2, markersize=3, lw=0.9)
        ylabels.append((y, f"{r['geometry'].replace('_', ',')} / {r['snr']:+.0f} dB"))
    ax.axvline(0, color="k", lw=0.8)
    ax.set_yticks([y for y, _ in ylabels])
    ax.set_yticklabels([t for _, t in ylabels], fontsize=6)
    ax.set_xlabel("paired $P_D$ difference (GLRT-T $-$ energy), Newcombe Method-10 95% score CI")
    ax.set_title(f"GLRT-T vs energy detector — {fam['n_significant_holm']}/{fam['n_comparisons']} "
                 f"significant after Holm")
    ax.set_xlim(-0.12, 0.12)
    from matplotlib.lines import Line2D
    handles = [Line2D([0], [0], marker="o", color="#d62728", lw=0.9, markersize=4,
                      label="significant after Holm (36-cell family)"),
               Line2D([0], [0], marker="o", color="#1f77b4", lw=0.9, markersize=4,
                      label="not rejected"),
               Line2D([0], [0], color="k", lw=0.8, label="zero difference")]
    ax.legend(handles=handles, loc="lower right", frameon=False, fontsize=6.5)
    fig.tight_layout()
    return _save(fig, "fig5_paired_energy")


def make_figures(stored, stratified, comparisons) -> dict:
    return {
        "fig1_pd_snr": fig_pd_snr(stored),
        "fig2_mode_detection": fig_mode_detection(stratified),
        "fig3_mode_recovery": fig_mode_recovery(stratified),
        "fig4_detection_vs_recovery": fig_detection_vs_recovery(stored),
        "fig5_paired_energy": fig_paired_energy(comparisons),
    }