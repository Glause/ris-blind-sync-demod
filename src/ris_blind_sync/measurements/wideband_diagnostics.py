"""Export diagnostics for a completed measured wideband receive run."""

import hashlib
import json

import numpy as np
import matplotlib.pyplot as plt

from ris_blind_sync.experiments.plotting import experiment_style
from ris_blind_sync.solver.potts import Q


PHASE_LABELS = ("$0$", r"$\pi/2$", r"$\pi$", r"$3\pi/2$")


def save_diagnostics(path, options, sample_rate, reference, y, summary, estimate, raw, after):
    """Save plots and numeric arrays without refitting any candidate."""
    lag = estimate["estimated_lag"]
    decimated = estimate["decimated_states"]
    expanded = estimate["expanded_states"]
    gain = estimate["estimated_gain"]
    prefix = f"estimated_phase_{path.stem}_p{summary['budget']}"
    figures = {}

    def save(fig, name):
        filename = f"{prefix}_{name}.pdf"
        fig.savefig(options.output / filename, dpi=240)
        plt.close(fig)
        figures[name] = filename

    plt.rcParams.update(experiment_style(options.font_dir))
    for states, start, name, subtitle, xlabel in (
        (decimated, 0, "decimated", "Decimated processing grid", "Sample index within fitted window"),
        (expanded, lag, "expanded", "Piecewise-constant mapping onto the original I/Q grid",
         "Original sample index from record start"),
    ):
        fig, ax = plt.subplots(figsize=(10, 2.9), layout="constrained")
        ax.stairs(states, start + np.arange(len(states) + 1), baseline=None, linewidth=.75)
        ax.set(xlim=(start, start + len(states)), ylim=(-.28, 3.28), xlabel=xlabel,
               ylabel="QPSK phase", title=subtitle)
        ax.set_yticks(range(len(Q)), PHASE_LABELS)
        ax.ticklabel_format(axis="x", style="plain", useOffset=False)
        fig.suptitle("Estimated QPSK phase sequence")
        save(fig, name)

    fig, (occupancy, dwell) = plt.subplots(1, 2, figsize=(9, 3.3), layout="constrained")
    occupancy.bar(range(len(Q)), 100 * estimate["decimated_occupancy_ratio"])
    occupancy.set_xticks(range(len(Q)), PHASE_LABELS)
    occupancy.set(xlabel="Estimated QPSK phase", ylabel="Decimated samples (%)", title="State occupancy")
    lengths, counts = np.unique(estimate["dwell_lengths_decimated"], return_counts=True)
    dwell.bar(lengths, counts, width=.8)
    dwell.set(yscale="log", xlabel="Run length (decimated samples)", ylabel="Estimated runs",
              title="Dwell-length distribution")
    save(fig, "state_statistics")

    dechirped = y[lag:lag + len(reference)] * reference.conj()
    fig, axes = plt.subplots(1, 2, figsize=(9, 4), layout="constrained")
    for ax, iq, title in zip(
        axes, (dechirped, estimate["dechirped_decimated"]), ("Original I/Q grid", "Decimated fit grid")
    ):
        density = ax.hexbin(iq.real, iq.imag, gridsize=90, bins="log", mincnt=1, rasterized=True)
        ax.set(xlabel="In phase (I)", ylabel="Quadrature (Q)", aspect="equal", title=title)
        fig.colorbar(density, ax=ax, label="Samples per bin", shrink=.77)
    axes[1].scatter((gain * Q).real, (gain * Q).imag, marker="+", c="white",
                    linewidths=1.3, label="Fitted QPSK centers")
    axes[1].legend(loc="upper right", fontsize=8)
    fig.suptitle("Measured I/Q after dechirping at the estimated lag")
    save(fig, "dechirped_iq")

    magnitude_reference = raw[summary["raw_peak_lag"]]
    fig, ax = plt.subplots(figsize=(10, 4.3), layout="constrained")
    inset = ax.inset_axes([.12, .50, .38, .42])
    lower = max(0, min(summary["raw_peak_lag"], lag) - 100)
    upper = min(len(raw), max(summary["raw_peak_lag"], lag) + 101)
    top_db = max(5, 20 * np.log10(after.max() / magnitude_reference) + 3)
    for curve, title, color in ((raw, "Before compensation", "#a64b36"),
                               (after, "After compensation", "#006c91")):
        levels = 20 * np.log10(np.maximum(curve / magnitude_reference, np.finfo(float).tiny))
        ax.plot(levels, label=title, color=color, lw=.85, rasterized=True)
        inset.plot(np.arange(lower, upper), levels[lower:upper], color=color, lw=.8)
    for panel in (ax, inset):
        panel.axvline(lag, color="#4c4c4c", ls=":", lw=.9, label="Estimated lag")
        panel.ticklabel_format(axis="x", style="plain", useOffset=False)
    inset.set(xlim=(lower, upper - 1), ylim=(-55, top_db))
    ax.set(xlim=(0, len(raw) - 1), ylim=(-80, top_db),
           xlabel="Valid correlation lag (original samples)",
           ylabel="Magnitude relative to uncompensated peak (dB)",
           title="Pulse compression from the same receive run")
    ax.legend(loc="upper right")
    save(fig, "compression")

    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    arrays_name = f"{prefix}.npz"
    np.savez_compressed(
        options.output / arrays_name, **estimate,
        phase_radians=np.arange(len(Q)) * (np.pi / 2),
        compression_before=raw, compression_after=after,
    )
    manifest = {
        "input": {"record": path.relative_to(options.data).as_posix(), "sha256": digest.hexdigest(),
                  "size_bytes": path.stat().st_size, "sample_count": len(y)},
        "sample_rate_hz": sample_rate,
        "window_length_samples": len(reference),
        "lag_origin": "zero-based, from input record start",
        "decimation": estimate["decimation"],
        "decimated_length": len(decimated),
        "expanded_length": len(expanded),
        "state_labels_radians": [0, np.pi / 2, np.pi, 3 * np.pi / 2],
        "phase_convention": "QPSK labels relative to the fitted complex gain, modulo a global QPSK rotation",
        "expansion": "repeat each estimated grid state by the decimation factor and truncate to window length",
        "estimated_gain": {"real": gain.real, "imag": gain.imag, "units": "input I/Q scale on decimated grid"},
        "transition_count": estimate["transition_count"],
        "decimated_occupancy_ratio": estimate["decimated_occupancy_ratio"].tolist(),
        "expanded_occupancy_ratio": estimate["expanded_occupancy_ratio"].tolist(),
        "receive_summary": summary,
        "arrays": arrays_name,
        "figures": figures,
    }
    (options.output / f"{prefix}.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
