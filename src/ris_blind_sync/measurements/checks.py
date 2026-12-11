"""Generate receive-side CW state and LFM correlation checks."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.signal import correlate

from ris_blind_sync.experiments.plotting import experiment_style
from ris_blind_sync.solver.core import best_phase_acc
from ris_blind_sync.solver.potts import Q, init_grid, mm_bcd

from .io import noise_var, read_iq


def save_figure(fig, output, name):
    output.mkdir(parents=True, exist_ok=True)
    for extension in ("pdf", "eps", "png"):
        fig.savefig(output / f"{name}.{extension}", bbox_inches="tight", dpi=300)
    plt.close(fig)


def decimate_cw(signal, factor):
    spectrum = np.fft.fft(signal)
    cutoff = len(signal) // (2 * factor)
    spectrum[cutoff:-cutoff] = 0
    return np.fft.ifft(spectrum)[::factor]


def cw_check(directory, output):
    scores, occupied_states, counts = [], [], []
    example = None
    files = sorted(directory.rglob("EchoData_*.mmap"), key=lambda file: int(file.stem.rsplit("_",1)[-1]))
    for file in files:
        y = read_iq(file)
        envelope = np.convolve(abs(y), np.ones(500)/500, mode="same")
        active = np.flatnonzero(envelope > 0.5 * envelope.max())
        if not len(active) or active[0] <= 40000:
            raise ValueError("Cannot separate the CW pulse and noise check interval")
        samples = decimate_cw(y[active[0]:active[-1]+1], 15)
        noise = noise_var(decimate_cw(y[:40000], 15))
        z = samples[None, :] / np.sqrt(noise)
        path, _ = mm_bcd(z, init_grid(z, 4.0), rounds=8)
        unit = samples / abs(samples)
        pseudo = Q[np.argmin(abs(unit[:, None]-Q), axis=1)]
        score, recovered = best_phase_acc(Q[path[0]], pseudo)
        scores.append(score)
        counts.append(len(np.unique(path)))
        angle = np.angle(np.mean(unit**4)) / 4
        aligned = unit * np.exp(-1j*angle)
        in_cluster = np.abs(np.angle(aligned[:, None]*Q.conj())) <= np.pi/12
        occupied_states.append(np.min(in_cluster.mean(axis=0)))
        if example is None:
            example = (aligned, np.unique(recovered))
            print(f"{file.name}: {len(aligned)} samples, agreement {score:.2f}%")
    assert len(scores) == 10 and set(counts) == {4}
    print(f"CW: {len(scores)} records; label agreement {np.mean(scores):.2f}%, "
          f"range {min(scores):.2f}–{max(scores):.2f}%")
    print(f"Smallest fraction in any aligned phase neighborhood: {min(occupied_states):.3f}")
    observed, decisions = example
    fig, ax = plt.subplots(figsize=(3.45, 2.43), layout="constrained")
    ax.scatter(observed.real, observed.imag, s=4, c="#8ebbc6", linewidths=0,
               label="Measured samples")
    ax.scatter(decisions.real, decisions.imag, s=45, marker="x", color="#94442b",
               linewidths=1.3, label="Potts/DP states")
    ax.set(xlabel="Normalized in-phase amplitude",
           ylabel="Normalized quadrature amplitude",
           aspect="equal", xlim=(-1.18,1.18), ylim=(-1.18,1.18),
           xticks=[-1,0,1], yticks=[-1,0,1])
    ax.legend(loc="upper right", fontsize=6.1, handletextpad=.35)
    save_figure(fig, output, "measured_cw_states")


def lfm_check(directory, output):
    y = read_iq(next(directory.rglob("EchoData_2.mmap")))
    fs, duration, bandwidth = 1.2e9, 400e-6, 500e6
    sample_time = np.arange(round(duration * fs)) / fs
    x = np.exp(1j*np.pi*(bandwidth/duration)*(sample_time-duration/2)**2)
    response = abs(correlate(y, x, mode="valid", method="fft"))
    peak = int(np.argmax(response))
    offsets = np.arange(-30, 31)
    measured = response[peak+offsets] / response[peak]
    reference = abs(correlate(x, x, mode="full", method="fft"))
    center = len(x) - 1
    ideal = reference[center+offsets] / reference[center]
    fig, ax = plt.subplots(figsize=(3.45, 2.06), layout="constrained")
    ax.plot(offsets, 20*np.log10(np.maximum(ideal, 1e-6)), color="#697680",
            lw=.85, label="Ideal reference")
    ax.plot(offsets, 20*np.log10(np.maximum(measured, 1e-6)), color="#006c91",
            ls="--", label="Original measured echo")
    ax.set(xlabel="Offset from peak (samples)", ylabel="Relative level (dB)",
           xlim=(-30, 30))
    ax.legend(loc="upper right", fontsize=6.5)
    save_figure(fig, output, "measured_lfm_control")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("measurement_dir", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--font-dir", type=Path)
    args = parser.parse_args()
    plt.rcParams.update(experiment_style(args.font_dir))
    cw_check(next(args.measurement_dir.rglob("WaveChoice_filewave_20251102_150742*")), args.output)
    lfm_check(next(args.measurement_dir.glob("WaveChoice_filewave_20251102_143329*")), args.output)
