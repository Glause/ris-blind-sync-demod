"""Compare candidate budgets for the measured wideband receive-only replay."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.signal import correlate, resample_poly

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from ris_blind_sync.experiments.plotting import experiment_style
from ris_blind_sync.solver.potts import Q, init_grid, mm_bcd

from .io import noise_var, read_iq
from .wideband_diagnostics import save_diagnostics


FS = 1.2e9
PULSE_DURATION = 400e-6
BANDWIDTH = 500e6
LIGHT_SPEED = 299_792_458
DEFAULT_CANDIDATE_BUDGET = 176


def lfm_template():
    time = np.arange(round(PULSE_DURATION * FS)) / FS - PULSE_DURATION / 2
    return np.exp(1j * np.pi * (BANDWIDTH / PULSE_DURATION) * time**2)


def pulse_compress(y, reference):
    return np.abs(correlate(y, reference, mode="valid", method="fft"))


def fit_candidates(windows):
    return mm_bcd(windows, init_grid(windows, 4.0), rounds=8)


def state_gain_check(y, reference, lag, states, raw_peak):
    """Check the old-peak residual using gains fitted on the opposite half-pulse."""
    length = len(reference)
    midpoint = length // 2
    dechirped = y[lag:lag + length] * reference.conj()
    halves = slice(0, midpoint), slice(midpoint, length)
    gains = []
    for half in halves:
        counts = np.bincount(states[half], minlength=len(Q))
        if np.any(counts == 0):
            return None
        gain = np.array([dechirped[half][states[half] == index].mean() for index in range(len(Q))])
        if np.any(np.abs(gain) == 0):
            return None
        gains.append(gain)
    crossed = np.r_[gains[1][states[:midpoint]], gains[0][states[midpoint:]]]
    scale = np.mean([np.median(np.abs(gain)) for gain in gains])
    summary = {"state_magnitude_ratio": float(np.mean([abs(g).max()/abs(g).min() for g in gains]))}
    for label, correction in (
        ("phase_only", crossed.conj() / np.abs(crossed)),
        ("amplitude_only", Q[states].conj() * scale / np.abs(crossed)),
        ("amplitude_and_phase", scale / crossed),
    ):
        compensated = y.copy()
        compensated[lag:lag + length] *= correction
        response = pulse_compress(compensated, reference)
        ratio = response[raw_peak] / max(response[lag], np.finfo(float).tiny)
        summary[f"{label}_old_peak_vs_estimated_lag_db"] = float(20 * np.log10(max(ratio, np.finfo(float).tiny)))
    return summary


def receive(y, reference, budgets, decimation, prescreen="stci", check_state_gain=False):
    """Return summaries, raw compression, and compensated curves and estimates by budget."""
    started = perf_counter()
    raw = pulse_compress(y, reference)
    raw_peak = int(raw.argmax())
    length = len(reference)
    energy = np.r_[0.0, np.cumsum(np.abs(y)**2)]
    energy_peak = int(np.argmax(energy[length:] - energy[:-length]))
    lower = max(0, min(raw_peak, energy_peak) - 256)
    upper = min(len(raw), max(raw_peak, energy_peak) + 257)
    candidates = np.unique(np.r_[np.arange(lower, upper, 4), raw_peak, energy_peak])
    template_conjugate = reference.conj()
    sigma = np.sqrt(noise_var(resample_poly(y[:30000], 1, decimation)))

    def window(lag):
        dechirped = y[lag:lag + length] * template_conjugate
        return resample_poly(dechirped, 1, decimation) / sigma

    if prescreen == "phase-invariant":
        magnitude = np.abs(y)
        amplitude_floor = max(np.median(magnitude), np.finfo(float).tiny)
        unit = y / np.maximum(magnitude, amplitude_floor)
        ranked_lags = np.argsort(pulse_compress(unit**4, reference**4))[::-1]
        energy_rank = int(np.flatnonzero(ranked_lags == energy_peak)[0]) + 1
        candidates = ranked_lags[:max(budgets)]
        windows = np.stack([window(lag) for lag in candidates])
        rank = np.arange(len(candidates))
    else:
        windows = np.stack([window(lag) for lag in candidates])
        width = max(2, windows.shape[1] // 50)
        cumulative = np.pad(np.cumsum(windows, axis=1), ((0, 0), (1, 0)))
        partial_sums = cumulative[:, width:] - cumulative[:, :-width]
        rank = np.argsort(np.sum(np.abs(partial_sums)**2, axis=1))[::-1]
        energy_rank = int(np.flatnonzero(candidates[rank] == energy_peak)[0]) + 1
    screen_seconds = perf_counter() - started

    rows, curves, estimates = [], {}, {}
    for budget in budgets:
        started = perf_counter()
        keep = rank[:budget]
        states, costs = fit_candidates(windows[keep])
        best = int(np.argmin(costs))
        lag = int(candidates[keep[best]])
        state = states[best]
        fitted_window = windows[keep[best]]
        neighbors = np.arange(max(0, lag - 3), min(len(raw), lag + 4))
        neighbors = neighbors[neighbors != lag]
        nearby = np.stack([window(index) for index in neighbors])
        seeds = np.repeat(state[None, :], len(neighbors), axis=0)
        near_states, near_costs = mm_bcd(nearby, seeds, rounds=8)
        neighbor = int(np.argmin(near_costs))
        if near_costs[neighbor] < costs[best]:
            lag = int(neighbors[neighbor])
            state = near_states[neighbor]
            fitted_window = nearby[neighbor]

        cleaned = y.copy()
        expanded_states = np.repeat(state, decimation)[:length]
        cleaned[lag:lag + length] *= Q[expanded_states].conj()
        after = pulse_compress(cleaned, reference)
        peak = int(after.argmax())
        base = raw[raw_peak]
        rows.append({
            "prescreen": prescreen,
            "budget": budget,
            "evaluated": len(keep),
            "energy_rank": energy_rank,
            "raw_peak_lag": raw_peak,
            "estimated_lag": lag,
            "after_peak_lag": peak,
            "after_peak_vs_raw_peak_db": float(20 * np.log10(after[peak] / base)),
            "change_at_raw_peak_db": float(20 * np.log10(after[raw_peak] / base)),
            "change_at_estimated_lag_db": float(20 * np.log10(after[lag] / raw[lag])),
            "seconds": screen_seconds + perf_counter() - started,
        })
        if check_state_gain:
            rows[-1]["state_gain_check"] = state_gain_check(y, reference, lag, expanded_states, raw_peak)
        curves[budget] = after
        run_starts = np.r_[0, np.flatnonzero(np.diff(state)) + 1]
        dechirped_decimated = fitted_window * sigma
        estimates[budget] = {
            "estimated_lag": lag,
            "decimation": decimation,
            "decimated_states": state.copy(),
            "expanded_states": expanded_states,
            "estimated_gain": np.mean(Q[state].conj() * dechirped_decimated),
            "decimated_noise_std": sigma,
            "dechirped_decimated": dechirped_decimated,
            "transition_count": len(run_starts) - 1,
            "decimated_occupancy_ratio": np.bincount(state, minlength=len(Q)) / len(state),
            "expanded_occupancy_ratio": np.bincount(expanded_states, minlength=len(Q)) / length,
            "dwell_states": state[run_starts],
            "dwell_lengths_decimated": np.diff(np.r_[run_starts, len(state)]),
            "dwell_lengths_expanded": np.diff(np.r_[run_starts * decimation, length]),
        }
    return rows, raw, curves, estimates


def replay(task):
    path, budgets, decimation, prescreen, check_state_gain = task
    rows, _, _, _ = receive(read_iq(path), lfm_template(), budgets, decimation, prescreen, check_state_gain)
    for row in rows:
        row["frame"] = path.name
    return rows


def plot_comparison(control_path, reference, raw, after, options):
    control = pulse_compress(read_iq(control_path), reference)
    distance = np.arange(len(raw)) * LIGHT_SPEED / (2 * FS)
    wide_distance = distance - options.registration_offset * LIGHT_SPEED / (2 * FS)
    peaks = [distance[control.argmax()], wide_distance[raw.argmax()], wide_distance[after.argmax()]]
    lower = min(peaks) - 9
    upper = max(peaks) + 9

    plt.rcParams.update(experiment_style(options.font_dir))
    fig, ax = plt.subplots(figsize=(8.3, 3.95), layout="constrained")
    inset = None if options.registration_offset else ax.inset_axes([.08, .53, .34, .40])
    series = (
        (distance, control, "Unmodulated LFM", "#3f3f3f", "-."),
        (wide_distance, raw, "Modulated LFM, before processing", "#a64b36", "--"),
        (wide_distance, after, "After blind phase compensation", "#006c91", "-"),
    )
    for axis, values, label, color, linestyle in series:
        levels = 20 * np.log10(np.maximum(values, np.finfo(float).tiny))
        ax.plot(axis, levels, label=label, color=color, ls=linestyle, lw=.9, rasterized=True)
        if inset is not None:
            near = (axis >= min(peaks[1:]) - 9) & (axis <= max(peaks[1:]) + 9)
            inset.plot(axis[near], levels[near], color=color, ls=linestyle, lw=.9)
    top = 20 * np.log10(max(control.max(), raw.max(), after.max()))
    ax.set_ylabel("Pulse-compression magnitude (dB)")
    if inset is None:
        ax.set(xlim=(lower, upper), ylim=(top - 70, top + 6),
               xlabel="Uncalibrated range on the reference record (m)")
        ax.ticklabel_format(axis="x", style="plain", useOffset=False)
        ax.legend(loc="upper center", fontsize=8)
        suffix = "_registered"
    else:
        ax.set(xlim=(distance[0], distance[-1]), ylim=(-20, top + 6),
               xlabel="Raw range from record start (m)")
        ax.legend(loc="lower right", fontsize=8)
        inset.set(xlim=(min(peaks[1:]) - 9, max(peaks[1:]) + 9), ylim=(top - 62, top + 3))
        inset.ticklabel_format(axis="x", style="plain", useOffset=False)
        inset.tick_params(labelsize=7)
        suffix = ""
    for ext in ("png", "pdf"):
        fig.savefig(options.output / f"measured_wideband_budget_{options.plot_budget}{suffix}.{ext}", dpi=350)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--budgets", type=int, nargs="+", default=[DEFAULT_CANDIDATE_BUDGET])
    parser.add_argument("--decimation", type=int, default=60)
    parser.add_argument("--prescreen", choices=("stci", "phase-invariant"), default="stci")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--frames", type=int, nargs="+", default=list(range(2, 11)))
    parser.add_argument("--plot-budget", type=int)
    parser.add_argument("--diagnostics-budget", type=int,
                        help="Save full estimated states, diagnostics and compression for the first frame")
    parser.add_argument("--registration-offset", type=float, default=0,
                        help="Independent envelope timing offset in samples, used only for plotting")
    parser.add_argument("--check-state-gain", action="store_true",
                        help="Report residual peak levels after cross-fitted state-gain correction")
    parser.add_argument("--font-dir", type=Path)
    options = parser.parse_args()
    if any(budget < 1 for budget in options.budgets) or any(
        budget is not None and budget < 1 for budget in (options.plot_budget, options.diagnostics_budget)
    ):
        parser.error("candidate budgets must be positive")
    options.output.mkdir(parents=True, exist_ok=True)
    wideband = next(options.data.rglob("WaveChoice_filewave_20251102_182613-*"))
    paths = [next(wideband.rglob(f"EchoData_{frame}.mmap")) for frame in options.frames]
    results_path = options.output / "measured_wideband_budgets.jsonl"
    with results_path.open("w") as output:
        figure_budgets = [b for b in (options.plot_budget, options.diagnostics_budget) if b is not None]
        if figure_budgets:
            path, *paths = paths
            y = read_iq(path)
            reference = lfm_template()
            budgets = list(dict.fromkeys(options.budgets + figure_budgets))
            rows, raw, curves, estimates = receive(
                y, reference, budgets, options.decimation, options.prescreen, options.check_state_gain
            )
            for row in rows:
                row["frame"] = path.name
                if row["budget"] in options.budgets:
                    print(json.dumps(row), file=output, flush=True)
                    print(json.dumps(row), flush=True)
            if options.plot_budget is not None:
                control_group = next(options.data.glob("WaveChoice_filewave_20251102_143329-*"))
                plot_comparison(next(control_group.rglob(path.name)), reference,
                                raw, curves[options.plot_budget], options)
            if options.diagnostics_budget is not None:
                budget = options.diagnostics_budget
                summary = next(row for row in rows if row["budget"] == budget)
                save_diagnostics(
                    path, options, FS, reference, y, summary, estimates[budget], raw, curves[budget]
                )
        tasks = [(path, options.budgets, options.decimation, options.prescreen, options.check_state_gain)
                 for path in paths]
        if tasks:
            with ProcessPoolExecutor(max_workers=options.workers) as pool:
                for rows in pool.map(replay, tasks):
                    for row in rows:
                        print(json.dumps(row), file=output, flush=True)
                        print(json.dumps(row), flush=True)


if __name__ == "__main__":
    main()
