"""Derive pulse-compression diagnostics from the locked TAES observations."""
from collections import defaultdict
import csv
from pathlib import Path

import numpy as np
from scipy.signal import correlate

from aggregate import ROOT, SNRS, read

INPUTS = Path("results/figure_inputs")
TABLES = Path("results/tables")
RECEIVERS = ("Proposed", "GA", "AM-DP", "Full-delay EXPP-I", "MF", "STCI", "STCI + LS")


def compression(y, x, phase):
    """Return normalized matched-filter magnitudes over all legal window starts."""
    template = x * phase
    return np.abs(correlate(y, template, mode="valid", method="fft")) / np.linalg.norm(template)


def validation_data():
    """Complete the frozen validation example with the four missing baseline outputs."""
    from research.taes_baseline_redesign.campaign_fast import full_scan
    from ris_blind_sync.solver.candidate_search import TAES_FINAL_PRESET, solve_joint
    from ris_blind_sync.solver.core import (
        build_sliding_matrix, hard_quantize, ls_expp_i, m_sign_init, stci_coarse,
    )

    with np.load(INPUTS / "qualitative_outputs.npz") as arrays:
        data = dict(arrays)
    y, x = data["y"], data["x"]
    windows = build_sliding_matrix(y, len(x))
    coarse, stci = stci_coarse(windows, x, return_statistic=True)
    data["stci_score"] = stci
    data["stci_delay"] = coarse
    proposed = solve_joint(y, x, **TAES_FINAL_PRESET, trace=True)
    assert proposed["k_est"] == int(data["proposed_k"])
    assert np.array_equal(proposed["m_est_hard"], data["proposed"])
    final = proposed["trace"]["iterations"][-1]
    data["shortlist"] = np.asarray(final["selected"])
    data["shortlist_score"] = np.asarray(final["refined_scores"])

    sequences = [data["proposed"], data["GA"], data["AMDP"]]
    delays = [int(data[name]) for name in ("proposed_k", "GA_k", "AMDP_k")]
    scan = full_scan(y, x, method="expp", order_mode="stci")
    assert scan["complete_scan"] and scan["visited"] == len(y)-len(x)+1
    sequences.append(scan["hard"])
    delays.append(scan["k"])
    mf_delay = int(np.argmax(compression(y, x, 1)))
    for delay in (mf_delay, coarse):
        z = y[delay:delay+len(x)] * x.conj()
        phi = np.angle(np.sum(z**4)) / 4
        sequences.append(hard_quantize(z * np.exp(-1j * phi)))
        delays.append(delay)
    m, _ = ls_expp_i(y[coarse:coarse+len(x)], x, m_sign_init(windows[:, coarse], x), 6., 2, 60)
    sequences.append(hard_quantize(m))
    delays.append(coarse)

    np.savez_compressed(INPUTS / "compression_validation.npz", **{
        name: data[name] for name in ("y", "x", "truth", "k_true", "stci_score", "stci_delay", "shortlist", "shortlist_score")
    }, methods=RECEIVERS, sequences=sequences, delays=delays)


def summarize():
    """Summarize true-onset levels and compression argmax on paired observations."""
    lock = read(INPUTS / "locked_config.json")
    values = defaultdict(list)
    for seed in lock["test_seeds"]:
        for phase in lock["phases"]:
            for snr in SNRS:
                name = f"{phase}_{snr}_{seed}.npz"
                with np.load(ROOT / "cases" / name) as case, np.load(ROOT / "base" / name) as results:
                    y, x, k0 = case["y"], case["x"], int(case["k_true"])
                    oracle = compression(y, x, case["truth"])
                    templates = {
                        "Unmodulated LFM": 1,
                        "STCI": (1j)**results["STCI-only"],
                        "STCI + LS": (1j)**results["STCI+LS"],
                        "Proposed": (1j)**results["Proposed"],
                    }
                    for method, template in templates.items():
                        curve = compression(y, x, template)
                        values[method, snr].append(
                            (20*np.log10(max(curve[k0], np.finfo(float).tiny)/oracle[k0]), int(curve.argmax() == k0)))
                    values["True sequence", snr].append((0., int(oracle.argmax() == k0)))

    with (TABLES / "pulse_compression_summary.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("method", "snr_db", "observations", "q25_db", "median_db", "q75_db", "peak_hit_percent"))
        for (method, snr), observations in values.items():
            assert len(observations) == 400
            levels, hits = np.asarray(observations).T
            writer.writerow((method, snr, len(observations), *np.percentile(levels, [25, 50, 75]), 100*hits.mean()))


if __name__ == "__main__":
    summarize()
    validation_data()
