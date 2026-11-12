"""sandbox/exp_a_param_sweep.py

Experiment A: one-at-a-time parameter sweeps around the BASE preset.

Rationale (from README.md "next steps" and README_DK_NOTE.md):
- w_coh    : never swept; baseline 0.2 was chosen from a coarse 0.15-0.3 window.
- gate_ratio: DK_NOTE explicitly lists 0.5->0.7 as unexplored, only when SNR<0.
- expp_inner: DK_NOTE lists "30->60 callback" as unexplored (BASE is already 60).
- w_ncoh   : non-coherent multi-lag scoring, code exists but never enabled.
- alpha_tv : only 2.0 tested (worse); 6.0/8.0 not tested.
- search_half / top_k : verify 12/8 is really optimal at BASE.

All sweeps hold other params at BASE, use seeds 9999..10038 (40 samples, matches
paper Table I), and evaluate at -4dB and 0dB (the two bottleneck SNRs).
"""
from __future__ import annotations

import itertools
import json
import sys
import time
from typing import Dict, List, Sequence

import numpy as np

from common import BASE_PRESET, RESULTS, run_sweep, save_json


SNRS = (-4.0, 0.0)
N_SAMPLES = 40

# Tee stdout to results/exp_a_log.txt with flush so we can monitor progress
_LOG_PATH = RESULTS / "exp_a_log.txt"
_log_fh = open(_LOG_PATH, "w", encoding="utf-8")
_orig_stdout = sys.stdout


class _Tee:
    def write(self, s):
        _orig_stdout.write(s)
        _log_fh.write(s)
        _log_fh.flush()
    def flush(self):
        _orig_stdout.flush()
        _log_fh.flush()


sys.stdout = _Tee()


def _merge(**overrides) -> Dict:
    kw = dict(BASE_PRESET)
    kw.update(overrides)
    return kw


def sweep_axis(name: str, values: Sequence, builder) -> Dict:
    """Run one axis of the sweep; builder(value) -> solver_kwargs."""
    print(f"\n### axis: {name} ###")
    out = {"axis": name, "values": [], "baseline_delta": None}
    baseline = None
    for v in values:
        kw = builder(v)
        t0 = time.time()
        res = run_sweep(kw, snrs=SNRS, n_samples=N_SAMPLES,
                        n_workers=0, verbose=False, tag=f"{name}={v}")
        # summarize
        row = {
            "value": v if not hasattr(v, "tolist") else v.tolist(),
            "kwargs_diff": {k: kw[k] for k in kw if kw[k] != BASE_PRESET.get(k)},
            "wall_s": time.time() - t0,
            "per_snr": res["per_snr"],
        }
        out["values"].append(row)
        m4 = res["per_snr"]["-4"]["m_acc_mean"]
        m0 = res["per_snr"]["0"]["m_acc_mean"]
        h4 = res["per_snr"]["-4"]["win_hit"] * 100
        h0 = res["per_snr"]["0"]["win_hit"] * 100
        mae4 = res["per_snr"]["-4"]["win_MAE"]
        mae0 = res["per_snr"]["0"]["win_MAE"]
        joint = 0.5 * (m4 + m0)  # simple joint metric for ranking
        row["joint_m_acc"] = joint
        print(f"  {name}={v!s:<8} | -4dB m={m4:5.2f}% hit={h4:5.1f}% MAE={mae4:5.2f} "
              f"|  0dB m={m0:5.2f}% hit={h0:5.1f}% MAE={mae0:5.2f} "
              f"|  joint={joint:5.2f}  ({row['wall_s']:.1f}s)")
        if v == _baseline_value_for(name):
            baseline = row
    if baseline is not None:
        out["baseline_delta"] = {
            "value": baseline["value"],
            "joint_m_acc": baseline["joint_m_acc"],
        }
    return out


def _baseline_value_for(axis: str):
    return {
        "w_coh": 0.2,
        "gate_ratio": 0.5,
        "expp_inner": 60,
        "w_ncoh": 0.0,
        "alpha_tv": 4.0,
        "search_half": 12,
        "top_k": 8,
        "n_starts": 3,
        "am_iter": 3,
        "ls_outer": 3,
        "ls_inner": 40,
    }.get(axis)


def main():
    all_results = {"generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                   "base_preset": BASE_PRESET,
                   "snrs": list(SNRS), "n_samples": N_SAMPLES, "axes": {}}

    t_start = time.time()

    # 1) w_coh
    all_results["axes"]["w_coh"] = sweep_axis(
        "w_coh",
        [0.0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5, 0.75, 1.0],
        lambda v: _merge(w_coh=v),
    )
    save_json("exp_a_param_sweep.json", all_results)

    # 2) gate_ratio
    all_results["axes"]["gate_ratio"] = sweep_axis(
        "gate_ratio",
        [0.25, 0.35, 0.5, 0.65, 0.8, 1.0],
        lambda v: _merge(gate_ratio=v),
    )
    save_json("exp_a_param_sweep.json", all_results)

    # 3) expp_inner
    all_results["axes"]["expp_inner"] = sweep_axis(
        "expp_inner",
        [20, 30, 45, 60, 80, 120, 180],
        lambda v: _merge(expp_inner=v),
    )
    save_json("exp_a_param_sweep.json", all_results)

    # 4) w_ncoh (non-coherent multi-lag; n_seg=8 hard-coded inside score_window_fast)
    all_results["axes"]["w_ncoh"] = sweep_axis(
        "w_ncoh",
        [0.0, 0.05, 0.1, 0.2, 0.4, 0.8, 1.6],
        lambda v: _merge(w_ncoh=v),
    )
    save_json("exp_a_param_sweep.json", all_results)

    # 5) alpha_tv
    all_results["axes"]["alpha_tv"] = sweep_axis(
        "alpha_tv",
        [1.0, 2.0, 4.0, 6.0, 8.0, 12.0],
        lambda v: _merge(alpha_tv=v),
    )
    save_json("exp_a_param_sweep.json", all_results)

    # 6) search_half
    all_results["axes"]["search_half"] = sweep_axis(
        "search_half",
        [4, 6, 8, 12, 16, 24],
        lambda v: _merge(search_half=v),
    )
    save_json("exp_a_param_sweep.json", all_results)

    # 7) top_k
    all_results["axes"]["top_k"] = sweep_axis(
        "top_k",
        [3, 5, 8, 12, 17],
        lambda v: _merge(top_k=v),
    )
    save_json("exp_a_param_sweep.json", all_results)

    # 8) n_starts
    all_results["axes"]["n_starts"] = sweep_axis(
        "n_starts",
        [1, 2, 3, 5],
        lambda v: _merge(n_starts=v),
    )
    save_json("exp_a_param_sweep.json", all_results)

    # 9) am_iter
    all_results["axes"]["am_iter"] = sweep_axis(
        "am_iter",
        [1, 2, 3, 4, 5],
        lambda v: _merge(am_iter=v),
    )
    save_json("exp_a_param_sweep.json", all_results)

    all_results["total_wall_s"] = time.time() - t_start

    # ---- Rank each axis and dump a summary ----
    summary = {}
    for axis, res in all_results["axes"].items():
        rows = res["values"]
        rows_sorted = sorted(rows, key=lambda r: -r["joint_m_acc"])
        summary[axis] = {
            "best": rows_sorted[0],
            "top3": rows_sorted[:3],
            "baseline_joint": res["baseline_delta"]["joint_m_acc"] if res["baseline_delta"] else None,
            "gain_vs_baseline": (rows_sorted[0]["joint_m_acc"] -
                                 (res["baseline_delta"]["joint_m_acc"] or 0))
                                 if res["baseline_delta"] else None,
        }

    all_results["summary"] = summary
    p = save_json("exp_a_param_sweep.json", all_results)
    print(f"\nSaved -> {p}   total wall {all_results['total_wall_s']:.1f}s")

    print("\n=== per-axis winners (joint = mean of -4dB and 0dB m_acc) ===")
    for axis, s in summary.items():
        b = s["best"]
        base_j = s["baseline_joint"]
        gain = s["gain_vs_baseline"]
        print(f"  {axis:<14} best={b['value']!s:<8} joint={b['joint_m_acc']:5.2f} "
              f"(baseline joint={base_j:5.2f}, gain={gain:+5.2f})")


if __name__ == "__main__":
    main()
