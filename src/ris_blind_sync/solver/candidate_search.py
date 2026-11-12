"""Coarse-to-fine joint delay synchronization and two-bit demodulation."""
from __future__ import annotations

from typing import Dict, List
import numpy as np

from .core import (best_phase_acc, build_sliding_matrix, expp_1d, hard_quantize,
                   ls_expp_i, m_sign_init, score_window, stci_coarse)


A2_FINAL_PRESET = {
    "alpha_tv": 6.0,
    "am_iter": 3,
    "expp_inner": 60,
    "gate_ratio": 0.5,
    "search_half": 8,
    "ls_outer": 2,
    "ls_inner": 60,
    "top_k": 8,
}


def _refine_candidates(windows, reference, current_modulation, raw_delay,
                       search_half, alpha_tv, ls_outer, ls_inner, top_k):
    """Pre-screen local windows, then refine only the highest-scoring candidates."""
    _, n_windows = windows.shape
    left = max(0, raw_delay - search_half)
    right = min(n_windows - 1, raw_delay + search_half)
    candidates = np.arange(left, right + 1, dtype=int)
    fast_scores = np.asarray([
        score_window(windows[:, k], reference, current_modulation)
        for k in candidates
    ])
    selected = candidates[np.argsort(fast_scores)[::-1][:min(top_k, len(candidates))]]

    best_delay, best_score, best_modulation = raw_delay, -np.inf, current_modulation.copy()
    for delay in selected:
        candidate_window = windows[:, delay]
        initial = m_sign_init(candidate_window, reference)
        modulation, _ = ls_expp_i(candidate_window, reference, initial,
                                  alpha_tv, ls_outer, ls_inner)
        score = score_window(candidate_window, reference, modulation)
        if score > best_score:
            best_delay, best_score, best_modulation = int(delay), score, modulation
    return best_delay, best_modulation, float(best_score)


def solve_joint(received, reference, *, alpha_tv=6.0, am_iter=3,
                expp_inner=60, gate_ratio=0.5, search_half=8,
                ls_outer=2, ls_inner=60, top_k=8, verbose=False):
    """Estimate integer delay and two-bit modulation from one received record."""
    received = np.asarray(received, dtype=np.complex128)
    reference = np.asarray(reference, dtype=np.complex128)
    if received.ndim != 1 or reference.ndim != 1:
        raise ValueError("received and reference must be one-dimensional")
    if len(reference) > len(received):
        raise ValueError("reference pulse cannot be longer than the received record")
    if am_iter < 1 or top_k < 1 or search_half < 0:
        raise ValueError("am_iter/top_k must be positive and search_half non-negative")

    windows = build_sliding_matrix(received, len(reference))
    n_windows = windows.shape[1]
    gate_half_width = max(1, int(len(reference) * gate_ratio))
    delay = stci_coarse(windows, reference)
    modulation = m_sign_init(windows[:, delay], reference)
    distribution = np.zeros(n_windows, dtype=float)
    distribution[delay] = 1.0
    score = -np.inf

    if verbose:
        print(f"[coarse] delay={delay}")
    for iteration in range(am_iter):
        distribution, raw_delay = expp_1d(
            windows, reference, modulation, delay, gate_half_width, expp_inner)
        delay, modulation, score = _refine_candidates(
            windows, reference, modulation, raw_delay, search_half,
            alpha_tv, ls_outer, ls_inner, top_k)
        if verbose:
            print(f"[outer {iteration + 1}] raw={raw_delay} selected={delay} score={score:.4e}")

    return {
        "k_est": int(delay),
        "m_est_cont": modulation,
        "m_est_hard": hard_quantize(modulation),
        "score": float(score),
        "w_prob": distribution,
    }


def evaluate_batch(cases: List[Dict], solver_kwargs=None, verbose=False):
    """Evaluate matched cases with keys y, x, m_true, and n_delay_true_1based."""
    solver_kwargs = {} if solver_kwargs is None else dict(solver_kwargs)
    delay_errors, modulation_accuracies, conditional_accuracies = [], [], []
    for index, case in enumerate(cases):
        result = solve_joint(case["y"], case["x"], **solver_kwargs)
        truth_delay = int(case["n_delay_true_1based"]) - 1
        error = abs(result["k_est"] - truth_delay)
        accuracy, _ = best_phase_acc(result["m_est_hard"], case["m_true"])
        delay_errors.append(error)
        modulation_accuracies.append(accuracy)
        if error == 0:
            conditional_accuracies.append(accuracy)
        if verbose and (index + 1) % 50 == 0:
            print(f"{index + 1}/{len(cases)}: delay_error={error}, modulation_accuracy={accuracy:.2f}%")
    return {
        "num_samples": len(cases),
        "window_mean_abs_error": float(np.mean(delay_errors)),
        "window_hit_rate": float(np.mean(np.asarray(delay_errors) == 0)),
        "m_acc_mean_percent": float(np.mean(modulation_accuracies)),
        "m_acc_when_k_ok": float(np.mean(conditional_accuracies)) if conditional_accuracies else 0.0,
    }
