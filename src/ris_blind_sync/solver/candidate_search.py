"""Coarse-to-fine delay estimation, with optional scientific diagnostics."""
from __future__ import annotations
from typing import Dict, List
from time import perf_counter
import numpy as np
from .core import (best_phase_acc, build_sliding_matrix, expp_1d, hard_quantize,
                   ls_expp_i, m_sign_init, score_window, stci_coarse,
                   gated_correlation_argmax, score_candidate)

A2_FINAL_PRESET = {"alpha_tv": 6.0, "am_iter": 3, "expp_inner": 60,
                   "gate_ratio": 0.5, "search_half": 8, "ls_outer": 2,
                   "ls_inner": 60, "top_k": 8}

# Historical A2 and solve_joint defaults remain reproducible. The paper's
# validation-locked method is selected explicitly with this preset.
TAES_FINAL_PRESET = {**A2_FINAL_PRESET, "delay_method": "direct_argmax",
                     "candidate_score": "regularized"}


def _refine_candidates(windows, reference, current_modulation, raw_delay,
                       search_half, alpha_tv, ls_outer, ls_inner, top_k,
                       penalty_mode="homotopy", trace=False, timings=None,
                       score_mode="raw", record_energy=0.):
    started = perf_counter() if timings is not None else 0
    candidates = np.arange(max(0, raw_delay-search_half),
                           min(windows.shape[1]-1, raw_delay+search_half)+1, dtype=int)
    fast_scores = np.asarray([score_window(windows[:, k], reference, current_modulation) for k in candidates])
    selected = candidates[np.argsort(fast_scores)[::-1][:min(top_k, len(candidates))]]
    if timings is not None:
        timings["candidate_screening"] += perf_counter() - started
    best_delay, best_score, best_modulation = raw_delay, -np.inf, current_modulation.copy()
    refined_scores = []
    for delay in selected:
        started = perf_counter() if timings is not None else 0
        window = windows[:, delay]
        modulation, _ = ls_expp_i(window, reference, m_sign_init(window, reference),
                                  alpha_tv, ls_outer, ls_inner, penalty_mode=penalty_mode)
        score = score_candidate(window, reference, modulation, mode=score_mode,
                                alpha_tv=alpha_tv, record_energy=record_energy)
        if timings is not None:
            timings["ls_expp_i"] += perf_counter() - started
        if trace:
            refined_scores.append(float(score))
        if score > best_score:
            best_delay, best_score, best_modulation = int(delay), score, modulation
    details = {"candidates": candidates.tolist(), "fast_scores": fast_scores.tolist(),
               "selected": selected.tolist(), "refined_scores": refined_scores} if trace else None
    return best_delay, best_modulation, float(best_score), details


def solve_joint(received, reference, *, alpha_tv=6.0, am_iter=3,
                expp_inner=60, gate_ratio=0.5, search_half=8,
                ls_outer=2, ls_inner=60, top_k=8, verbose=False,
                delay_extreme_point=True, modulation_penalty="homotopy",
                trace=False, profile=False, delay_method="native_expp", candidate_score="raw"):
    """Original estimator by default; opt-in ablations never change the preset."""
    total_started = perf_counter() if profile else 0
    received, reference = np.asarray(received, np.complex128), np.asarray(reference, np.complex128)
    if received.ndim != 1 or reference.ndim != 1:
        raise ValueError("received and reference must be one-dimensional")
    if len(reference) > len(received):
        raise ValueError("reference pulse cannot be longer than the received record")
    if am_iter < 1 or top_k < 1 or search_half < 0:
        raise ValueError("am_iter/top_k must be positive and search_half non-negative")
    if delay_method not in ('native_expp','direct_argmax') or candidate_score not in ('raw','profile','regularized','hard'):
        raise ValueError('Unknown delay method or candidate score')
    timings = dict.fromkeys(("window_matrix", "stci", "expp", "candidate_screening", "ls_expp_i"), 0.) if profile else None
    started = perf_counter() if profile else 0
    windows = build_sliding_matrix(received, len(reference))
    if profile:
        timings["window_matrix"] = perf_counter()-started
    started = perf_counter() if profile else 0
    coarse = stci_coarse(windows, reference, return_statistic=trace)
    delay, stci_statistic = coarse if trace else (coarse, None)
    if profile:
        timings["stci"] = perf_counter()-started
    coarse_delay = delay
    modulation = m_sign_init(windows[:, delay], reference)
    distribution = np.zeros(windows.shape[1]); distribution[delay] = 1.
    history = []
    score = -np.inf
    if verbose:
        print(f"[coarse] delay={delay}")
    for iteration in range(am_iter):
        started = perf_counter() if profile else 0
        if delay_method == 'direct_argmax':
            distribution, raw_delay = gated_correlation_argmax(windows, reference, modulation, delay,
                max(1,int(len(reference)*gate_ratio)))
        else:
            distribution, raw_delay = expp_1d(windows, reference, modulation, delay,
                max(1, int(len(reference)*gate_ratio)), expp_inner, extreme_point=delay_extreme_point)
        if profile:
            timings["expp"] += perf_counter()-started
        delay, modulation, score, details = _refine_candidates(windows, reference, modulation,
            raw_delay, search_half, alpha_tv, ls_outer, ls_inner, top_k,
            penalty_mode=modulation_penalty, trace=trace, timings=timings,
            score_mode=candidate_score, record_energy=float(np.vdot(received,received).real))
        if trace:
            history.append({"iteration": iteration+1, "raw_delay": int(raw_delay),
                            "selected_delay": int(delay), "distribution": distribution.tolist(), **details})
        if verbose:
            print(f"[outer {iteration+1}] raw={raw_delay} selected={delay} score={score:.4e}")
    result = {"k_est": int(delay), "m_est_cont": modulation,
              "m_est_hard": hard_quantize(modulation), "score": float(score), "w_prob": distribution}
    if trace:
        result["trace"] = {"coarse_delay": coarse_delay, "stci_statistic": stci_statistic.tolist(), "iterations": history}
    if profile:
        timings["mathematical_e2e"] = perf_counter()-total_started
        result["timings_seconds"] = timings
    return result


def evaluate_batch(cases: List[Dict], solver_kwargs=None, verbose=False):
    solver_kwargs = {} if solver_kwargs is None else dict(solver_kwargs)
    errors, accuracies, conditional = [], [], []
    for index, case in enumerate(cases):
        result = solve_joint(case["y"], case["x"], **solver_kwargs)
        error = abs(result["k_est"]-int(case["n_delay_true_1based"])+1)
        accuracy, _ = best_phase_acc(result["m_est_hard"], case["m_true"])
        errors.append(error); accuracies.append(accuracy)
        if error == 0:
            conditional.append(accuracy)
        if verbose and (index+1) % 50 == 0:
            print(f"{index+1}/{len(cases)}: delay_error={error}, modulation_accuracy={accuracy:.2f}%")
    return {"num_samples": len(cases), "window_mean_abs_error": float(np.mean(errors)),
            "window_hit_rate": float(np.mean(np.asarray(errors)==0)),
            "m_acc_mean_percent": float(np.mean(accuracies)),
            "m_acc_when_k_ok": float(np.mean(conditional)) if conditional else 0.}
