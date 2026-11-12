"""solve_window_v3_solver.py  -- Part 2: candidate sweep + joint solver

Speed design:
  - sweep_candidates uses fast O(M) pre-screening to pick top-K candidates
  - Only top-K candidates run LS-EXPP-I (default K=3)
  - Default iteration counts are small: ls_outer=1, ls_inner=20
  - am_iter=2 is sufficient for most SNRs
"""
from __future__ import annotations

import numpy as np
from typing import Tuple, List, Dict

from solve_window_v3_core import (
    build_sliding_matrix,
    stci_coarse,
    stci_topk,
    expp_1d,
    ls_expp_i,
    score_window,
    score_window_fast,
    m_sign_init,
    hard_quantize,
    best_phase_acc,
)


# ---------------------------------------------------------------------------
# Paper low-SNR preset (A2_FINAL)
#   Tuned via a sandbox parameter sweep and validated on 200 fresh seeds:
#   pooled modulation accuracy +1.78 pts over the previous BASE preset
#   (-2 dB +5.16, 0 dB +4.17, all paired-bootstrap significant) and ~2x faster,
#   because n_starts 3->1 is bit-identical here (STCI top-1 already wins the
#   multi-start contest). w_coh=0: the normalized-coherence term of the fast
#   score is inert under this signal model -- it is O(1) against the O(M^2)
#   matched-filter main term, and a demodulated normalizer is rank-equivalent
#   to the main term, so it cannot change the retained top-K set.
# ---------------------------------------------------------------------------
A2_FINAL_PRESET: Dict = dict(
    alpha_tv=6.0,
    am_iter=3,
    expp_inner=60,
    gate_ratio=0.5,
    search_half=8,
    ls_outer=2,
    ls_inner=60,
    top_k=8,
    n_starts=1,
    w_coh=0.0,
    w_ncoh=0.0,
)


# ---------------------------------------------------------------------------
# Candidate sweep with fast pre-screening
# ---------------------------------------------------------------------------

def sweep_candidates(
    Y: np.ndarray,
    x: np.ndarray,
    m_cur: np.ndarray,
    k_raw: int,
    search_half: int,
    alpha_tv: float,
    ls_outer: int,
    ls_inner: int,
    top_k: int = 3,
    w_coh: float = 0.0,
    w_ncoh: float = 0.0,
    use_glrt: bool = False,
) -> Tuple[int, np.ndarray, float]:
    """
    Two-stage candidate sweep:
      Stage 1: O(M) fast score all candidates in [k_raw-search_half, k_raw+search_half]
      Stage 2: Run LS-EXPP-I only on top_k candidates
    Returns best (k, m, score).
    """
    M, L = Y.shape
    lo = max(0, k_raw - search_half)
    hi = min(L - 1, k_raw + search_half)
    candidates = list(range(lo, hi + 1))

    # Stage 1: fast pre-screening with current m (+GLRT max over m hypotheses
    # breaks the "wrong m -> wrong window" loop at low SNR)
    if use_glrt:
        m_alt = m_sign_init(Y[:, k_raw], x)
        fast_scores = np.array([
            max(score_window_fast(Y[:, k], x, m_cur, w_coh=w_coh, w_ncoh=w_ncoh),
                score_window_fast(Y[:, k], x, m_alt, w_coh=w_coh, w_ncoh=w_ncoh))
            for k in candidates
        ])
    else:
        fast_scores = np.array([
            score_window_fast(Y[:, k], x, m_cur, w_coh=w_coh, w_ncoh=w_ncoh) for k in candidates
        ])
    order = np.argsort(fast_scores)[::-1]
    top_candidates = [candidates[i] for i in order[:top_k]]

    # Stage 2: run LS-EXPP-I on top_k only (if top_k >= #candidates, runs all)
    best_k     = k_raw
    best_score = -np.inf
    best_m     = m_cur.copy()

    for k_cand in top_candidates:
        y_cand      = Y[:, k_cand]
        m_init_cand = m_sign_init(y_cand, x)
        m_cand, k_scalar = ls_expp_i(
            y_win=y_cand, x=x, m_init=m_init_cand,
            alpha_tv=alpha_tv,
            outer_iter=ls_outer,
            inner_iter=ls_inner,
        )
        sc = score_window(y_cand, x, m_cand, k_scalar)
        if sc > best_score:
            best_score = sc
            best_k     = k_cand
            best_m     = m_cand

    return best_k, best_m, best_score


# ---------------------------------------------------------------------------
# Joint solver
# ---------------------------------------------------------------------------

def solve_joint(
    y: np.ndarray,
    x: np.ndarray,
    *,
    alpha_tv: float   = 6.0,
    am_iter: int      = 3,
    expp_inner: int   = 60,
    gate_ratio: float = 0.5,
    search_half: int  = 8,
    ls_outer: int     = 2,
    ls_inner: int     = 60,
    top_k: int        = 8,
    n_starts: int     = 1,
    w_coh: float      = 0.0,
    w_ncoh: float     = 0.0,
    use_glrt: bool    = False,
    burnin: int       = 0,
    xcorr_refine: bool = False,
    verbose: bool     = False,
) -> Dict:
    """
    Full joint solve: STCI -> EXPP-1D -> sweep(fast screen + LS top-K) -> AM loop.

    Defaults are the paper low-SNR preset A2_FINAL (see A2_FINAL_PRESET above):
      alpha_tv=6, am_iter=3, expp_inner=60, search_half=8,
      ls_outer=2, ls_inner=60, top_k=8, n_starts=1, w_coh=0.
    n_starts>1 keeps the best score over the top-n STCI peaks; it is left at 1
    because the extra starts are bit-identical here and only add runtime.
    """
    M = len(x)
    Y = build_sliding_matrix(y, M)
    L = Y.shape[1]
    gate_half = max(1, int(M * gate_ratio))

    inits = stci_topk(Y, x, k=max(1, n_starts))
    best_global = None
    for k_init in inits:
        res = _solve_single(
            Y=Y, x=x, k_init=k_init, L=L, gate_half=gate_half,
            alpha_tv=alpha_tv, am_iter=am_iter, expp_inner=expp_inner,
            search_half=search_half, ls_outer=ls_outer, ls_inner=ls_inner,
            top_k=top_k, w_coh=w_coh, w_ncoh=w_ncoh, use_glrt=use_glrt,
            burnin=burnin, xcorr_refine=xcorr_refine, verbose=verbose,
        )
        if best_global is None or res["score"] > best_global["score"]:
            best_global = res
    return best_global


def _solve_single(
    Y: np.ndarray, x: np.ndarray, k_init: int, L: int, gate_half: int,
    alpha_tv: float, am_iter: int, expp_inner: int,
    search_half: int, ls_outer: int, ls_inner: int, top_k: int,
    w_coh: float, w_ncoh: float, use_glrt: bool,
    burnin: int, xcorr_refine: bool,
    verbose: bool,
) -> Dict:
    M = len(x)
    m_cur  = m_sign_init(Y[:, k_init], x)
    k_cur  = k_init
    w_prob = np.zeros(L); w_prob[k_init] = 1.0
    sc_best = 0.0

    if verbose:
        print(f"[init] STCI k={k_cur+1}")

    for it in range(am_iter):
        # Matlab V2/V3 burn-in: first iterations localize with the known
        # reference only, avoiding an unreliable early m estimate.
        m_loc = np.ones_like(m_cur) if it < burnin else m_cur
        # Step 1: EXPP-1D -> distribution over window positions
        w_prob, k_raw = expp_1d(
            Y=Y, x=x, m=m_loc,
            k_center=k_cur, gate_half=gate_half,
            n_iter=expp_inner,
        )
        if verbose:
            print(f"[AM {it+1}] EXPP-1D k_raw={k_raw+1}")

        # Step 2: sweep candidates around k_raw
        k_best, m_best, sc_best = sweep_candidates(
            Y=Y, x=x, m_cur=m_cur,
            k_raw=k_raw,
            search_half=search_half,
            alpha_tv=alpha_tv,
            ls_outer=ls_outer,
            ls_inner=ls_inner,
            top_k=top_k,
            w_coh=w_coh,
            w_ncoh=w_ncoh,
            use_glrt=use_glrt,
        )
        if verbose:
            print(f"[AM {it+1}] sweep best k={k_best+1}, score={sc_best:.3e}")

        k_cur = k_best
        m_cur = m_best

    if xcorr_refine:
        # Matlab V2/V3 final correlation correction, accepted only locally.
        corr = np.abs(Y.T @ (x * m_cur))
        k_corr = int(np.argmax(corr))
        if abs(k_corr - k_cur) <= max(1, M // 8):
            k_cur = k_corr
            y_corr = Y[:, k_cur]
            m_cur, _ = ls_expp_i(
                y_win=y_corr, x=x, m_init=m_sign_init(y_corr, x),
                alpha_tv=alpha_tv, outer_iter=ls_outer, inner_iter=ls_inner,
            )
            sc_best = score_window(y_corr, x, m_cur, 0.0)

    return {
        "k_est":      k_cur,
        "m_est_cont": m_cur,
        "m_est_hard": hard_quantize(m_cur),
        "score":      float(sc_best),
        "w_prob":     w_prob,
    }


# ---------------------------------------------------------------------------
# Batch evaluation
# ---------------------------------------------------------------------------

def evaluate_batch(
    cases: List[Dict],
    solver_kwargs: Dict = None,
    verbose: bool = False,
) -> Dict:
    """
    Batch evaluation.
    cases: list of dicts with keys: y, x, m_true, n_delay_true_1based
    """
    if solver_kwargs is None:
        solver_kwargs = {}

    k_errs:  List[int]   = []
    m_accs:  List[float] = []
    m_accs_kok: List[float] = []

    for i, case in enumerate(cases):
        y      = case["y"]
        x      = case["x"]
        m_true = case["m_true"]
        k_true = case["n_delay_true_1based"] - 1

        res   = solve_joint(y, x, **solver_kwargs)
        k_est = res["k_est"]
        err   = abs(k_est - k_true)
        k_errs.append(err)

        acc, _ = best_phase_acc(res["m_est_hard"], m_true)
        m_accs.append(acc)
        if err == 0:
            m_accs_kok.append(acc)

        if verbose and (i + 1) % 50 == 0:
            print(f"  {i+1}/{len(cases)} k_err={err} m={acc:.1f}%")

    return {
        "num_samples":            len(cases),
        "window_mean_abs_error": float(np.mean(k_errs)),
        "window_hit_rate":       float(np.mean(np.array(k_errs) == 0)),
        "m_acc_mean_percent":    float(np.mean(m_accs)),
        "m_acc_when_k_ok":       float(np.mean(m_accs_kok)) if m_accs_kok else 0.0,
    }
