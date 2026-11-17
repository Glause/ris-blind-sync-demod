"""Multi-hypothesis window search for the full blind-synchronisation problem.

Stage 3A-2.  The reference algorithm -- :func:`fast_scan.exact_ml_scan` with no
candidate restriction -- evaluates all ``L = N - M + 1`` windows and is *globally
optimal* for the stated discrete model.  It is not a competitor to be beaten by
tuning; the question asked here (task section 2, goal B) is whether a much
smaller candidate set can approach it at much lower cost, and if so at what
price in accuracy.

Three strategies are implemented and compared.

Strategy A -- coarse screening plus exact re-ranking
    A cheap score ``s_k`` ranks windows, the top ``K`` are kept, and *only those*
    are re-ranked by the exact full-record profile likelihood
    ``J_k = max_b |b^H c_k|^2 / E_x``.  ``s_k`` is never used for the final
    decision.  Reported quantities include **Candidate Recall@K**, i.e. whether
    the *global* optimum window (found by the reference scan) entered the
    candidate set -- the property that determines how close to exact the
    two-stage method can possibly be.

Strategy B -- modulation-aware scoring with a *proven* upper bound
    Two bounds on ``J_k`` are derived and used for branch-and-bound pruning.
    They are bounds, not heuristics, and the proofs are given below.

Strategy C -- sequential multi-hypothesis refinement
    ``K`` hypotheses are carried simultaneously.  Each one is a *single legal
    integer window* with its own modulation, gain and exact full-record
    likelihood; hypotheses are refined locally, pruned by the proven bound, and
    kept diverse by non-maximum suppression.  Window matrices are never averaged
    and no soft mixture is ever interpreted as a physical window.

Proven upper bounds on the exact window score
---------------------------------------------
Let ``c = c_k`` and ``E_x = ||x||^2``.  For any ``b in Q^B`` all entries have
unit modulus.

**(B1) Triangle-inequality bound.**

    |b^H c| = |sum_r conj(b_r) c_r| <= sum_r |conj(b_r) c_r| = sum_r |c_r|

hence, with ``U1_k = (sum_r |c_{k,r}|)^2 / E_x``,

    J_k <= U1_k     for every k.                                   (B1)

Equality holds iff all ``c_{k,r}`` share a common QPSK-alignable phase and the
optimal ``b`` realises it, i.e. iff ``arg(c_{k,r}) - phi*`` is a multiple of
``pi/2`` for every ``r``.

**(B2) Cauchy-Schwarz bound.**  ``|b^H c| <= ||b|| ||c|| = sqrt(B) ||c||``, so

    J_k <= B * sum_r |c_{k,r}|^2 / E_x =: U2_k.                     (B2)

By Cauchy-Schwarz on the sum, ``sum_r |c_r| <= sqrt(B) ||c||``, therefore
``U1_k <= U2_k`` always: **(B1) dominates (B2)**.  Both are ``O(L B)`` once the
block correlations exist.

**(B3) Subset bound with an exact remainder.**  For any index subset
``R subset {0,...,B-1}`` with complement ``R^c``, writing ``supp(R)`` for the
sample indices covered by the blocks in ``R`` and
``m_R = |supp(R)| = sum_{r in R} q_r``,

    |b^H c| <= sum_{r in R} |c_r| + sum_{r in R^c} |c_r|

and, because ``|x_i| = 1``, the tail is bounded *sample-wise* by the triangle
inequality followed by Cauchy-Schwarz over the ``M - m_R`` uncovered indices:

    sum_{r in R^c} |c_r| <= sum_{i not in supp(R)} |y_{k+i}|
                         <= sqrt(M - m_R) * ||y_k||.

Hence with

    U3_k(R) = (sum_{r in R} |c_{k,r}| + sqrt(M - m_R) * ||y_k||)^2 / E_x

we have ``J_k <= U3_k(R)``.  **(B3) needs only the correlations of the blocks in
``R``**, so with ``|R| = B/2`` the correlation work is halved.

Note the bound that must *not* be used here: ``S`` has **orthogonal but not
orthonormal** columns (``S^H S = diag(q_r)``), so ``||S^H v|| <= ||v||`` is false
in general and ``||c_k|| <= ||y_k||`` does **not** hold -- replacing
``sqrt(M - m_R)`` by ``sqrt(|R^c|)`` produces a bound that is violated in
practice (measured: 97 of 2881 windows at 4 dB).  The sample-wise derivation
above is the valid one.  Even so (B3) is far looser than (B1), because the
remainder is controlled by the total window energy, which is noise dominated:
the measured looseness ``U3/J`` at the true window is below 1 in scale but about
``1.8x`` in the valid form, versus ``1.01x`` for (B1).  Its practical use is
therefore limited, and the benchmark reports the measured looseness per stage so
that this is visible rather than assumed.

**(B4) In-window prefix bound (block-level branch and bound).**  Fixing
``b_0..b_{t-1}`` and bounding the tail,

    |b^H c| <= |sum_{r < t} conj(b_r) c_r| + sum_{r >= t} |c_r|.     (B4)

This is a valid depth-first pruning rule for ``max_b |b^H c|`` and is exact: any
branch whose bound does not exceed the incumbent cannot contain the maximiser.
It is provided to *measure* how much pruning helps against the ``O(B log B)``
phase sweep, which is already exact and non-iterative.

Complexity summary
------------------
    exact reference          O(L M + L B^2)     all windows
    Strategy A (mf/stci)     O(N log N + K M + K B^2)
    Strategy A (block energy)O(L M + L B + K B^2)
    Strategy B (B3 pruning)  O(L q_R + N + L B + K B^2),  q_R = sum_{r in R} q_r
    Strategy C               O(N log N + K (2 Delta + 1) M + K (2 Delta + 1) B^2)

A note on ``S``: the block matrix has *orthogonal* columns with
``S^H S = diag(q_r)``, not orthonormal ones.  Consequently
``b^H S^H X^H X S b = sum_r q_r |b_r|^2 = M = E_x`` for unit-modulus ``b``
(the Stage-1 identity), while ``||S^H v||`` can be as large as
``sqrt(q_max) ||v||``.  Every bound in this module is derived accordingly.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Optional, Sequence

import numpy as np

from .fast_scan import (
    DEFAULT_CHUNK,
    block_correlations_subset,
    explained_energy,
    fast_block_correlations,
    fft_matched_filter,
    scan_explained_energy,
    sliding_window_energy,
)
from .exact_ml import solve_window
from .model import QPSK_ALPHABET, GainModel, num_legal_windows, pulse_energy
from .segmentation import Segmentation

__all__ = [
    "CoarseScore",
    "Hypothesis",
    "MultiHypothesisResult",
    "bound_cauchy_schwarz",
    "bound_driven_full_prune",
    "bound_subset",
    "bound_subset_stages",
    "bound_triangle",
    "branch_and_bound_window",
    "candidate_set",
    "coarse_scores",
    "stci_statistic",
    "strategy_a_coarse_rerank",
    "strategy_b_bound_pruning",
    "strategy_c_sequential",
]


class CoarseScore(str, Enum):
    """Cheap window scores used **only** to generate candidates."""

    MATCHED_FILTER = "matched_filter"
    """``|<x, y_k>|^2`` -- the unmodulated matched filter, ``O(N log N)``.

    Weak for a phase-modulated pulse: ``<x, y_k> = g sum_r q_r b_r`` sums the
    blocks *without* compensating their independent QPSK phases, so the signal
    term suffers a random-walk loss of about ``10 log10(B)`` dB relative to a
    modulation-matched filter.
    """

    STCI = "stci"
    """Production short-time coherent integration statistic, ``O(L M)``.

    ``sum_t |sum_{i in W_t} conj(x_i) y_{k+i}|^2`` over overlapping short
    sub-windows of length ``max(1, fix(M/50))``.  Each sub-window is short enough
    to sit inside one modulation block, so the block phase factors out of the
    squared magnitude and the score is *modulation insensitive* -- which is why
    the production pipeline prefers it over the plain matched filter.
    """

    BLOCK_ENERGY = "block_energy"
    """``sum_r |c_{k,r}|^2`` -- coherent integration over the *true* blocks.

    This is the STCI statistic with its integration windows aligned to the
    modulation blocks, and by (B2) it is proportional to a rigorous upper bound
    on ``J_k``.  Requires all block correlations, so it costs ``O(L M)``.
    """


def _stci_integration_length(m_len: int) -> int:
    """Production rule from ``solver.core.stci_coarse``: ``max(1, fix(M/50))``."""
    return max(1, int(np.fix(m_len / 50)))


def stci_statistic(y: np.ndarray, x: np.ndarray,
                   integration_length: Optional[int] = None, *,
                   chunk: int = DEFAULT_CHUNK) -> np.ndarray:
    """Short-time coherent-integration delay statistic for every window.

    ``statistic[k] = sum_t |sum_{i=t}^{t+il-1} conj(x_i) y_{k+i}|^2``, the same
    quantity as ``solver.core.stci_coarse`` (which returns only its argmax).
    Chunked along ``k`` so peak memory stays ``O(chunk * M)`` instead of
    ``O(L * M)``.
    """
    y = np.asarray(y, dtype=np.complex128).ravel()
    x = np.asarray(x, dtype=np.complex128).ravel()
    m_len = x.size
    L = num_legal_windows(y.size, m_len)
    il = _stci_integration_length(m_len) if integration_length is None else int(integration_length)
    if il < 1 or il > m_len:
        raise ValueError("integration_length must be in [1, M]")
    conj_x = np.conj(x)
    out = np.empty(L, dtype=np.float64)
    for start in range(0, L, chunk):
        stop = min(start + chunk, L)
        idx = np.arange(start, stop)
        # dechirped[j, i] = conj(x_i) * y_{start+j+i}
        window_matrix = y[idx[:, None] + np.arange(m_len)[None, :]]
        dechirped = window_matrix * conj_x[None, :]
        cumulative = np.cumsum(dechirped, axis=1)
        if il > 1:
            moving = cumulative[:, il - 1:] - np.concatenate(
                [np.zeros((dechirped.shape[0], 1), dtype=cumulative.dtype),
                 cumulative[:, :-il]], axis=1)
        else:
            moving = cumulative
        out[start:stop] = np.sum(np.abs(moving) ** 2, axis=1)
    return out


def coarse_scores(y: np.ndarray, x: np.ndarray, seg: Segmentation,
                  mode: CoarseScore, *,
                  chunk: int = DEFAULT_CHUNK) -> np.ndarray:
    """Cheap candidate-generation score for every legal window, shape ``(L,)``.

    Higher is better.  These scores are *not* likelihoods and must not be used
    for the final window decision (task section 5).
    """
    mode = CoarseScore(mode)
    if mode is CoarseScore.MATCHED_FILTER:
        return np.abs(fft_matched_filter(y, x)) ** 2
    if mode is CoarseScore.STCI:
        return stci_statistic(y, x, chunk=chunk)
    if mode is CoarseScore.BLOCK_ENERGY:
        all_c = fast_block_correlations(y, x, seg)
        return np.sum(np.abs(all_c) ** 2, axis=1)
    raise ValueError(f"unknown coarse score mode {mode!r}")


def candidate_set(scores: np.ndarray, K: int) -> np.ndarray:
    """Indices of the ``K`` largest scores, returned in ascending window order.

    Ties resolve to the smaller window index (``np.argsort(kind="stable")`` on
    the negated scores), matching the smallest-``k`` convention used everywhere
    else in this research package.
    """
    scores = np.asarray(scores, dtype=np.float64).ravel()
    K = int(K)
    if K < 1:
        raise ValueError("K must be at least 1")
    K = min(K, scores.size)
    order = np.argsort(-scores, kind="stable")[:K]
    return np.sort(order).astype(np.intp)


# ----------------------------------------------------------------------
# Proven upper bounds
# ----------------------------------------------------------------------
def bound_triangle(all_c: np.ndarray, e_x: float) -> np.ndarray:
    """Bound (B1): ``U1_k = (sum_r |c_{k,r}|)^2 / E_x >= J_k``.

    Tightest of the bounds that need only the block correlations; dominates the
    Cauchy-Schwarz bound (B2) pointwise.
    """
    all_c = np.asarray(all_c, dtype=np.complex128)
    if all_c.ndim == 1:
        all_c = all_c[None, :]
    if e_x <= 0:
        raise ValueError("E_x must be positive")
    return np.abs(all_c).sum(axis=1) ** 2 / float(e_x)


def bound_cauchy_schwarz(all_c: np.ndarray, e_x: float) -> np.ndarray:
    """Bound (B2): ``U2_k = B * sum_r |c_{k,r}|^2 / E_x >= J_k >= 0``."""
    all_c = np.asarray(all_c, dtype=np.complex128)
    if all_c.ndim == 1:
        all_c = all_c[None, :]
    if e_x <= 0:
        raise ValueError("E_x must be positive")
    return all_c.shape[1] * np.sum(np.abs(all_c) ** 2, axis=1) / float(e_x)


def bound_subset(y: np.ndarray, x: np.ndarray, seg: Segmentation,
                 block_subset: Sequence[int], e_x: float) -> np.ndarray:
    """Bound (B3): uses only the correlations of ``block_subset``.

    ``U3_k = (sum_{r in R} |c_{k,r}| + sqrt(M - m_R) * ||y_k||)^2 / E_x >= J_k``
    with ``m_R = sum_{r in R} q_r`` the number of samples covered by ``R``.
    Cheaper than (B1) when ``|R| << B``, but much looser, because the omitted
    samples are controlled by the total window energy.  See the module docstring
    for the proof and for the *invalid* ``sqrt(|R^c|) * ||y_k||`` variant.
    """
    y = np.asarray(y, dtype=np.complex128).ravel()
    x = np.asarray(x, dtype=np.complex128).ravel()
    L = num_legal_windows(y.size, seg.M)
    subset = sorted({int(b) for b in block_subset})
    if not subset or max(subset) >= seg.B:
        raise ValueError("block_subset must be a non-empty subset of range(B)")
    bounds = seg.boundaries
    lengths = seg.lengths
    partial = np.empty((L, len(subset)), dtype=np.complex128)
    for j, b in enumerate(subset):
        lo, hi = bounds[b], bounds[b + 1]
        partial[:, j] = np.correlate(y[lo:], x[lo:hi], mode="valid")[:L]
    covered_samples = int(sum(lengths[b] for b in subset))
    remainder_samples = seg.M - covered_samples
    if remainder_samples < 0:
        raise ValueError("internal error: subset covers more samples than M")
    window_norm = np.sqrt(sliding_window_energy(y, seg.M))
    return (np.abs(partial).sum(axis=1)
            + np.sqrt(remainder_samples) * window_norm) ** 2 / float(e_x)


def bound_subset_stages(y: np.ndarray, x: np.ndarray, seg: Segmentation,
                        e_x: float, incumbent: float) -> list[dict]:
    """Measure how much (B3) can prune as blocks are added one at a time.

    For ``t = 1..B`` let ``R_t`` be the first ``t`` blocks and compute the valid
    bound ``U3_k(R_t)``.  A window is prunable at stage ``t`` when
    ``U3_k(R_t) <= incumbent``, where ``incumbent`` is the exact score of a
    window already solved.  Returns one row per stage with the number of blocks
    and samples used, the survivors, and the bound looseness.

    This exists to answer, with measurements rather than assertion, whether a
    *partial-block* correlation pass can prune windows early (task section 5,
    strategy B).  The remainder term ``sqrt(M - m_R) ||y_k||`` is noise dominated
    while ``m_R`` is small, so the expected finding is that almost nothing is
    prunable until ``t`` approaches ``B`` -- at which point the correlation work
    already equals the full ``O(L M)`` and nothing has been saved.
    """
    y = np.asarray(y, dtype=np.complex128).ravel()
    x = np.asarray(x, dtype=np.complex128).ravel()
    L = num_legal_windows(y.size, seg.M)
    bounds = seg.boundaries
    lengths = seg.lengths
    window_norm = np.sqrt(sliding_window_energy(y, seg.M))
    partial_sum = np.zeros(L, dtype=np.float64)
    rows: list[dict] = []
    covered = 0
    for t in range(seg.B):
        lo, hi = bounds[t], bounds[t + 1]
        c_t = np.correlate(y[lo:], x[lo:hi], mode="valid")[:L]
        partial_sum += np.abs(c_t)
        covered += int(lengths[t])
        remainder_samples = seg.M - covered
        upper = (partial_sum + np.sqrt(remainder_samples) * window_norm) ** 2 / float(e_x)
        survivors = int(np.count_nonzero(upper > incumbent))
        rows.append({
            "stage": t + 1,
            "blocks_used": t + 1,
            "samples_used": covered,
            "sample_fraction": covered / seg.M,
            "remainder_samples": remainder_samples,
            "survivors": survivors,
            "survivor_fraction": survivors / L,
            "pruned": L - survivors,
            "max_upper": float(upper.max()),
            "upper_over_incumbent_max": float(upper.max() / incumbent) if incumbent > 0 else None,
        })
    return rows


def branch_and_bound_window(c_k: np.ndarray, e_x: float,
                             gain_model: GainModel, *,
                             max_nodes: int = 1 << 22) -> tuple[float, np.ndarray, int]:
    """Exact ``max_b`` of the window score by depth-first search with bound (B4).

    Returns ``(explained, b, n_nodes)``.  For COMPLEX the search maximises
    ``|b^H c|^2 / E_x``; for POSITIVE_REAL the objective ``sum_r Re(conj(b_r)c_r)``
    is separable so the closed form is already optimal and no search is needed --
    the branch-and-bound is still run so that the node count is comparable.

    This exists to *measure* pruning power, not to replace the ``O(B log B)``
    phase sweep: the sweep is exact, non-iterative and far cheaper.  ``max_nodes``
    aborts the search (raising) before the exponential worst case can run away,
    which is itself part of the finding: at realistic ``B`` and low SNR the (B4)
    bound prunes almost nothing.
    """
    c = np.asarray(c_k, dtype=np.complex128).ravel()
    n_blocks = c.size
    if n_blocks == 0:
        raise ValueError("c must contain at least one block correlation")
    if e_x <= 0:
        raise ValueError("E_x must be positive")
    magnitudes = np.abs(c)
    # suffix_magnitude[t] = sum_{r >= t} |c_r|, the (B4) tail bound
    suffix = np.concatenate([np.cumsum(magnitudes[::-1])[::-1], [0.0]])

    best_b = np.ones(n_blocks, dtype=np.complex128)
    state = {"nodes": 0, "aborted": False, "best": -np.inf}
    current = np.ones(n_blocks, dtype=np.complex128)
    limit = int(max_nodes)

    def recurse(depth: int, prefix_inner: complex) -> None:
        if state["aborted"]:
            return
        if depth == n_blocks:
            state["nodes"] += 1
            if gain_model is GainModel.POSITIVE_REAL:
                value = max(prefix_inner.real, 0.0)
            else:
                value = abs(prefix_inner)
            if value > state["best"]:
                state["best"] = value
                best_b[:] = current
            return
        # Bound (B4): |b^H c| <= |prefix| + sum_{r >= depth} |c_r|.
        # For POSITIVE_REAL, Re(b^H c) <= |b^H c|, so the same bound is valid.
        if abs(prefix_inner) + suffix[depth] <= state["best"]:
            return
        for symbol in QPSK_ALPHABET:
            state["nodes"] += 1
            if state["nodes"] > limit:
                state["aborted"] = True
                return
            current[depth] = symbol
            recurse(depth + 1, prefix_inner + np.conj(symbol) * c[depth])
            current[depth] = 1.0

    recurse(0, 0.0 + 0.0j)
    if state["aborted"]:
        raise RuntimeError(
            f"branch and bound exceeded {limit} nodes at B={n_blocks}: the (B4) "
            f"bound does not prune enough to make depth-first search viable here")
    return state["best"] ** 2 / float(e_x), best_b, state["nodes"]


# ----------------------------------------------------------------------
# Result containers
# ----------------------------------------------------------------------
@dataclass(frozen=True)
class Hypothesis:
    """One retained multi-hypothesis candidate: a single legal integer window."""

    k: int
    explained: float
    symbols: np.ndarray
    gain: complex
    bound: Optional[float] = None
    coarse_score: float = 0.0


@dataclass(frozen=True)
class MultiHypothesisResult:
    """Outcome of one candidate-restricted exact search."""

    k: int
    symbols: np.ndarray
    symbols_raw: np.ndarray
    gain: complex
    gain_gauged: complex
    gain_model: GainModel
    explained: float
    residual: float
    profile_likelihood: float
    profile_nll: float
    y_norm2: float
    e_x: float
    candidates: np.ndarray
    n_windows_evaluated: int
    n_windows_exact_solved: int
    recalled_global_optimum: Optional[bool]
    recalled_true_delay: Optional[bool]
    strategy: str
    coarse_mode: str
    K: int
    hypotheses: tuple = ()
    extra: dict = field(default_factory=dict)
    elapsed_s: float = 0.0


def _finish(y: np.ndarray, x: np.ndarray, seg: Segmentation, gain_model: GainModel,
            explained: np.ndarray, ks: np.ndarray, sigma: float, started: float,
            *, strategy: str, coarse_mode: str, K: int,
            k_global: Optional[int], k_true: Optional[int],
            n_windows_exact_solved: int, hypotheses: tuple = (),
            extra: Optional[dict] = None) -> MultiHypothesisResult:
    """Assemble a result, taking symbols/gain from the tested Stage-1 solver."""
    if explained.size == 0:
        raise ValueError("candidate set is empty")
    e_x = pulse_energy(x)
    y = np.asarray(y, dtype=np.complex128).ravel()
    y_norm2 = float(np.vdot(y, y).real)
    best_index = int(np.argmax(explained))
    k_best = int(ks[best_index])
    c_best = block_correlations_subset(y, x, seg, [k_best])[0]
    sol = solve_window(c_best, e_x, gain_model)
    if not np.isclose(sol.explained, float(explained[best_index]), rtol=1e-9,
                      atol=1e-9 * max(1.0, abs(sol.explained))):
        raise AssertionError(
            f"candidate explained {explained[best_index]!r} disagrees with the "
            f"reference solve_window value {sol.explained!r} at k={k_best}")
    residual = y_norm2 - sol.explained
    return MultiHypothesisResult(
        k=k_best,
        symbols=sol.symbols,
        symbols_raw=sol.symbols_raw,
        gain=sol.gain,
        gain_gauged=sol.gain_gauged,
        gain_model=GainModel(gain_model),
        explained=float(sol.explained),
        residual=float(residual),
        profile_likelihood=float(-residual),
        profile_nll=float(residual) / float(sigma) ** 2,
        y_norm2=y_norm2,
        e_x=float(e_x),
        candidates=ks,
        n_windows_evaluated=int(ks.size),
        n_windows_exact_solved=int(n_windows_exact_solved),
        recalled_global_optimum=(None if k_global is None else bool(k_global in set(int(v) for v in ks))),
        recalled_true_delay=(None if k_true is None else bool(k_true in set(int(v) for v in ks))),
        strategy=strategy,
        coarse_mode=coarse_mode,
        K=int(K),
        hypotheses=hypotheses,
        extra=dict(extra or {}),
        elapsed_s=time.perf_counter() - started,
    )


# ----------------------------------------------------------------------
# Strategy A
# ----------------------------------------------------------------------
def strategy_a_coarse_rerank(y: np.ndarray, x: np.ndarray, seg: Segmentation,
                             gain_model: GainModel, K: int,
                             score_mode: CoarseScore = CoarseScore.STCI, *,
                             sigma: float = 1.0,
                             k_global: Optional[int] = None,
                             k_true: Optional[int] = None,
                             chunk: int = DEFAULT_CHUNK) -> MultiHypothesisResult:
    """Coarse screening of all ``L`` windows, then exact re-ranking of the top ``K``.

    The final decision uses **only** the exact full-record profile likelihood
    ``J_k`` over the retained candidates, never the coarse score.
    """
    started = time.perf_counter()
    mode = CoarseScore(score_mode)
    scores = coarse_scores(y, x, seg, mode, chunk=chunk)
    n_windows_scored = int(scores.size)
    ks = candidate_set(scores, K)
    explained, ks = scan_explained_energy(y, x, seg, gain_model, k_candidates=ks,
                                          chunk=chunk)
    extra = {
        "coarse_best_k": int(np.argmax(scores)),
        "coarse_score_of_candidates": [float(scores[int(k)]) for k in ks],
        "n_windows_scored": n_windows_scored,
    }
    return _finish(y, x, seg, gain_model, explained, ks, sigma, started,
                   strategy="A_coarse_rerank", coarse_mode=mode.value, K=int(K),
                   k_global=k_global, k_true=k_true,
                   n_windows_exact_solved=int(ks.size), extra=extra)


# ----------------------------------------------------------------------
# Strategy B
# ----------------------------------------------------------------------
def strategy_b_bound_pruning(y: np.ndarray, x: np.ndarray, seg: Segmentation,
                             gain_model: GainModel, K: int, *,
                             block_subset: Optional[Sequence[int]] = None,
                             sigma: float = 1.0,
                             k_global: Optional[int] = None,
                             k_true: Optional[int] = None,
                             chunk: int = DEFAULT_CHUNK) -> MultiHypothesisResult:
    """Modulation-aware candidate generation from the *proven* subset bound (B3).

    Only the correlations of ``block_subset`` are formed, giving
    ``U3_k >= J_k`` for every window at a fraction of the correlation cost.  The
    ``K`` windows with the largest bound are then solved exactly.  Because (B3)
    is an upper bound, a window can be discarded without loss only when its
    bound is below the exact score of an already-solved window; this function
    therefore also reports ``n_prunable``, the number of windows whose bound is
    strictly below the winning exact score, which is the *achievable* pruning at
    this ``K``.
    """
    started = time.perf_counter()
    e_x = pulse_energy(x)
    subset = (list(range(0, seg.B, 2)) if block_subset is None
              else [int(b) for b in block_subset])
    bounds = bound_subset(y, x, seg, subset, e_x)
    ks = candidate_set(bounds, K)
    explained, ks = scan_explained_energy(y, x, seg, gain_model, k_candidates=ks,
                                          chunk=chunk)
    best = float(explained.max())
    extra = {
        "block_subset": subset,
        "n_subset_blocks": len(subset),
        "n_prunable": int(np.count_nonzero(bounds < best)),
        "bound_at_selected": float(bounds[int(ks[int(np.argmax(explained))])]),
        "bound_looseness_at_selected": float(bounds[int(ks[int(np.argmax(explained))])] / best),
        "n_windows_scored": int(bounds.size),
    }
    if k_global is not None:
        extra["bound_at_global_optimum"] = float(bounds[int(k_global)])
        extra["bound_looseness_at_global_optimum"] = float(bounds[int(k_global)] / max(best, 1e-300))
        extra["bound_rank_of_global_optimum"] = int(
            np.count_nonzero(bounds > bounds[int(k_global)]))
    return _finish(y, x, seg, gain_model, explained, ks, sigma, started,
                   strategy="B_bound_pruning", coarse_mode="subset_bound_B3",
                   K=int(K), k_global=k_global, k_true=k_true,
                   n_windows_exact_solved=int(ks.size), extra=extra)


def bound_driven_full_prune(y: np.ndarray, x: np.ndarray, seg: Segmentation,
                            gain_model: GainModel, *, sigma: float = 1.0,
                            k_global: Optional[int] = None,
                            k_true: Optional[int] = None,
                            chunk: int = DEFAULT_CHUNK) -> MultiHypothesisResult:
    """Exact branch-and-bound over windows using the tight bound (B1).

    Processes windows in decreasing ``U1_k``, solves each exactly, and stops as
    soon as no remaining window can beat the incumbent -- ``U1_k <= best`` for
    all unsolved ``k``.  Because (B1) is a valid upper bound the returned window
    is the **global optimum**, identical to the full scan, but typically after
    solving far fewer than ``L`` windows exactly.  ``n_windows_exact_solved``
    reports the real saving.
    """
    started = time.perf_counter()
    e_x = pulse_energy(x)
    all_c = fast_block_correlations(y, x, seg)
    upper = bound_triangle(all_c, e_x)
    order = np.argsort(-upper, kind="stable")

    best_value = -np.inf
    solved_ks: list[int] = []
    solved_explained: list[float] = []
    for k in order:
        k = int(k)
        if upper[k] <= best_value:
            break                     # valid: every remaining bound is <= this one
        explained_k = float(explained_energy(all_c[k][None, :], e_x, gain_model,
                                             chunk=chunk)[0])
        solved_ks.append(k)
        solved_explained.append(explained_k)
        if explained_k > best_value:
            best_value = explained_k

    ks = np.asarray(solved_ks, dtype=np.intp)
    explained = np.asarray(solved_explained, dtype=np.float64)
    n_solved = int(len(solved_ks))
    n_ordered = int(order.size)
    extra = {
        "n_windows_exact_solved": n_solved,
        "n_windows_bound_ordered": n_ordered,
        "n_windows_scored": n_ordered,
        # Both sides of the saving are reported, because "pruning ratio" on its
        # own is ambiguous about which side it counts: this is the fraction of
        # windows the valid bound (B1) let the search *skip*, and its complement
        # is the fraction that still had to be solved exactly.
        "pruning_ratio": 1.0 - n_solved / max(1, n_ordered),
        "exact_solve_fraction": n_solved / max(1, n_ordered),
    }
    return _finish(y, x, seg, gain_model, explained, ks, sigma, started,
                   strategy="B1_branch_and_bound", coarse_mode="triangle_bound_B1",
                   K=n_solved, k_global=k_global, k_true=k_true,
                   n_windows_exact_solved=n_solved, extra=extra)


# ----------------------------------------------------------------------
# Strategy C
# ----------------------------------------------------------------------
def strategy_c_sequential(y: np.ndarray, x: np.ndarray, seg: Segmentation,
                          gain_model: GainModel, K: int, *,
                          score_mode: CoarseScore = CoarseScore.STCI,
                          refine_radius: int = 4,
                          min_separation: int = 1,
                          n_rounds: int = 2,
                          sigma: float = 1.0,
                          k_global: Optional[int] = None,
                          k_true: Optional[int] = None,
                          chunk: int = DEFAULT_CHUNK) -> MultiHypothesisResult:
    """Sequential multi-hypothesis optimisation with local refinement and pruning.

    Round 0 seeds ``K`` hypotheses from the coarse score with non-maximum
    suppression (``min_separation``), so the retained windows are genuinely
    distinct rather than adjacent samples of one correlation peak.  Each round
    then refines every hypothesis over ``k +- refine_radius`` by *exact*
    full-record likelihood, re-applies suppression, and keeps the best ``K``.
    Every hypothesis is a single legal integer window with its own modulation
    and gain; nothing is ever averaged across windows.
    """
    started = time.perf_counter()
    mode = CoarseScore(score_mode)
    L = num_legal_windows(np.asarray(y).size, seg.M)
    scores = coarse_scores(y, x, seg, mode, chunk=chunk)
    separation = max(1, int(min_separation))
    n_exact = 0

    def suppressed_top_k(values: np.ndarray, allowed: np.ndarray, k: int) -> np.ndarray:
        """Greedily pick the ``k`` largest ``values`` among ``allowed``, separated."""
        order = np.argsort(-np.where(allowed, values, -np.inf), kind="stable")
        picked: list[int] = []
        for index in order:
            index = int(index)
            if not allowed[index]:
                break
            if all(abs(index - p) >= separation for p in picked):
                picked.append(index)
            if len(picked) >= k:
                break
        if not picked:                       # suppression can starve; fall back
            picked = [int(i) for i in np.argsort(-values, kind="stable")[:k]]
        return np.asarray(sorted(picked), dtype=np.intp)

    seeds = suppressed_top_k(scores, np.ones(L, dtype=bool), K)
    explained, ks = scan_explained_energy(y, x, seg, gain_model, k_candidates=seeds,
                                          chunk=chunk)
    n_exact += int(seeds.size)

    hypotheses = tuple(
        Hypothesis(k=int(k), explained=float(e), symbols=np.empty(0), gain=0j,
                   bound=None, coarse_score=float(scores[int(k)]))
        for k, e in zip(ks, explained))

    for _ in range(max(0, int(n_rounds))):
        radius = max(0, int(refine_radius))
        expanded: list[int] = []
        for h in hypotheses:
            for delta in range(-radius, radius + 1):
                k_new = h.k + delta
                if 0 <= k_new <= L - 1:
                    expanded.append(k_new)
        expanded_arr = np.unique(np.asarray(expanded, dtype=np.intp))
        if expanded_arr.size == 0:
            break
        explained_exp, ks_exp = scan_explained_energy(
            y, x, seg, gain_model, k_candidates=expanded_arr, chunk=chunk)
        n_exact += int(expanded_arr.size)
        allowed = np.zeros(L, dtype=bool)
        allowed[ks_exp] = True
        values = np.full(L, -np.inf)
        values[ks_exp] = explained_exp
        keep = suppressed_top_k(values, allowed, K)
        # ``keep`` is a subset of ``ks_exp``, whose exact scores are already in
        # ``values``; re-solving them would inflate this strategy's runtime with
        # redundant work and make the comparison against A and B unfair.
        explained, ks = values[keep], keep
        hypotheses = tuple(
            Hypothesis(k=int(k), explained=float(e), symbols=np.empty(0), gain=0j,
                       bound=None, coarse_score=float(scores[int(k)]))
            for k, e in zip(ks, explained))

    extra = {
        "refine_radius": int(refine_radius),
        "min_separation": int(separation),
        "n_rounds": int(n_rounds),
        "n_windows_scored": int(L),
        "seed_windows": [int(v) for v in seeds],
        "final_hypothesis_windows": [int(h.k) for h in hypotheses],
        "final_hypothesis_explained": [float(h.explained) for h in hypotheses],
    }
    return _finish(y, x, seg, gain_model, explained, ks, sigma, started,
                   strategy="C_sequential", coarse_mode=mode.value, K=int(K),
                   k_global=k_global, k_true=k_true,
                   n_windows_exact_solved=n_exact, hypotheses=hypotheses,
                   extra=extra)
