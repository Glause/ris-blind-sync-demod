"""The ``alpha`` phase-transition prior: what it is, and how it is handled.

``alpha`` is **not** a physical modulation parameter.  The historical regulariser

    (alpha/2) * sum_{i=1}^{M-1} |m_{i+1} - m_i|^2  =  (alpha/2) * ||D_M m||_2^2

acts on the *sampled* modulation ``m``.  For a piecewise-constant
``m = S b`` every within-block difference vanishes and each block boundary
contributes exactly once, regardless of the block lengths:

    ||D_M S b||_2^2 = ||D_b b||_2^2 = sum_{r=1}^{B-1} |b_{r+1} - b_r|^2 .

So ``alpha`` is the weight of a **neighbouring-block phase-transition penalty**.
For QPSK the raw transition costs ``|b_{r+1} - b_r|^2 = 2 - 2 cos(delta)`` are

    delta = 0     -> 0
    delta = +-90  -> 2
    delta = 180   -> 4

and ``exp(-(alpha/2) * cost)`` gives the unnormalised Gibbs/Markov transition
weights ``1, exp(-alpha), exp(-2 alpha)``.  A positive ``alpha`` therefore
encodes a prior that neighbouring blocks prefer the same phase.

Policy enforced by this module
------------------------------
* The generator draws block phases i.i.d. uniform from ``Q``, so the ML main
  model is ``alpha = 0`` (``ALPHA_MAIN_MODEL``).  No result may be improved by
  tuning ``alpha`` away from that value.
* ``alpha > 0`` is only a *prior-mismatched extension*, implemented separately
  and always reported separately.
* ``LEGACY_ALPHA_TV = 6.0`` reproduces the historical production setting and is
  used only as an old-algorithm control, never as a tuned value.
* The identity above holds for the *un-normalised* difference operator.  A
  continuous-time derivative regulariser that divides differences by the
  sampling interval ``1/F_s`` carries its own ``F_s`` scaling and must **not**
  reuse the same ``alpha`` number; see PROPOSAL.md section 5.2.

Optimisation status for ``alpha > 0``
-------------------------------------
With ``alpha = 0`` the modulation subproblem is solved exactly by the phase
sweep.  With ``alpha > 0`` the penalised profile objective

    max_{b in Q^B}  explained(b) - (alpha/2) * ||D_b b||^2,
    explained(b) = |b^H c|^2 / E_x        (complex gain)
                 = [Re(b^H c)]_+^2 / E_x  (positive-real gain)

is **not** separable at fixed phase, because ``explained`` is a quadratic
function of the *sum* ``b^H c`` while the prior couples neighbours.  At fixed
``phi`` the linearised inner problem

    max_b  Re(e^{-j phi} b^H c) - (alpha/2) * ||D_b b||^2

*is* a 4-state chain and is solved exactly by :func:`dp_fixed_phase` in
``O(|Q|^2 B)``.  Sweeping ``phi`` over a grid on top of that DP is a
**heuristic**: it returns a feasible ``b`` and its true penalised objective, and
no global optimality is claimed for it.  The exact reference for ``alpha > 0``
is :func:`brute_force_map`, which enumerates ``4^B`` and is only affordable for
small ``B``.
"""
from __future__ import annotations

import itertools
from typing import Optional

import numpy as np

from .model import QPSK_ALPHABET, GainModel
from .phase_sweep import exact_phase_sweep, max_positive_real, recover_symbols
from .segmentation import Segmentation, block_difference_operator, difference_operator, expand_symbols

__all__ = [
    "ALPHA_MAIN_MODEL",
    "LEGACY_ALPHA_TV",
    "alpha_zero_dp_matches_sweep",
    "brute_force_map",
    "dp_fixed_phase",
    "gibbs_transition_weights",
    "grid_dp_map",
    "penalised_objective",
    "sampled_difference_identity",
    "transition_cost",
    "transition_cost_table",
    "transition_matrix",
]

#: The ML main model for i.i.d. uniform QPSK blocks: no sequence prior.
ALPHA_MAIN_MODEL: float = 0.0

#: Historical production regularisation weight; control only, never tuned.
LEGACY_ALPHA_TV: float = 6.0


def transition_cost(b: np.ndarray) -> float:
    """``||D_b b||^2 = sum_r |b_{r+1} - b_r|^2`` (raw, without the ``alpha/2``)."""
    b = np.asarray(b, dtype=np.complex128).ravel()
    if b.size < 2:
        return 0.0
    d = np.diff(b)
    return float(np.vdot(d, d).real)


def transition_cost_table() -> dict:
    """QPSK transition costs ``|q' - q|^2`` keyed by the phase difference in degrees."""
    table = {}
    for q in QPSK_ALPHABET:
        for qp in QPSK_ALPHABET:
            delta_deg = int(round(float(np.angle(qp * np.conj(q))) * 180.0 / np.pi)) % 360
            table[delta_deg] = float(abs(qp - q) ** 2)
    return table


def transition_matrix(alpha: float) -> np.ndarray:
    """``T[s', s] = (alpha/2) * |Q[s] - Q[s']|^2``, the DP pairwise cost."""
    q = QPSK_ALPHABET
    diff = q[None, :] - q[:, None]
    return 0.5 * float(alpha) * (np.abs(diff) ** 2)


def gibbs_transition_weights(alpha: float) -> dict:
    """Unnormalised Markov transition weights ``exp(-(alpha/2) * cost)``."""
    table = transition_cost_table()
    return {deg: float(np.exp(-0.5 * float(alpha) * cost)) for deg, cost in sorted(table.items())}


def penalised_objective(b: np.ndarray, c: np.ndarray, e_x: float, alpha: float,
                        gain_model: GainModel) -> float:
    """``explained(b) - (alpha/2) ||D_b b||^2`` -- the MAP objective to maximise."""
    inner = complex(np.vdot(np.asarray(b, dtype=np.complex128),
                            np.asarray(c, dtype=np.complex128)))
    if gain_model is GainModel.COMPLEX:
        explained = abs(inner) ** 2 / e_x
    elif gain_model is GainModel.POSITIVE_REAL:
        explained = max(inner.real, 0.0) ** 2 / e_x
    else:
        raise ValueError(f"unknown gain model {gain_model!r}")
    return explained - 0.5 * float(alpha) * transition_cost(b)


def sampled_difference_identity(seg: Segmentation, b: np.ndarray) -> dict:
    """Verify ``||D_M S b||^2 == ||D_b b||^2`` for arbitrary (unequal) block lengths.

    Computes both sides explicitly: the left from the length-``M`` sampled
    modulation, the right from the length-``B`` symbol vector.  The identity is
    exact because within-block differences vanish and each block boundary is
    crossed exactly once.
    """
    b = np.asarray(b, dtype=np.complex128).ravel()
    m = expand_symbols(seg, b)
    d_m = difference_operator(seg.M) @ m
    d_b = block_difference_operator(seg.B) @ b
    left = float(np.vdot(d_m, d_m).real)
    right = float(np.vdot(d_b, d_b).real)
    return {
        "sampled": left,
        "block": right,
        "violation": abs(left - right),
        "M": int(seg.M),
        "B": int(seg.B),
        "lengths": [int(q) for q in seg.lengths],
    }


# ----------------------------------------------------------------------
# Exact reference (exponential) and the 4-state chain DP
# ----------------------------------------------------------------------
def brute_force_map(c: np.ndarray, e_x: float, alpha: float,
                    gain_model: GainModel) -> dict:
    """Exact ``argmax`` of the penalised objective over all ``4^B`` sequences.

    The only globally exact ``alpha > 0`` solver available here; cost ``O(4^B)``.
    Ties resolve to the lexicographically first index tuple (strict ``>``).
    """
    c = np.asarray(c, dtype=np.complex128).ravel()
    best_value = -np.inf
    best_b = np.ones(c.size, dtype=np.complex128)
    for indices in itertools.product(range(QPSK_ALPHABET.size), repeat=c.size):
        b = QPSK_ALPHABET[list(indices)]
        value = penalised_objective(b, c, e_x, alpha, gain_model)
        if value > best_value:
            best_value, best_b = value, b
    return {
        "value": float(best_value),
        "symbols": best_b,
        "alpha": float(alpha),
        "gain_model": gain_model.value,
        "exact": True,
        "n_enumerated": int(QPSK_ALPHABET.size ** c.size),
    }


def dp_fixed_phase(c: np.ndarray, phi: float, alpha: float) -> tuple[float, np.ndarray]:
    """Exact 4-state chain DP for ``max_b Re(e^{-j phi} b^H c) - (alpha/2)||D_b b||^2``.

    At fixed ``phi`` the data term is separable over blocks and the prior is
    pairwise over neighbours, so the chain DP is exact.  Cost
    ``O(|Q|^2 B)`` per phase, i.e. ``O(16 B)`` for QPSK, where the constant is
    ``|Q|^2`` transitions and **not** a block count.  At ``alpha = 0`` the DP
    reduces *exactly* to the per-coordinate rule used by ``recover_symbols``.

    Numerical care
    --------------
    Each row of the running value table is renormalised by subtracting its own
    maximum.  A row-wise constant cannot change any ``argmax`` over the
    predecessor axis, so the DP is unaffected mathematically, but without it the
    table grows like ``sum_r max_s scores[r, s]`` and that accumulated magnitude
    can *absorb* a 1-ulp branch difference inside a single row -- the table then
    reports one optimum while backtracking returns a different, 1-ulp-worse
    path.  The returned value is additionally recomputed from the returned
    symbols, so ``value`` and ``b`` are self-consistent by construction rather
    than merely close.

    Backtracking is deterministic: ``argmax`` over the predecessor axis returns
    the first (lowest-index) maximiser.
    """
    c = np.asarray(c, dtype=np.complex128).ravel()
    n_blocks = c.size
    n_states = QPSK_ALPHABET.size
    if n_blocks == 0:
        raise ValueError("c must contain at least one block correlation")

    z = c * np.exp(-1j * float(phi))
    conj_q = np.conj(QPSK_ALPHABET)
    # scores[r, s] = Re( e^{-j phi} * conj(Q[s]) * c_r )
    scores = np.ascontiguousarray(np.real(z[None, :] * conj_q[:, None]).T)
    trans = transition_matrix(alpha)                 # trans[s_prev, s]

    value_table = np.empty((n_blocks, n_states), dtype=np.float64)
    back = np.zeros((n_blocks, n_states), dtype=np.intp)
    value_table[0] = scores[0]
    value_table[0] -= value_table[0].max()           # renormalise: max becomes 0
    for r in range(1, n_blocks):
        candidate = value_table[r - 1][:, None] - trans      # [s_prev, s]
        back[r] = np.argmax(candidate, axis=0)
        value_table[r] = scores[r] + candidate[back[r], np.arange(n_states)]
        value_table[r] -= value_table[r].max()

    last = int(np.argmax(value_table[n_blocks - 1]))
    indices = np.empty(n_blocks, dtype=np.intp)
    indices[n_blocks - 1] = last
    for r in range(n_blocks - 1, 0, -1):
        indices[r - 1] = back[r][indices[r]]
    b = QPSK_ALPHABET[indices]
    # Report the objective *of the returned path*, not of the value table.
    value = float(np.real(np.exp(-1j * float(phi)) * np.vdot(b, c))) \
        - 0.5 * float(alpha) * transition_cost(b)
    return value, b


def grid_dp_map(c: np.ndarray, e_x: float, alpha: float, gain_model: GainModel,
                *, n_phi: int = 180, include_unpenalised: bool = True) -> dict:
    """Heuristic penalised MAP: phase grid + exact inner chain DP.

    For every phase on a uniform grid over ``[0, pi/2)`` the inner DP is solved
    exactly, and the **true** penalised objective is evaluated at the returned
    ``b``; the best feasible ``b`` is kept.  With ``include_unpenalised`` the
    exact ``alpha = 0`` solution is added as one more candidate.

    This is *not* a globally optimal ``alpha > 0`` solver and is never reported
    as one; the guarantee is only ``objective(returned b) >= objective(b)`` for
    every ``b`` produced by the DP at any grid phase.  Use
    :func:`brute_force_map` for the exact small-``B`` reference.
    """
    c = np.asarray(c, dtype=np.complex128).ravel()
    if float(alpha) == 0.0:
        raise ValueError("grid_dp_map is for alpha > 0; use the exact sweep at alpha = 0")
    n_phi = int(n_phi)
    if n_phi < 2:
        raise ValueError("n_phi must be at least 2")

    grid = np.linspace(0.0, 0.5 * np.pi, n_phi, endpoint=False)
    best_value = -np.inf
    best_b: Optional[np.ndarray] = None
    best_phi = float("nan")

    candidates: list[tuple[float, np.ndarray]] = []
    for phi in grid:
        _, b = dp_fixed_phase(c, float(phi), float(alpha))
        candidates.append((float(phi), b))
    if include_unpenalised:
        if gain_model is GainModel.COMPLEX:
            candidates.append((float("nan"), exact_phase_sweep(c).symbols))
        else:
            candidates.append((float("nan"), max_positive_real(c).symbols))

    for phi, b in candidates:
        value = penalised_objective(b, c, e_x, float(alpha), gain_model)
        if value > best_value:                      # strict -> first candidate wins
            best_value, best_b, best_phi = value, b, phi

    return {
        "value": float(best_value),
        "symbols": best_b,
        "phi": best_phi,
        "alpha": float(alpha),
        "gain_model": gain_model.value,
        "exact": False,
        "n_phi": n_phi,
        "n_candidates": len(candidates),
    }


def alpha_zero_dp_matches_sweep(c: np.ndarray, phi: float) -> dict:
    """Consistency check: at ``alpha = 0`` the DP equals the per-coordinate rule."""
    _, b_dp = dp_fixed_phase(c, phi, 0.0)
    b_direct = recover_symbols(c, phi)
    return {
        "phi": float(phi),
        "match": bool(np.array_equal(b_dp, b_direct)),
        "max_abs_diff": float(np.max(np.abs(b_dp - b_direct))) if b_dp.size else 0.0,
    }
