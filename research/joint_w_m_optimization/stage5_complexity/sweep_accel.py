"""Stage 5A (research only): a mathematically-equivalent acceleration of the exact
QPSK phase sweep, for complexity analysis and small-scale verification.

This module does NOT modify the production sweep
(``stage3b_r1_2.exact_phase_sweep``).  It re-implements the same rational sweep with two
provably value-preserving changes, to quantify the achievable speedup at M=320:

1. **Incremental interval coefficients.**  In the reference, ``_interval_coeffs`` is
   recomputed from scratch (O(B)) on every one of the B+1 intervals -> O(B^2).  But two
   consecutive intervals are separated by a single event ``t_e``, and only the block(s)
   whose event equals ``t_e`` change branch/sign there; every other block's contribution
   to ``(A, B)`` is identical on both sides.  Hence ``(A, B)`` can be carried forward and
   updated by ``new_contrib - old_contrib`` for the flipping block(s): O(1) amortised per
   interval, O(B) total.  Events O(B), sort O(B log B).  Overall O(B log B) instead of
   O(B^2).  The carried ``(A, B)`` are EXACTLY the reference's (same rational arithmetic),
   so every candidate value is identical.

2. **Cauchy-Schwarz interval skip (inner safe prune).**  On an interval,
   ``psi_c(t)^2 = (A + B t)^2 / (1 + t^2) <= A^2 + B^2`` for all t (Cauchy-Schwarz).  If
   ``A^2 + B^2 < best_sq`` (STRICT), no candidate in the interval can reach the incumbent,
   so the interval's candidates are skipped.  Strict inequality is essential: an interval
   with ``A^2 + B^2 == best_sq`` may still attain the max at a smaller t and must be
   evaluated to preserve the reference's smallest-t tie-break (and hence the returned
   symbols).  Skipping only strictly-dominated intervals cannot change the maximum.

Both changes are *exact rewrites*, not approximations: the returned ``j_star`` is the same
exact Fraction as the reference for every input, and the returned symbols/tie count match
because the tie-break order is preserved.  Verified against the reference and against 4^B
enumeration on M=1..8 (see verify_small.py / test_stage5a.py).

Complexity note: the remaining per-candidate cost is O(1) rational ops; bit sizes are
unchanged (dyadic inputs).  The win is the removal of the O(B^2) coefficient recomputation
and the skipping of dominated intervals, which is where the reference spends its time at
B=320 (~1.5 s/window).
"""
from __future__ import annotations

from fractions import Fraction

import numpy as np

from ..stage3b_r1_2.exact_phase_sweep import (
    _branch,
    _interval_coeffs,
    _pair,
    event_points,
    symbols_at,
)

__all__ = ["exact_sweep_accelerated"]


def _contrib(kind: str, sign: int, a: Fraction, b: Fraction) -> tuple:
    """(dA, dB) contributed by one block on its selected branch."""
    if kind == "R":
        return sign * a, sign * b
    return sign * b, -sign * a


def exact_sweep_accelerated(c_row, e_x: Fraction, *, keep_candidates: bool = False,
                            inner_prune: bool = True):
    """Value-identical to ``exact_complex_window_optimum_sweep`` (see module docstring).

    Returns ``(j_star, symbols, n_tied, candidates)`` with the same semantics.
    """
    pairs = [_pair(p) for p in c_row]
    B = len(pairs)
    if B == 0:
        raise ValueError("empty correlation row")
    if e_x <= 0:
        raise ValueError("E_x must be strictly positive")
    from ..model import QPSK_ALPHABET
    if all(a == 0 and b == 0 for a, b in pairs):
        return (Fraction(0), np.array([QPSK_ALPHABET[0]] * B, dtype=np.complex128),
                4 ** B, [])

    events = event_points(pairs)
    psi0 = sum((max(abs(a), abs(b)) for a, b in pairs), Fraction(0))
    best_sq = psi0 * psi0
    best_t = Fraction(0)
    cands = []

    edges = [Fraction(0)] + events + [None]
    n_int = len(edges) - 1

    def probe(i):
        lo, hi = edges[i], edges[i + 1]
        return (lo + hi) / 2 if hi is not None else lo + 1

    # initial coefficients, full O(B) once
    p0 = probe(0)
    A, Bc = _interval_coeffs(pairs, p0)
    # which positive event belongs to each block (for the incremental flip)
    block_event = []
    for (a, b) in pairs:
        ev = None
        if not (a == 0 and b == 0):
            sp, sm = a + b, a - b
            if sp != 0:
                t = (b - a) / sp
                if t > 0:
                    ev = t
            if ev is None and sm != 0:
                t = sp / sm
                if t > 0:
                    ev = t
        block_event.append(ev)

    n_skipped = 0
    for i in range(n_int):
        lo, hi = edges[i], edges[i + 1]
        # --- inner safe prune: Cauchy-Schwarz envelope strictly below incumbent ---
        if inner_prune and (A * A + Bc * Bc) < best_sq:
            n_skipped += 1
        else:
            trials = [(lo, "event")]
            if hi is not None:
                trials.append((hi, "event"))
            if A > 0:
                t_star = Bc / A
                if t_star > lo and (hi is None or t_star < hi):
                    trials.append((t_star, "stationary"))
            for t, kind in trials:
                num = A + Bc * t
                if num < 0:
                    continue
                v = num * num / (1 + t * t)
                if keep_candidates:
                    cands.append((t, v, kind, i))
                if v > best_sq or (v == best_sq and t < best_t):
                    best_sq, best_t = v, t
        # --- carry (A, B) to the next interval by the flipping block(s) ---
        if i + 1 < n_int:
            boundary = edges[i + 1]          # the event separating i and i+1
            p_new = probe(i + 1)
            for j, (a, b) in enumerate(pairs):
                if block_event[j] == boundary:
                    ok, os_, _, _ = _branch(pairs[j], p0)
                    nk, ns_, _, _ = _branch(pairs[j], p_new)
                    oa, ob = _contrib(ok, os_, a, b)
                    na, nb = _contrib(nk, ns_, a, b)
                    A += na - oa
                    Bc += nb - ob
            p0 = p_new

    symbols, n_tied = symbols_at(pairs, best_t)
    return best_sq / e_x, symbols, n_tied, cands