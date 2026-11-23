"""Stage 5A-R1 (research only): a mathematically-equivalent O(B log B) acceleration of the
exact QPSK phase sweep, for complexity analysis and small-scale verification.

This module does NOT modify the production sweep
(``stage3b_r1_2.exact_phase_sweep``).  It re-implements the same rational sweep with two
provably value-preserving changes:

1. **Incremental interval coefficients with an event->blocks map (true O(B log B)).**
   The reference recomputes ``_interval_coeffs`` from scratch (O(B)) on each of the B+1
   intervals -> O(B^2).  Consecutive intervals are separated by one event ``t_e``; only the
   block(s) whose positive event equals ``t_e`` change branch/sign there.  Stage 5A's first
   version still *scanned all B blocks* per event to find the flipping ones (O(B^2) lookup).
   Here an ``event_to_blocks`` dict is built once in O(B); each event visits ONLY its own
   blocks, so all incremental updates together cost O(B) (each block flips at most once).
   Events O(B), sort O(B log B), initial coefficients O(B), candidate evaluation O(B).
   **Total O(B log B).**  The carried ``(A, B)`` equal the reference's exactly (same rational
   arithmetic), so every candidate value, j_star, symbols and tie count are identical.

2. **Cauchy-Schwarz interval skip (inner safe prune).**  On an interval
   ``psi_c(t)^2 = (A+Bt)^2/(1+t^2) <= A^2+B^2``.  If ``A^2+B^2 < best_sq`` (STRICT) the
   interval cannot reach the incumbent and is skipped.  Strict inequality preserves the
   reference's smallest-t tie-break (an interval with envelope == best_sq may still attain
   the max at a smaller t and is evaluated).

``keep_candidates`` semantics (clarified in R1): with ``inner_prune=True`` the returned
candidate list contains ONLY the candidates actually evaluated (skipped intervals contribute
nothing); it is a SUBSET of the reference's full audit trail, never a superset, and j_star /
symbols / n_tied are still identical.  To obtain the FULL reference-equivalent audit trail,
call with ``inner_prune=False`` (then every interval's candidates are recorded, matching the
reference's (t, value_sq) multiset).  Do not compare a pruned candidate list against the
reference's full trail as if they were the same object.

Profiling: pass a dict as ``stats`` to receive counters (n_blocks, n_events,
n_block_visits = total flipping-block visits across all events, n_initial_coeff_terms,
n_intervals, n_intervals_skipped, n_candidates_evaluated).  ``n_block_visits`` equals the
number of blocks having a positive event (<= B) and is INDEPENDENT of the number of
intervals, which is what makes the update phase O(B) rather than O(B^2); tests assert this
scaling empirically (see test_stage5a.py), not merely from code structure.
"""
from __future__ import annotations

from fractions import Fraction

import numpy as np

from ..stage3b_r1_2.exact_phase_sweep import (
    _branch,
    _interval_coeffs,
    _pair,
    symbols_at,
)

__all__ = ["exact_sweep_accelerated", "block_positive_event"]


def _contrib(kind: str, sign: int, a: Fraction, b: Fraction) -> tuple:
    """(dA, dB) contributed by one block on its selected branch."""
    if kind == "R":
        return sign * a, sign * b
    return sign * b, -sign * a


def block_positive_event(a: Fraction, b: Fraction):
    """The unique positive event of one block, or None (zero block / t=0 degenerate).

    Mirrors ``event_points``: roots (b-a)/(a+b) and (a+b)/(a-b) have product -1, so at most
    one is positive.  a==b or a==-b gives only t=0, which is handled explicitly by the
    reference (psi_c(0)) and creates no positive event.  Zero blocks contribute nothing.
    """
    if a == 0 and b == 0:
        return None
    sp, sm = a + b, a - b
    if sp != 0:
        t = (b - a) / sp
        if t > 0:
            return t
    if sm != 0:
        t = sp / sm
        if t > 0:
            return t
    return None


def exact_sweep_accelerated(c_row, e_x: Fraction, *, keep_candidates: bool = False,
                            inner_prune: bool = True, stats: dict | None = None):
    """Value-identical to ``exact_complex_window_optimum_sweep`` (see module docstring).

    Returns ``(j_star, symbols, n_tied, candidates)``.  ``candidates`` semantics depend on
    ``inner_prune`` (module docstring).  Optional ``stats`` dict receives profiling counters.
    """
    pairs = [_pair(p) for p in c_row]
    B = len(pairs)
    if B == 0:
        raise ValueError("empty correlation row")
    if e_x <= 0:
        raise ValueError("E_x must be strictly positive")
    from ..model import QPSK_ALPHABET
    if stats is not None:
        stats.update(n_blocks=B, n_events=0, n_block_visits=0, n_initial_coeff_terms=B,
                     n_intervals=0, n_intervals_skipped=0, n_candidates_evaluated=0)
    if all(a == 0 and b == 0 for a, b in pairs):
        return (Fraction(0), np.array([QPSK_ALPHABET[0]] * B, dtype=np.complex128),
                4 ** B, [(Fraction(0), Fraction(0), "t0", 0)] if keep_candidates else [])

    # O(B): event -> blocks map (zero blocks and t=0 degenerates contribute no event)
    event_to_blocks: dict = {}
    for j, (a, b) in enumerate(pairs):
        ev = block_positive_event(a, b)
        if ev is not None:
            event_to_blocks.setdefault(ev, []).append(j)
    events = sorted(event_to_blocks)          # O(B log B)
    if stats is not None:
        stats["n_events"] = len(events)

    psi0 = sum((max(abs(a), abs(b)) for a, b in pairs), Fraction(0))
    best_sq = psi0 * psi0
    best_t = Fraction(0)
    # the reference always records the t=0 candidate; mirror it so that with
    # inner_prune=False the keep_candidates trail matches the reference multiset exactly
    cands = [(Fraction(0), best_sq, "t0", 0)] if keep_candidates else []

    edges = [Fraction(0)] + events + [None]
    n_int = len(edges) - 1
    if stats is not None:
        stats["n_intervals"] = n_int

    def probe(i):
        lo, hi = edges[i], edges[i + 1]
        return (lo + hi) / 2 if hi is not None else lo + 1

    # initial coefficients, full O(B) once
    p0 = probe(0)
    A, Bc = _interval_coeffs(pairs, p0)

    n_skipped = 0
    n_eval = 0
    n_visits = 0
    for i in range(n_int):
        lo, hi = edges[i], edges[i + 1]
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
                n_eval += 1
                if keep_candidates:
                    cands.append((t, v, kind, i))
                if v > best_sq or (v == best_sq and t < best_t):
                    best_sq, best_t = v, t
        # carry (A, B) to next interval: visit ONLY the blocks owning this event
        if i + 1 < n_int:
            boundary = edges[i + 1]
            p_new = probe(i + 1)
            for j in event_to_blocks.get(boundary, ()):
                n_visits += 1
                a, b = pairs[j]
                ok, os_, _, _ = _branch(pairs[j], p0)
                nk, ns_, _, _ = _branch(pairs[j], p_new)
                oa, ob = _contrib(ok, os_, a, b)
                na, nb = _contrib(nk, ns_, a, b)
                A += na - oa
                Bc += nb - ob
            p0 = p_new

    if stats is not None:
        stats["n_intervals_skipped"] = n_skipped
        stats["n_candidates_evaluated"] = n_eval
        stats["n_block_visits"] = n_visits
    symbols, n_tied = symbols_at(pairs, best_t)
    return best_sq / e_x, symbols, n_tied, cands