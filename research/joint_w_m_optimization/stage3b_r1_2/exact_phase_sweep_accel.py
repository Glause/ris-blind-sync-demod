"""Stage 5B-C: production accelerated exact QPSK phase sweep (C1 + C2).

This is the PRODUCTION migration of the Stage 5A / 5A-R1 mathematically-equivalent
acceleration.  It is a NEW module; the reference implementation
``stage3b_r1_2.exact_phase_sweep.exact_complex_window_optimum_sweep`` is left UNTOUCHED and
remains the independent reference (it never imports this module).  Selection between the
two is made by the caller via ``sweep_impl`` (default ``"reference"``); the runtime records
which implementation produced each inner optimum.

Mathematical guarantee (proved in stage5_complexity/EXACT_PHASE_SWEEP_ACCELERATION.md and
STAGE5A_R1_FIX_REPORT.md, re-verified here at production scale):
    J*_new == J*_old  as exact Fractions, with identical optimal t, symbols, n_tied and
    deterministic tie-break, for every input.  No floating-point tolerance is used.

C1 -- incremental interval coefficients, true O(B log B):
    The reference recomputes (A, B) from scratch per interval (O(B^2)).  Consecutive
    intervals differ by one event; only the block(s) owning that event change branch/sign.
    An ``event_to_blocks`` map is built once in O(B); each event visits only its owners;
    each block flips at most once, so all updates cost O(B).  Events O(B), sort O(B log B),
    initial coefficients O(B), candidates O(B)  =>  O(B log B).

C2 -- inner Cauchy-Schwarz safe prune:
    On an interval psi(t)^2 = (A+Bt)^2/(1+t^2) <= A^2+B^2.  If A^2+B^2 < best_sq (STRICT)
    the interval cannot reach the incumbent and is skipped.  Equality is NOT skipped, so
    the reference's smallest-t tie-break (and hence symbols / n_tied) is preserved.

Interface: identical 4-tuple ``(j_star, symbols, n_tied, candidates)`` to the reference;
``candidates`` are ``SweepCandidate`` objects.  With ``inner_prune=True`` the trail contains
only EVALUATED candidates (a subset of the reference's full trail); with
``inner_prune=False`` it matches the reference's full (t, value_sq) multiset (incl. t0).
Optional ``stats`` dict receives diagnostic counters (n_events, n_intervals,
n_block_visits, n_intervals_skipped, n_candidates_evaluated, n_fraction_comparisons);
these never affect the returned statistic.
"""
from __future__ import annotations

from fractions import Fraction
from typing import Sequence

import numpy as np

from .exact_phase_sweep import (
    SweepCandidate,
    _branch,
    _interval_coeffs,
    _pair,
    symbols_at,
)

__all__ = ["exact_complex_window_optimum_sweep_accel", "block_positive_event"]


def block_positive_event(a: Fraction, b: Fraction):
    """Unique positive event of one block, or None (zero block / t=0 degenerate a=+-b)."""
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


def _contrib(kind: str, sign: int, a: Fraction, b: Fraction) -> tuple:
    if kind == "R":
        return sign * a, sign * b
    return sign * b, -sign * a


def exact_complex_window_optimum_sweep_accel(c_row: Sequence, e_x: Fraction, *,
                                             keep_candidates: bool = False,
                                             inner_prune: bool = True,
                                             stats: dict | None = None):
    """Value-identical accelerated replacement for the reference rational phase sweep."""
    pairs = [_pair(p) for p in c_row]
    B = len(pairs)
    if B == 0:
        raise ValueError("empty correlation row")
    if e_x <= 0:
        raise ValueError("E_x must be strictly positive")
    from ..model import QPSK_ALPHABET
    if stats is not None:
        stats.update(n_blocks=B, n_events=0, n_block_visits=0, n_intervals=0,
                     n_intervals_skipped=0, n_candidates_evaluated=0,
                     n_fraction_comparisons=0)
    if all(a == 0 and b == 0 for a, b in pairs):
        return (Fraction(0), np.array([QPSK_ALPHABET[0]] * B, dtype=np.complex128),
                4 ** B,
                [SweepCandidate(Fraction(0), Fraction(0), "t0", 0)] if keep_candidates else [])

    # C1: O(B) event -> owners map; zero blocks / a=+-b contribute no positive event
    event_to_blocks: dict = {}
    for j, (a, b) in enumerate(pairs):
        ev = block_positive_event(a, b)
        if ev is not None:
            event_to_blocks.setdefault(ev, []).append(j)
    events = sorted(event_to_blocks)                      # O(B log B), deterministic
    if stats is not None:
        stats["n_events"] = len(events)

    psi0 = sum((max(abs(a), abs(b)) for a, b in pairs), Fraction(0))
    best_sq = psi0 * psi0
    best_t = Fraction(0)
    cands = [SweepCandidate(Fraction(0), best_sq, "t0", 0)] if keep_candidates else []

    edges = [Fraction(0)] + events + [None]
    n_int = len(edges) - 1
    if stats is not None:
        stats["n_intervals"] = n_int

    def probe(i):
        lo, hi = edges[i], edges[i + 1]
        return (lo + hi) / 2 if hi is not None else lo + 1

    p0 = probe(0)
    A, Bc = _interval_coeffs(pairs, p0)                   # O(B) once

    n_skip = n_eval = n_visits = n_fcmp = 0
    for i in range(n_int):
        lo, hi = edges[i], edges[i + 1]
        # C2: strict Cauchy-Schwarz skip (equality evaluated to preserve tie-break)
        n_fcmp += 1
        if inner_prune and (A * A + Bc * Bc) < best_sq:
            n_skip += 1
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
                    cands.append(SweepCandidate(t, v, kind, i))
                n_fcmp += 1
                if v > best_sq:
                    best_sq, best_t = v, t
                elif v == best_sq:
                    n_fcmp += 1
                    if t < best_t:
                        best_t = t
        if i + 1 < n_int:
            boundary = edges[i + 1]
            p_new = probe(i + 1)
            for j in event_to_blocks.get(boundary, ()):   # only the owners, O(1) amortised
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
        stats["n_intervals_skipped"] = n_skip
        stats["n_candidates_evaluated"] = n_eval
        stats["n_block_visits"] = n_visits
        stats["n_fraction_comparisons"] = n_fcmp
    symbols, n_tied = symbols_at(pairs, best_t)
    return best_sq / e_x, symbols, n_tied, cands