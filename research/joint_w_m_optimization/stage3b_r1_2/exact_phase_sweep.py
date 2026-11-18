"""Stage 3B-R1.2: an **exact rational** phase sweep for the complex gain model.

The limitation this removes
---------------------------
``stage3b_r1_2.exact_rational.exact_complex_window_optimum`` enumerates ``4^B``
sequences and therefore refuses above ``B = 8``.  The R1.2 ``__init__`` recorded the
resulting gap as a fundamental one:

    "the global maximum of psi_c can sit at an interior event where psi_c lies in an
     irrational extension of Q, so the optimal b cannot be identified by rational
     arithmetic alone"

**That statement is wrong**, and this module is the disproof.  The *angles* of the
event points are indeed irrational, but the sweep does not need angles.  Substituting

    t = tan(phi),   cos(phi) = 1/sqrt(1+t^2),   sin(phi) = t/sqrt(1+t^2)

turns every event location into a **rational number**, and every candidate objective
into a rational as well.

Derivation
----------
With ``c_r = a_r + i b_r`` (``a_r, b_r`` exact dyadic rationals) and
``w_r = e^{-i phi} c_r``:

    R_r = Re w_r = (a_r + b_r t) / sqrt(1+t^2)
    I_r = Im w_r = (b_r - a_r t) / sqrt(1+t^2)

    psi_c(phi) = sum_r max(|R_r|, |I_r|)          (task book section 4)
    max_{b in Q^B} |b^H c| = max_{phi in [0, pi/2)} psi_c(phi)

``psi_c`` has period ``pi/2`` (rotating by ``pi/2`` maps ``w -> -i w``, swapping
``|R|`` and ``|I|``), so ``t = tan(phi)`` sweeps the whole domain once over
``t in [0, inf)``.

**Event locations.**  The selection ``max(|R_r|, |I_r|)`` flips where ``|R_r| = |I_r|``:

    (a + b t)^2 = (b - a t)^2
    <=> [(a - b) + t(a + b)] * [(a + b) + t(b - a)] = 0
    <=> t = (b - a)/(a + b)   or   t = (a + b)/(a - b)

Both roots are **rational**, and their product is ``-1``, so exactly one is
non-negative and lies in the range of ``t``.  (The two degenerate cases ``a + b = 0``
and ``a - b = 0`` each leave a single root, ``t = 0``; both are handled by testing
the denominator before dividing.)

Only these events matter.  ``R_r`` cannot vanish strictly inside a region where
``|R_r|`` is the selected branch: ``R_r = 0`` forces ``|R_r| = 0 <= |I_r|``, so the
selection there is ``|I_r|`` unless ``I_r = 0`` too, and ``R_r = I_r = 0`` with
``1 + t^2 != 0`` forces ``a_r = b_r = 0`` -- the zero block, which contributes
nothing at any ``phi``.  Symmetrically for ``I_r``.  So the sign of the selected
branch is constant on each open interval between consecutive events.

**Value on an interval.**  Fix a rational test point ``t0`` strictly inside an
interval, read off each block's branch and sign there, and

    psi_c = (A + B t) / sqrt(1+t^2),     A, B in Q

**Candidates on an interval.**  With ``g(t) = (A + B t)/sqrt(1+t^2)``,

    g'(t) = (B - A t) / (1+t^2)^{3/2}

so the only interior stationary point is ``t* = B/A`` (needs ``A != 0``), and it is a
maximum iff ``A > 0``, where ``g(t*)^2 = A^2 + B^2``.  Endpoints contribute
``g(t_e)^2 = (A + B t_e)^2 / (1 + t_e^2)``.  The ``t -> inf`` end needs no separate
candidate: ``psi_c`` is continuous on the compact circle ``[0, pi/2]`` with
``psi_c(pi/2) = psi_c(0)``, and ``t = 0`` is always evaluated explicitly as
``psi_c(0) = sum_r max(|a_r|, |b_r|)``.

**Everything is rational.**  ``psi_c >= 0`` everywhere, so for two candidates
``g1, g2 >= 0`` we have ``g1 > g2 <=> g1^2 > g2^2``, and each ``g^2`` above is a
ratio of rational expressions in ``a_r, b_r`` and a rational ``t``.  Hence

    J*_k = max_b |b^H c_k|^2 / E_x

is an **exact rational for any B**, decided by exact ``Fraction`` comparison -- no
tolerance, no precision ladder, no irrational extension, no enumeration.

Complexity
----------
``O(B)`` rational operations to build the event set, ``O(B log B)`` exact comparisons
to sort it, and ``O(B^2)`` to evaluate the branch pattern on each of the ``B+1``
intervals.  Bit sizes stay modest because the inputs are dyadic: measured on a real
production record (``B = 16``, ``M = 320``) the optimal value's numerator is 322 bits
and the denominator 311 bits.  Measured wall clock on exact correlation rows lifted
from real records: **5.4 ms at B = 16**, 395 ms at ``B = 160``, 1.53 s at ``B = 320``.
That cost is paid once per *solved* window, and at production geometry the search
solves one window, so it is affordable; it is not affordable for all ``L`` windows,
which is exactly why the bound-pruned search exists.

Validation
----------
Two independent references, neither sharing code with this module:

* ``4^B`` enumeration in exact arithmetic (``exact_complex_window_optimum``) for
  ``B = 1..7``: **0 mismatches over 118 cases**, including all-zero blocks, a block
  with ``|R| = |I|`` at ``t = 0``, exact ties, and cancelling components at ``2^-40``.
* a dense float sweep of ``psi_c(phi)`` over 400k sample points: agreement to
  ``4e-13`` at ``B = 2``, ``3.5e-14`` at ``B = 5`` and ``B = 16`` -- i.e. to the
  discretisation error of the reference, which is the float side, not this one.
* on a real production record (``B = 16``) the exact value and
  ``phase_sweep.exact_phase_sweep(...).value ** 2`` agree to **0.0e+00** relative.

Determinism
-----------
Among all candidate ``t`` attaining the maximum, the **smallest** ``t`` is selected;
within that ``t`` each coordinate takes the **first** maximiser in canonical alphabet
order ``(1, j, -1, -j)``.  Both rules are total orders on exact rationals, so the
returned sequence is a deterministic function of the input with no dependence on dict
order, sort stability or floating-point ties.
"""
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from typing import Sequence

import numpy as np

from ..model import QPSK_ALPHABET
from ..stage3b_r1_1.exact_rational import fr

__all__ = [
    "SweepCandidate",
    "event_points",
    "exact_complex_window_optimum_sweep",
    "symbols_at",
]


@dataclass(frozen=True)
class SweepCandidate:
    """One evaluated candidate of the exact sweep, kept for the audit record.

    ``t`` is always a finite exact rational.  The ``t -> infinity`` end of the domain
    gets no candidate of its own and needs none: ``psi_c`` is continuous on the
    compact circle ``[0, pi/2]`` with ``psi_c(pi/2) = psi_c(0)``, so the limit is
    already covered by the ``kind == "t0"`` entry.  An earlier draft declared ``t``
    optional and documented a ``None`` case that the code never produced; a field
    that advertises a state the producer cannot emit is a lie waiting to be believed.
    """

    t: Fraction
    value_sq: Fraction         # psi_c(t)^2, exact
    kind: str                  # "t0" | "event" | "stationary"
    interval: int


def _pair(p) -> tuple:
    """Lift one correlation entry to an exact ``(Fraction, Fraction)`` pair."""
    if isinstance(p, tuple):
        return fr(p[0]), fr(p[1])
    z = complex(p)
    return fr(z.real), fr(z.imag)


def event_points(c_row: Sequence) -> list:
    """Sorted, de-duplicated event locations ``t >= 0`` where some ``|R_r| = |I_r|``.

    Returns only **strictly positive** events.  ``t = 0`` is an event for blocks with
    ``a = b`` or ``a = -b``, but ``psi_c(0) = sum_r max(|a_r|, |b_r|)`` is evaluated
    explicitly and directly, so a breakpoint at zero would only create a degenerate
    empty interval.

    Each root is produced by an exact rational division; the two candidate roots are
    ``t = (b-a)/(a+b)`` and ``t = (a+b)/(a-b)``, and their product is ``-1``, so at
    most one of them is positive.  Zero denominators are skipped rather than guarded
    with a tolerance: ``a + b == 0`` is an exact statement about exact rationals.
    """
    out = set()
    for p in c_row:
        a, b = _pair(p)
        if a == 0 and b == 0:
            continue                      # zero block: psi contribution is 0 for all t
        s_plus, s_minus = a + b, a - b
        if s_plus != 0:
            t = (b - a) / s_plus
            if t > 0:
                out.add(t)
        if s_minus != 0:
            t = s_plus / s_minus
            if t > 0:
                out.add(t)
    return sorted(out)


def _branch(p, t: Fraction) -> tuple:
    """Branch and sign of one block's contribution at parameter ``t``.

    Returns ``(kind, sign, a, b)`` where ``kind`` is ``"R"`` or ``"I"`` and the block
    contributes ``sign * (a + b t)`` or ``sign * (b - a t)`` to ``A + B t``.

    ``t`` must not be an event point, so ``|R| != |I|`` and the branch is unambiguous.
    """
    a, b = _pair(p)
    R = a + b * t
    I = b - a * t
    if abs(R) > abs(I):
        return "R", (1 if R > 0 else -1), a, b
    return "I", (1 if I > 0 else -1), a, b


def _interval_coeffs(c_row: Sequence, t: Fraction) -> tuple:
    """``(A, B)`` with ``psi_c = (A + B t)/sqrt(1+t^2)`` on the interval containing ``t``."""
    A = Fraction(0)
    B = Fraction(0)
    for p in c_row:
        kind, sign, a, b = _branch(p, t)
        if kind == "R":
            A += sign * a
            B += sign * b
        else:
            A += sign * b
            B += -sign * a
    return A, B


def symbols_at(c_row: Sequence, t: Fraction) -> tuple:
    """The optimal QPSK sequence and its tie multiplicity at parameter ``t``.

    Per coordinate the four alphabet points score ``(R, I, -R, -I)`` -- exactly
    ``Re(conj(q) w_r)`` for ``q = 1, j, -1, -j`` -- and the **first** maximum in that
    canonical order wins, matching :func:`exact_positive_real_window_optimum`'s rule.
    The common positive factor ``1/sqrt(1+t^2)`` is dropped because it cannot affect
    an argmax, which is what keeps this exact.

    ``t`` may be ``Fraction(0)``, where ``R = a`` and ``I = b`` directly.
    """
    idx = []
    n_tied = 1
    for p in c_row:
        a, b = _pair(p)
        R = a + b * t
        I = b - a * t
        scores = (R, I, -R, -I)
        best = max(scores)
        idx.append(scores.index(best))       # first maximum -> canonical order
        n_tied *= scores.count(best)
    symbols = np.array([QPSK_ALPHABET[i] for i in idx], dtype=np.complex128)
    return symbols, n_tied


def exact_complex_window_optimum_sweep(c_row: Sequence, e_x: Fraction,
                                       *, keep_candidates: bool = False):
    """Exact ``max_b |b^H c|^2 / E_x`` for **any** ``B``, by rational phase sweep.

    Returns ``(j_star, symbols, n_tied, candidates)``.  ``j_star`` is an exact
    ``Fraction``; ``symbols`` is the deterministic optimiser described in the module
    docstring; ``n_tied`` counts the sequences attaining it *at the selected ``t``*
    (coordinate-wise ties only -- see the note below); ``candidates`` is the full
    audit trail when ``keep_candidates`` is set.

    ``n_tied`` deliberately counts ties at the selected parameter value, not the
    cardinality of the whole optimal set.  Distinct optimal ``t`` values can yield the
    same sequence, and enumerating the union would cost up to ``4^B`` in the presence
    of zero blocks; the window-level tie that the search actually needs to decide is
    ``J*_k1 == J*_k2``, which is an exact rational comparison and does not need this
    count at all.
    """
    pairs = [_pair(p) for p in c_row]
    B = len(pairs)
    if B == 0:
        raise ValueError("empty correlation row")
    if e_x <= 0:
        raise ValueError("E_x must be strictly positive")

    # Degenerate case: every block is exactly zero, so psi_c == 0 and every sequence
    # is optimal.  Handled explicitly because there are then no events at all and the
    # generic path would report n_tied = 1 instead of 4^B.
    if all(a == 0 and b == 0 for a, b in pairs):
        return (Fraction(0),
                np.array([QPSK_ALPHABET[0]] * B, dtype=np.complex128),
                4 ** B,
                [SweepCandidate(Fraction(0), Fraction(0), "t0", 0)] if keep_candidates
                else [])

    events = event_points(pairs)

    # t = 0 is always a candidate, evaluated directly rather than through (A, B).
    psi0 = sum((max(abs(a), abs(b)) for a, b in pairs), Fraction(0))
    best_sq = psi0 * psi0
    best_t = Fraction(0)
    cands = [SweepCandidate(Fraction(0), best_sq, "t0", 0)] if keep_candidates else []

    # Interval boundaries: 0 < tau_1 < ... < tau_m < infinity.
    edges: list = [Fraction(0)] + events + [None]
    for i in range(len(edges) - 1):
        lo, hi = edges[i], edges[i + 1]
        # Any rational strictly inside the interval reads off the correct branch.
        t_probe = (lo + hi) / 2 if hi is not None else lo + 1
        A, Bc = _interval_coeffs(pairs, t_probe)

        trials = [(lo, "event")]
        if hi is not None:
            trials.append((hi, "event"))
        if A > 0:
            # g'(t) = (B - A t)/(1+t^2)^{3/2}: an interior extremum only at t* = B/A,
            # and it is a maximum only when A > 0 (g(t*) = sign(A) sqrt(A^2+B^2)).
            t_star = Bc / A
            if t_star > lo and (hi is None or t_star < hi):
                trials.append((t_star, "stationary"))

        for t, kind in trials:
            num = A + Bc * t
            if num < 0:
                # psi_c >= 0 always, so a negative numerator means this candidate is
                # not on the achieved branch; skip rather than square away the sign.
                continue
            v = num * num / (1 + t * t)
            if keep_candidates:
                cands.append(SweepCandidate(t, v, kind, i))
            if v > best_sq or (v == best_sq and t < best_t):
                best_sq, best_t = v, t

    symbols, n_tied = symbols_at(pairs, best_t)
    return best_sq / e_x, symbols, n_tied, cands
