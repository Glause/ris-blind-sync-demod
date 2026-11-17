"""Phase 1/3: brute-force oracles, written independently of the fast solvers.

The task book requires that the exhaustive reference *not* share code with the
algorithm under test, and that it never be modified to make a test pass.  Every
function here therefore re-derives its answer from the definitions in the most
literal way available, using no event logic, no bounds, no incremental updates
and no gauge fixing:

``all_qpsk_sequences``
    Enumerate ``Q^B`` by base-4 digits.  The alphabet order ``(1, j, -1, -j)``
    is taken from ``model.QPSK_ALPHABET`` so that "lexicographically first" means
    the same thing to the oracle and to the code under test -- sharing the
    *alphabet* is not sharing the *algorithm*.

``exhaustive_max_magnitude`` / ``exhaustive_max_positive_real``
    ``max_{b in Q^B} |b^H c|`` and ``max_{b in Q^B} [Re(b^H c)]_+`` by
    enumerating every sequence.

``exhaustive_optimal_set``
    *All* maximisers, so a test can assert the sweep returned a member of the
    optimal set instead of one particular tie-break -- which is the honest thing
    to check when the optimum is genuinely non-unique.

``exhaustive_joint_ml``
    ``argmax_{k,b}`` of the full-record residual with a dense ``A_k`` and a dense
    least-squares gain.  Independent of the profile/block algebra entirely, so it
    validates ``exact_ml`` and ``B1`` against the raw statistical model.

Degeneracy generators
    ``degenerate_cases`` produces the pathological correlation vectors the task
    book names: zero components, all-zero, duplicated event phases, exactly tied
    optima, tiny magnitudes and extreme dynamic range.  These are the inputs that
    distinguish a correct finite-event sweep from one that merely works on random
    data.
"""
from __future__ import annotations

import itertools
from dataclasses import dataclass
from typing import Optional, Sequence

import numpy as np

from ..model import (
    QPSK_ALPHABET,
    GainModel,
    num_legal_windows,
    pulse_design_matrix,
)
from ..segmentation import Segmentation

__all__ = [
    "JointOracleResult",
    "all_qpsk_sequences",
    "degenerate_cases",
    "exhaustive_joint_ml",
    "exhaustive_max_magnitude",
    "exhaustive_max_positive_real",
    "exhaustive_optimal_set",
    "gauge_equivalent",
    "hp_inner",
    "hp_is_optimal",
    "hp_max_magnitude",
    "hp_optimal_set",
    "hp_value",
]


# ----------------------------------------------------------------------
# High-precision adjudication
# ----------------------------------------------------------------------
# Why this exists: bitwise equality of the objective is *not* a well-defined
# optimality criterion.  On c_r = exp(j (r+i) pi/8), B=4, there are 8
# mathematically tied maximisers out of 4^4 = 256, but only 4 of them land
# bitwise on the maximum produced by one particular summation order; the same
# optimal vector evaluated through ``np.vdot`` instead of a matmul comes out one
# ulp (4.44e-16) lower.  A test that asks "is the returned b in the bitwise
# optimal set" therefore fails on a *correct* solver.  These helpers settle such
# questions in 60-digit arithmetic instead, and are also the oracle used to audit
# every pruning decision made by the certified branch-and-bound.
def _mp_setup(dps: int):
    from mpmath import mp
    mp.dps = int(dps)
    return mp


def _to_mp(z, mp):
    from mpmath import mpf
    z = complex(z)
    return mpf(z.real) + mpf(z.imag) * 1j


def hp_inner(b: Sequence[complex], c: Sequence[complex], dps: int = 60):
    """``b^H c`` in ``dps``-digit arithmetic, summed left to right."""
    mp = _mp_setup(dps)
    total = _to_mp(0, mp)
    for br, cr in zip(b, c):
        total = total + _to_mp(br, mp).conjugate() * _to_mp(cr, mp)
    return total


def hp_value(b: Sequence[complex], c: Sequence[complex], dps: int = 60):
    """``|b^H c|`` in ``dps``-digit arithmetic."""
    return abs(hp_inner(b, c, dps))


def hp_max_magnitude(c: np.ndarray, dps: int = 60, *,
                     positive_real: bool = False):
    """The true ``max_{b in Q^B}`` of ``|b^H c|`` (or ``[Re(b^H c)]_+``)."""
    mp = _mp_setup(dps)
    c = np.asarray(c, dtype=np.complex128).ravel()
    best = None
    for b in all_qpsk_sequences(c.size):
        inner = hp_inner(b, c, dps)
        v = mp.re(inner) if positive_real else abs(inner)
        if positive_real and v < 0:
            v = mp.mpf(0)
        if best is None or v > best:
            best = v
    return best


def hp_optimal_set(c: np.ndarray, dps: int = 60, *,
                   positive_real: bool = False) -> list[np.ndarray]:
    """Every ``b`` attaining the true maximum -- the *mathematical* tie class.

    This, not the set of sequences that happen to land bitwise on one particular
    float64 evaluation of the maximum, is the correct reference for a tie-break
    audit.
    """
    mp = _mp_setup(dps)
    c = np.asarray(c, dtype=np.complex128).ravel()
    seqs = all_qpsk_sequences(c.size)
    vals = []
    for b in seqs:
        inner = hp_inner(b, c, dps)
        v = mp.re(inner) if positive_real else abs(inner)
        if positive_real and v < 0:
            v = mp.mpf(0)
        vals.append(v)
    best = max(vals)
    return [seqs[i].copy() for i, v in enumerate(vals) if v == best]


def hp_is_optimal(b: np.ndarray, c: np.ndarray, dps: int = 60, *,
                  positive_real: bool = False,
                  hp_max=None) -> bool:
    """True when ``b`` attains the true maximum in high precision.

    ``hp_max`` may be supplied to avoid recomputing the ``O(4^B)`` maximum for
    every candidate; it must have been produced by :func:`hp_max_magnitude` on
    the *same* ``c`` and settings.

    Note what "the same ``c``" means: the reference is the high-precision value
    of the **float64 array actually handed to the solver**, not of the ideal
    mathematical vector that array approximates.  This distinction is the whole
    point of the tie audit -- an input constructed to be exactly tied in real
    arithmetic is *not* exactly tied once rounded to float64, and the solver is
    responsible for the rounded vector it receives.
    """
    mp = _mp_setup(dps)
    c = np.asarray(c, dtype=np.complex128).ravel()
    inner = hp_inner(np.asarray(b, dtype=np.complex128).ravel(), c, dps)
    v = mp.re(inner) if positive_real else abs(inner)
    if positive_real and v < 0:
        v = mp.mpf(0)
    best = hp_max if hp_max is not None else hp_max_magnitude(
        c, dps, positive_real=positive_real)
    return bool(v == best)


def all_qpsk_sequences(n_blocks: int) -> np.ndarray:
    """Every ``b in Q^B`` as a ``(4^B, B)`` complex array, lexicographic order.

    Lexicographic in the base-4 digit string with the alphabet order
    ``(1, j, -1, -j)``, i.e. the last block varies fastest.  Memory is
    ``4^B * B * 16`` bytes, so ``B = 8`` costs 8 MiB and ``B = 9`` costs 36 MiB;
    ``B <= 8`` is the practical ceiling and is exactly the range the task book
    asks for.
    """
    n_blocks = int(n_blocks)
    if n_blocks < 0:
        raise ValueError("n_blocks must be non-negative")
    if n_blocks == 0:
        return np.empty((1, 0), dtype=np.complex128)
    if n_blocks > 9:
        raise MemoryError(
            f"refusing to enumerate 4^{n_blocks} = {4 ** n_blocks} sequences; "
            "the oracle is exponential by design and B<=8 is the intended range")
    digits = np.array(list(itertools.product(range(4), repeat=n_blocks)), dtype=np.int64)
    return QPSK_ALPHABET[digits]


def exhaustive_max_magnitude(c: np.ndarray) -> tuple[float, np.ndarray]:
    """``max_{b in Q^B} |b^H c|`` by enumeration; ties keep the first (lexicographic)."""
    c = np.asarray(c, dtype=np.complex128).ravel()
    seqs = all_qpsk_sequences(c.size)
    # b^H c = sum_r conj(b_r) c_r, computed for every sequence at once.
    values = np.abs(seqs.conj() @ c)
    idx = int(np.argmax(values))                    # first maximum
    return float(values[idx]), seqs[idx].copy()


def exhaustive_max_positive_real(c: np.ndarray) -> tuple[float, np.ndarray]:
    """``max_{b in Q^B} [Re(b^H c)]_+`` by enumeration."""
    c = np.asarray(c, dtype=np.complex128).ravel()
    seqs = all_qpsk_sequences(c.size)
    values = np.maximum(np.real(seqs.conj() @ c), 0.0)
    idx = int(np.argmax(values))
    return float(values[idx]), seqs[idx].copy()


def exhaustive_optimal_set(c: np.ndarray, gain_model: GainModel,
                           rtol: float = 0.0) -> list[np.ndarray]:
    """All maximisers, exactly (``rtol=0``) or within a relative tolerance.

    ``rtol=0`` means *bitwise equal* objective values, which is the strict notion
    of a tie and the one that matters for tie-break auditing.  A small ``rtol``
    is offered only for constructing near-tie stress cases.
    """
    c = np.asarray(c, dtype=np.complex128).ravel()
    seqs = all_qpsk_sequences(c.size)
    inner = seqs.conj() @ c
    if gain_model is GainModel.COMPLEX:
        values = np.abs(inner)
    elif gain_model is GainModel.POSITIVE_REAL:
        values = np.maximum(np.real(inner), 0.0)
    else:
        raise ValueError(f"unknown gain model {gain_model!r}")
    best = float(values.max())
    if rtol <= 0.0:
        mask = values == best
    else:
        mask = values >= best * (1.0 - rtol)
    return [seqs[i].copy() for i in np.flatnonzero(mask)]


def gauge_equivalent(b1: np.ndarray, b2: np.ndarray) -> bool:
    """True when ``b2 == q * b1`` for some common QPSK rotation ``q``.

    Under a complex gain the model is invariant under ``b -> q b``, ``g -> g/q``,
    so two symbol vectors differing by one global rotation are the *same*
    physical answer and must not be counted as a disagreement.  Under a
    positive-real gain this function must not be used.
    """
    b1 = np.asarray(b1, dtype=np.complex128).ravel()
    b2 = np.asarray(b2, dtype=np.complex128).ravel()
    if b1.size != b2.size or b1.size == 0:
        return False
    return any(np.array_equal(b2, q * b1) for q in QPSK_ALPHABET)


@dataclass(frozen=True)
class JointOracleResult:
    """Exhaustive joint ``(k, b)`` optimum straight from the raw model."""

    k: int
    symbols: np.ndarray
    gain: complex
    residual: float
    explained: float
    y_norm2: float
    n_windows: int
    n_pairs_evaluated: int
    n_tied_windows: int
    gain_model: GainModel


def exhaustive_joint_ml(y: np.ndarray, x: np.ndarray, seg: Segmentation,
                        gain_model: GainModel, *,
                        k_candidates: Optional[Sequence[int]] = None,
                        max_blocks: int = 8) -> JointOracleResult:
    """``argmin_{k, b, g} ||y - g P_k X S b||^2`` by total enumeration.

    Builds ``A_k`` densely, forms ``v = A_k b``, solves for ``g`` over the gain
    constraint set from the dense vectors, and substitutes back.  No block
    correlations, no profile likelihood, no phase sweep, no bounds: this is the
    statistical model evaluated in the most direct way possible, and it is the
    ground truth against which ``exact_ml_scan`` and the certified B1 are checked.

    Ties resolve to the smallest residual, then the smallest ``k``, then the
    lexicographically first ``b`` -- the documented convention.
    """
    y = np.asarray(y, dtype=np.complex128).ravel()
    x = np.asarray(x, dtype=np.complex128).ravel()
    L = num_legal_windows(y.size, seg.M)
    if seg.B > max_blocks:
        raise MemoryError(
            f"exhaustive joint ML needs 4^B = 4^{seg.B} sequences per window; "
            f"refusing above B={max_blocks}")
    ks = list(range(L)) if k_candidates is None else [int(k) for k in k_candidates]
    y_norm2 = float(np.vdot(y, y).real)

    seqs = all_qpsk_sequences(seg.B)                     # (4^B, B)
    best_residual = np.inf
    best_k, best_b, best_g = None, None, None
    per_window_best: dict[int, float] = {}
    n_pairs = 0

    positive_real = gain_model is GainModel.POSITIVE_REAL
    for k in ks:
        A_k = pulse_design_matrix(x, seg, y.size, int(k))       # (N, B)
        # Row i of V is A_k b_i: (4^B, N).  One matmul, no intermediate conj.
        V = seqs @ A_k.T
        n_pairs += seqs.shape[0]
        denom = np.einsum("ij,ij->i", V.conj(), V).real         # ||A_k b||^2
        numer = V.conj() @ y                                    # (A_k b)^H y
        safe = denom > 0.0
        if positive_real:
            g = np.zeros_like(numer)
            g[safe] = np.maximum(numer[safe].real, 0.0) / denom[safe]
        else:
            g = np.zeros_like(numer)
            g[safe] = numer[safe] / denom[safe]
        # ||y - g v||^2 = ||y||^2 - 2 Re(conj(g) v^H y) + |g|^2 ||v||^2
        residual = (y_norm2
                    - 2.0 * np.real(np.conj(g) * numer)
                    + (np.abs(g) ** 2) * denom)
        idx = int(np.argmin(residual))                          # first minimum
        per_window_best[int(k)] = float(residual[idx])
        if residual[idx] < best_residual:
            best_residual = float(residual[idx])
            best_k, best_b, best_g = int(k), seqs[idx].copy(), complex(g[idx])

    n_tied = int(sum(1 for v in per_window_best.values() if v == best_residual))
    return JointOracleResult(
        k=int(best_k),
        symbols=best_b,
        gain=complex(best_g),
        residual=best_residual,
        explained=float(y_norm2 - best_residual),
        y_norm2=y_norm2,
        n_windows=len(ks),
        n_pairs_evaluated=n_pairs,
        n_tied_windows=n_tied,
        gain_model=GainModel(gain_model),
    )


# ----------------------------------------------------------------------
# Degeneracy generators
# ----------------------------------------------------------------------
def _rotated(magnitudes: Sequence[float], phases: Sequence[float]) -> np.ndarray:
    m = np.asarray(magnitudes, dtype=np.float64)
    p = np.asarray(phases, dtype=np.float64)
    return m * np.exp(1j * p)


def degenerate_cases(rng: Optional[np.random.Generator] = None,
                     n_blocks: int = 4) -> dict[str, np.ndarray]:
    """The pathological correlation vectors named in the task book.

    Each entry is a ``(B,)`` complex vector designed to break a specific
    assumption:

    ``all_zero``
        Every component zero: ``psi`` is identically 0, every ``b`` is optimal,
        there are no events at all, and the sweep must still return a legal
        sequence with value 0 rather than dividing by zero or raising.
    ``single_zero_component`` / ``half_zero``
        Zero components contribute no event but do contribute a (zero) term; the
        event count must drop accordingly while the value stays correct.
    ``duplicate_events``
        Several components sharing one event phase: the unique-event set is
        smaller than ``B`` and the interval structure must not degenerate.
    ``on_axes`` / ``on_diagonals``
        Phases that are exact multiples of ``pi/2`` (events land on 0) or of
        ``pi/4`` (events land exactly on the branch switches), the two placements
        where ``|Re| == |Im|`` and the tie-break is exercised.
    ``exact_tie_two_optima``
        Constructed so that two *different* ``b`` attain the same maximum, so a
        test can require membership in the optimal set rather than one answer.
    ``tiny`` / ``huge`` / ``extreme_dynamic_range``
        Magnitudes near ``1e-300``, near ``1e300`` and spanning 300 decades, to
        expose underflow, overflow and cancellation in the sum of moduli.
    ``b1_tight``
        All components share one common QPSK-alignable phase, so the triangle
        bound ``U_1`` is attained with equality -- the case where a ``<=``
        stopping rule can prune a tied optimum.
    """
    rng = np.random.default_rng(0) if rng is None else rng
    B = int(n_blocks)
    cases: dict[str, np.ndarray] = {}

    cases["all_zero"] = np.zeros(B, dtype=np.complex128)

    c = _rotated(rng.uniform(0.5, 2.0, B), rng.uniform(0, 2 * np.pi, B))
    c[0] = 0.0
    cases["single_zero_component"] = c

    c = _rotated(rng.uniform(0.5, 2.0, B), rng.uniform(0, 2 * np.pi, B))
    c[::2] = 0.0
    cases["half_zero"] = c

    # All components on the same ray -> one single event phase, repeated B times.
    cases["duplicate_events"] = _rotated(rng.uniform(0.5, 2.0, B),
                                         np.full(B, 0.37))

    cases["on_axes"] = _rotated(rng.uniform(0.5, 2.0, B),
                                (np.arange(B) % 4) * (np.pi / 2))
    cases["on_diagonals"] = _rotated(rng.uniform(0.5, 2.0, B),
                                     np.pi / 4 + (np.arange(B) % 4) * (np.pi / 2))

    # Two coordinates equal and real, rest zero: b = (1,1,...) and b = (j,j,...)
    # both give |b^H c| = |c0 + c1|, an exact tie between distinct sequences.
    c = np.zeros(B, dtype=np.complex128)
    c[0] = 1.0
    if B > 1:
        c[1] = 1.0
    cases["exact_tie_two_optima"] = c

    cases["tiny"] = _rotated(np.full(B, 1e-300), rng.uniform(0, 2 * np.pi, B))
    cases["huge"] = _rotated(np.full(B, 1e300), rng.uniform(0, 2 * np.pi, B))
    mags = np.array([1e-150, 1e-50, 1.0, 1e50, 1e150][:B], dtype=np.float64)
    if mags.size < B:
        mags = np.resize(mags, B)
    cases["extreme_dynamic_range"] = _rotated(mags, rng.uniform(0, 2 * np.pi, B))

    # b1-tight: c_r = rho_r * q_r for a common phase and QPSK points q_r, so a
    # single phi aligns every component and U_1 == J*.
    q = QPSK_ALPHABET[rng.integers(0, 4, size=B)]
    cases["b1_tight"] = _rotated(rng.uniform(0.5, 2.0, B), np.zeros(B)) * q

    return cases
