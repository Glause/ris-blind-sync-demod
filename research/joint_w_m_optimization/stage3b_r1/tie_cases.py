"""Stage 3B-R1, Problem C: deterministic tie constructions.

Why random records are not enough
---------------------------------
The Stage 3B samplewise campaign ran 240 records and reported ``n_tied_windows``
of 1 on **every single one**.  A tie-break test driven by random data therefore
never entered the branch it claims to cover -- the assertion
``if tied: assert min_k`` passes vacuously when ``tied`` is never true.  Section
2.3 forbids exactly that.  Everything here constructs the tie *by hand*, and every
constructor returns the tie it was supposed to create so the test can assert the
tie actually exists before asserting anything about how it was resolved.

Two levels are covered, because they test different things:

``two_identical_pulses``
    An end-to-end record-level tie.  Two non-overlapping copies of the same pulse
    at ``k1 < k2`` give bitwise-identical block correlations, hence identical
    profile likelihood *and* identical (B1) bounds.  This exercises the smallest-k
    rule through the whole solver, and also exercises the ``<=`` versus ``<``
    question: with a non-strict stop, the second window can be pruned before it is
    ever solved.

``candidates_*``
    Certification-logic-level ties with *controlled* intervals, which cannot be
    produced reliably from a physical record.  These separate the three outcomes
    the certification must be able to report -- strictly separated, mathematically
    tied, and genuinely unresolved -- and include the case section 2.2 is most
    worried about: the candidate with the **larger upper bound sits at the larger
    k**, so a bound-descending search meets it first and a naive implementation
    returns it instead of the smallest k.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence

import numpy as np

from ..model import GainModel, lfm_reference, num_legal_windows
from ..segmentation import Segmentation

__all__ = [
    "TiedRecord",
    "candidate_set_bound_order_conflicts_with_k",
    "candidate_set_exactly_tied",
    "candidate_set_overlap_unresolvable",
    "candidate_set_strictly_separated",
    "phase_sweep_internal_tie",
    "positive_real_tie_no_gauge",
    "two_identical_pulses",
]


@dataclass(frozen=True)
class TiedRecord:
    """A record built to contain an exact tie, plus the tie's description."""

    y: np.ndarray
    x: np.ndarray
    seg: Segmentation
    gain_model: GainModel
    tied_ks: tuple
    description: str


def two_identical_pulses(seg: Optional[Segmentation] = None, *,
                         k1: int = 3, gap: int = 12,
                         gain_model: GainModel = GainModel.COMPLEX,
                         g: complex = 1.7 - 0.4j,
                         b: Optional[Sequence[complex]] = None) -> TiedRecord:
    """Two non-overlapping identical pulses -> an exact tie between two windows.

    Noise is **zero by construction**.  With ``y = g (P_{k1} + P_{k2}) X S b`` the
    block correlations at ``k1`` and ``k2`` are bitwise identical, so
    ``J_{k1} = J_{k2}`` exactly and ``U_1(k1) = U_1(k2)`` exactly.  Both the
    full-window scan and any bound-pruned search must return ``k1``, the smaller.

    Any other window sees only part of one pulse or none, so its objective is
    strictly smaller; the tie is between exactly these two.
    """
    seg = seg if seg is not None else Segmentation.from_lengths([3, 4, 2, 5])
    M = seg.M
    k2 = k1 + gap + M
    N = k2 + M + 5
    if num_legal_windows(N, M) <= k2:
        raise ValueError("geometry too small for the requested tie")
    x = lfm_reference(M, 8e-6, 10e6)
    if b is None:
        b = np.array([1 + 0j, 1j, -1 + 0j, 1j][: seg.B] * 4, dtype=np.complex128)[: seg.B]
    b = np.asarray(b, dtype=np.complex128)
    if b.size != seg.B:
        raise ValueError(f"b must have exactly B={seg.B} entries")
    m = seg.matrix.astype(np.complex128) @ b
    pulse = g * (x * m)
    y = np.zeros(N, dtype=np.complex128)
    y[k1:k1 + M] += pulse
    y[k2:k2 + M] += pulse
    return TiedRecord(y=y, x=x, seg=seg, gain_model=gain_model,
                      tied_ks=(k1, k2),
                      description=("two identical noiseless pulses at k1 and k2; "
                                   "J and U_1 are bitwise equal at both, so the "
                                   "smallest-k rule must select k1"))


def phase_sweep_internal_tie(n_blocks: int = 4) -> np.ndarray:
    """A correlation vector with several *distinct* optimal QPSK sequences.

    ``c = (1, 1, 0, 0)``: the two non-zero components give ``|b^H c| = 2`` for
    ``b_0 = b_1`` (four choices: both 1, both j, both -1, both -j) and the zero
    components are free (four choices each), so the optimal set has
    ``4 * 4 * 4 = 64`` members.  Any returned member is correct; what must be
    deterministic is *which* one, and under a complex gain all 4 global rotations
    are the same physical answer.
    """
    c = np.zeros(int(n_blocks), dtype=np.complex128)
    c[0] = 1.0
    if n_blocks > 1:
        c[1] = 1.0
    return c


def positive_real_tie_no_gauge(n_blocks: int = 4) -> np.ndarray:
    """Same tie as above, but the positive-real model admits **no** gauge.

    ``c = (1, 1, 0, 0)`` maximises ``[Re(b^H c)]_+`` at 2 for ``b_0 = b_1 = 1``;
    the global rotation ``b -> j b`` gives ``Re = 0`` and is therefore *not*
    optimal.  A tie-break that quietly applied the complex-gain canonicalisation
    here would return a wrong (non-optimal) sequence, which is what this case is
    for.
    """
    return phase_sweep_internal_tie(n_blocks)


# ----------------------------------------------------------------------
# Certification-logic-level candidate sets
# ----------------------------------------------------------------------
def _cand(k, lo, hi, source="b1_bound", explained=None, feasible=True):
    from .candidate_certification import Candidate
    return Candidate(
        k=int(k), j_lower=float(lo), j_upper=float(hi), j_upper_source=source,
        explained=float(explained if explained is not None else lo),
        symbols=np.array([1 + 0j]), gain=complex(1.0), feasible=bool(feasible))


def candidate_set_strictly_separated() -> list:
    """One candidate strictly dominates: certification must be UNIQUE, no HP work."""
    return [_cand(7, 0.90, 0.91), _cand(2, 0.50, 0.60), _cand(9, 0.40, 0.55)]


def candidate_set_exactly_tied() -> list:
    """Two candidates mathematically tied -> must return the smaller k and list both."""
    return [_cand(7, 0.90, 0.95), _cand(3, 0.90, 0.95)]


def candidate_set_bound_order_conflicts_with_k() -> list:
    """The dangerous ordering: the *larger* k carries the *larger* upper bound.

    ``k = 9`` has ``J^U = 0.99`` while ``k = 2`` has ``J^U = 0.93``; a
    bound-descending search therefore solves ``k = 9`` first.  Both turn out to
    attain the same optimum, so the smallest-k rule must still return ``k = 2``.
    An implementation that returns the first window it solved fails here.
    """
    return [_cand(9, 0.80, 0.99), _cand(2, 0.80, 0.93)]


def candidate_set_overlap_unresolvable() -> list:
    """Overlapping certified intervals that float64 alone cannot separate.

    ``k = 4`` has the higher lower bound but ``k = 1``'s upper bound reaches above
    it, so the interval test cannot exclude ``k = 1`` and refinement must run.
    Whether the outcome is UNIQUE or TIED depends on the high-precision value of
    the underlying correlations; the point of the fixture is that the *float64*
    centre values are not allowed to decide it.
    """
    return [_cand(4, 0.800, 0.830), _cand(1, 0.790, 0.845)]
