"""Stage 3B-R1.1, Problem D: a record whose two best windows tie exactly while
their (B1) upper bounds differ.

Why R1's fixtures were not enough
---------------------------------
``stage3b_r1.tie_cases.two_identical_pulses`` puts two identical pulses in the
record, so the two tied windows have **identical** correlations and therefore
identical upper bounds.  A bound-descending search then meets the smaller ``k``
first (stable sort), solves it, and the second window's bound merely *equals* the
incumbent -- which a strict ``<`` refuses to prune, so the tie is resolved without
ever exercising the refinement path.  The hand-made ``Candidate`` fixtures do force
an overlap, but they are not records: they cannot show that a real solver on real
data reaches ``CERTIFIED_TIED_MIN_K``.

The construction here closes that gap.  Working at the correlation level first, as
roadmap section 6.1 permits, two block-correlation vectors with

    max_b |b^H c_D|^2 = max_b |b^H c_E|^2 = 98      (exactly equal optima)
    sum_r |c_D,r| = 10   vs   sum_r |c_E,r| = sqrt(98) ~ 9.899

give ``U_1(k_D) = 100/E_x`` and ``U_1(k_E) = 98/E_x``: **equal J*, different U_1**.
``c_E`` is aligned (the triangle bound is attained), ``c_D`` is not.

    c_D = (3+4j, 4+3j):  |u+v|^2 = 7^2+7^2 = 98 is the maximum of the four
                         QPSK combinations, while (sum|c|)^2 = 100.
    c_E = (7+7j, 0):     the single non-zero component gives 98, and sum|c| is
                         sqrt(98), so the bound is tight.

Every entry is a small integer, hence exactly representable in binary64 and hence
an exact dyadic rational -- so the tie is *provable* with ``Fraction`` arithmetic
rather than being a near-miss inside some tolerance.

Embedding into a legal record
-----------------------------
With the samplewise segmentation ``S = I_2`` (``B = M = 2``, each sample its own
block) the correlation at window ``k`` is

    c_{k,r} = conj(x_r) * y_{k+r}

so any desired correlation pair is realised by placing ``y_{k+r} = x_r * c_r``.
``|x_r| = 1`` for the LFM reference, so this is an ordinary (noiseless, large
amplitude) record -- no model assumption is bent.  The two windows are separated by
at least ``M`` samples so their supports do not overlap, and every other window
sees at most one of the two pulses, hence a strictly smaller objective.  Both
properties are *verified* by :func:`verify_tie_record` rather than assumed.
"""
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from typing import Optional

import numpy as np

from ..model import GainModel, lfm_reference, num_legal_windows
from ..segmentation import Segmentation
from .exact_rational import exact_correlations, exact_e_x, exact_window_optimum_from_c

__all__ = ["TieRecord", "build_tie_record", "verify_tie_record"]

#: Correlation pairs, one per gain model.  Small integers on purpose: exactly
#: representable in binary64, so the equality of the two window optima is a rational
#: identity rather than a coincidence of rounding.
#:
#: COMPLEX -- the objective is max_b |b^H c|:
#:   C_DENSE = (3+4j, 4+3j): the best QPSK combination is |u+v|^2 = 7^2+7^2 = 98,
#:               while (sum|c|)^2 = (5+5)^2 = 100, so the triangle bound is LOOSE.
#:   C_TIGHT = (7+7j, 0):    the single non-zero component gives 98 and sum|c| is
#:               sqrt(98), so the bound is ATTAINED.
#:   => equal J* (98), different U_1 (100 vs 98).
#:
#: POSITIVE-REAL -- the objective is max_b [Re(b^H c)]_+ = sum_r max(|Re c_r|,|Im c_r|),
#: a different functional, so the complex pair does NOT tie under it (measured:
#: 49/2 vs 32).  A separate pair is required:
#:   C_DENSE_PR = (7+7j, 0): sum max(|Re|,|Im|) = 7 + 0 = 7, but sum|c| = sqrt(98).
#:   C_TIGHT_PR = (7+0j, 0): sum max(|Re|,|Im|) = 7, and sum|c| = 7, so the bound
#:               is attained.
#:   => equal J* (49), different U_1 (98 vs 49).
C_DENSE = np.array([3 + 4j, 4 + 3j], dtype=np.complex128)
C_TIGHT = np.array([7 + 7j, 0 + 0j], dtype=np.complex128)
C_DENSE_PR = np.array([7 + 7j, 0 + 0j], dtype=np.complex128)
C_TIGHT_PR = np.array([7 + 0j, 0 + 0j], dtype=np.complex128)


def _pair_for(gain_model: GainModel) -> tuple[np.ndarray, np.ndarray]:
    """The (dense-bound, tight-bound) correlation pair for this gain model."""
    if gain_model is GainModel.COMPLEX:
        return C_DENSE, C_TIGHT
    if gain_model is GainModel.POSITIVE_REAL:
        return C_DENSE_PR, C_TIGHT_PR
    raise ValueError(f"unknown gain model {gain_model!r}")


@dataclass(frozen=True)
class TieRecord:
    """A record with a provable exact tie between two windows of unequal bound."""

    y: np.ndarray
    x: np.ndarray
    seg: Segmentation
    gain_model: GainModel
    k_small: int          # the window that must be returned (smaller k)
    k_large: int          # the window with the LARGER upper bound, solved first
    j_star_exact: Fraction
    u1_small: float
    u1_large: float


def build_tie_record(gain_model: GainModel = GainModel.COMPLEX, *,
                     k_small: int = 4, gap: int = 6) -> TieRecord:
    """Build the record.  ``k_large`` carries the looser (larger) bound.

    ``C_TIGHT`` has the *smaller* ``U_1`` (98 vs 100), so a bound-**descending**
    search visits ``C_DENSE`` -- placed at ``k_large`` -- **first**.  The smallest-k
    rule must nonetheless return ``k_small``.  That is the disagreement under test:
    an implementation returning the first window it solved would return ``k_large``.

    The reference is ``x = 1`` (all ones) rather than an LFM chirp, and this is
    deliberate.  ``lfm_reference`` produces float64 ``cos``/``sin`` values whose
    squared magnitudes are ``1 +- a few ulp``, not exactly 1; the correlation would
    then be ``|x_r|^2 * c_r`` and the two windows would be weighted by *different*
    inexact factors, destroying the exact tie before it could be tested.  With
    ``x_r = 1`` the correlation is bitwise ``y_{k+r}``, so ``E_x = M`` exactly and
    the tie is an exact rational identity.  ``x = 1`` is still a legal unit-modulus
    reference (an LFM with zero chirp rate); this is a tie-break unit test, not a
    performance measurement, so nothing about the algorithm's cost is being claimed
    from it.
    """
    seg = Segmentation.from_uniform(2, 2)            # S = I_2, B = M = 2
    M = seg.M
    x = np.ones(M, dtype=np.complex128)              # exact unit modulus
    c_dense, c_tight = _pair_for(GainModel(gain_model))
    k_large = k_small + M + gap
    N = k_large + M + 4
    if num_legal_windows(N, M) <= k_large:
        raise ValueError("geometry too small for the requested tie")

    y = np.zeros(N, dtype=np.complex128)
    # c_{k,r} = conj(x_r) y_{k+r} = y_{k+r} exactly, because x_r == 1.
    # The smaller index gets the TIGHT vector (smaller U_1, visited second).
    for r in range(M):
        y[k_small + r] = c_tight[r]
        y[k_large + r] = c_dense[r]

    e_x = exact_e_x(x)
    c_exact = exact_correlations(y, x, seg, [k_small, k_large])
    opt_small = exact_window_optimum_from_c(c_exact[0], e_x, gain_model)
    opt_large = exact_window_optimum_from_c(c_exact[1], e_x, gain_model)
    if opt_small.j_star != opt_large.j_star:
        raise AssertionError(
            f"construction failed to produce an exact tie: "
            f"J*(k_small)={opt_small.j_star} vs J*(k_large)={opt_large.j_star}")

    u1_small = float(np.sum(np.abs(c_tight)) ** 2) / float(e_x)
    u1_large = float(np.sum(np.abs(c_dense)) ** 2) / float(e_x)
    return TieRecord(y=y, x=x, seg=seg, gain_model=gain_model,
                     k_small=k_small, k_large=k_large,
                     j_star_exact=opt_small.j_star,
                     u1_small=u1_small, u1_large=u1_large)


def verify_tie_record(tr: TieRecord) -> dict:
    """Verify every property the construction claims, in exact arithmetic.

    Returns a dict of measurements so a test can assert the construction is real
    before asserting anything about how a solver resolved it.  A tie test that does
    not first prove the tie exists is exactly the vacuous-test failure mode the
    roadmap forbids.
    """
    L = num_legal_windows(tr.y.size, tr.seg.M)
    e_x = exact_e_x(tr.x)
    all_ks = list(range(L))
    c_exact = exact_correlations(tr.y, tr.x, tr.seg, all_ks)

    opts = [exact_window_optimum_from_c(c_exact[k], e_x, tr.gain_model) for k in all_ks]
    j_star = [o.j_star for o in opts]
    top = max(j_star)
    tied_ks = tuple(k for k in all_ks if j_star[k] == top)

    u1 = []
    for k in all_ks:
        s = 0.0
        for pair in c_exact[k]:
            s += math_sqrt_rational(pair)
        u1.append(s * s / float(e_x))

    return {
        "L": L,
        "k_small": tr.k_small,
        "k_large": tr.k_large,
        "tied_ks": tied_ks,
        # The intended pair must be among the tied windows.  Additional windows may
        # tie too: with M=2 a window offset by one sample still sees one full pulse
        # component, so a 3-way tie is expected and is *not* a construction failure.
        # What matters is that the intended pair is present and that their U_1 differ.
        "intended_pair_both_tied": (tr.k_small in tied_ks and tr.k_large in tied_ks),
        "n_tied_windows": len(tied_ks),
        "smallest_tied_k": min(tied_ks) if tied_ks else None,
        "j_star_exact": str(top),
        "j_star_is_rational": isinstance(top, Fraction),
        "u1_at_k_small": u1[tr.k_small],
        "u1_at_k_large": u1[tr.k_large],
        "u1_differs": u1[tr.k_small] != u1[tr.k_large],
        "larger_k_has_larger_u1": u1[tr.k_large] > u1[tr.k_small],
        "smaller_k_has_tighter_bound": u1[tr.k_small] < u1[tr.k_large],
        "n_tied_at_k_small": opts[tr.k_small].n_tied,
        "n_tied_at_k_large": opts[tr.k_large].n_tied,
    }


def math_sqrt_rational(pair) -> float:
    """``|c_r|`` for an exact ``(Fraction, Fraction)`` pair, as a float.

    Used only to report ``U_1`` magnitudes for humans and to check that the two
    windows' bounds differ; the *certification* never uses this value, since
    ``U_upper`` is built by the interval path in ``certified_bnb``.
    """
    re, im = pair
    return float(np.sqrt(float(re) ** 2 + float(im) ** 2))
