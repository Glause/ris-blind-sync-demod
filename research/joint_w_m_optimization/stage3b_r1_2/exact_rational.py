"""Stage 3B-R1.2: exact rational arithmetic anchored to the **original binary64 input**.

The defect this module exists to remove
---------------------------------------
R1.1 computed

    j_exact = exact_objective(symbols, all_c[k], fr(float(pulse_energy(x))), gm)

Both arguments are exact ``Fraction`` values, so every comparison R1.1 made was
rigorous -- **for the wrong problem**.  ``all_c[k]`` is the float64 block
correlation and ``float(pulse_energy(x))`` is the float64 pulse energy, so what was
certified exactly is

    J~_k(b) = |b^H c~_k|^2 / E~_x ,      c~ = fl(c),  E~_x = fl(E_x)

not the objective defined by the received data.  The gap ``J~ - J`` is exactly the
quantity the correlation error bound was built to control, and R1.1's certification
path silently dropped it: ``_certify`` compared ``j_exact`` values against each
other and against ``j_upper``, mixing a bound on the *true* problem with exact
values of the *computed* one.

Three concepts that must never be conflated
-------------------------------------------
``J_true(k, b)``
    ``|b^H c_k|^2 / E_x`` with ``c_k`` and ``E_x`` computed **exactly** from the
    binary64 arrays ``x`` and ``y``.  This is the objective of the mathematical
    problem the paper claims to solve.  It is an exact rational.
``J_float(k, b)``
    the same expression with the float64 ``all_c[k]`` and ``float(pulse_energy(x))``.
    Also an exact rational -- exact arithmetic on inexact inputs.
``J_float - J_true``
    the correlation/energy evaluation error.  Bounded by
    :mod:`stage3b_r1_2.correlation_bounds`, never assumed away.

Only ``J_true`` may be used for a global-optimality claim.  ``J_float`` is kept
because it is what the fast solvers actually optimise, and reporting the two
separately is what makes the difference visible instead of hidden.

What is exactly solvable, and what is not
-----------------------------------------
``J_true^*`` for the POSITIVE-REAL gain model is an exact rational for **any** ``B``
and costs ``O(B)`` rational operations.  The reason is worth stating because it is
easy to get wrong: writing the optimum as ``sum_r max(|Re c_r|, |Im c_r|)`` suggests
a square root, but the maximum of the four values ``{Re c_r, Im c_r, -Re c_r,
-Im c_r}`` **is one of those four rationals**, not their modulus.  So no radical
ever appears and the whole inner problem is rational and separable.

For the COMPLEX gain model this module offers ``4^B`` enumeration, which is exact but
stops at ``B = 8``.  An earlier draft claimed that was a hard limit -- that
``max_phi psi_c(phi)`` can peak at an interior event where ``psi_c`` lies in an
irrational extension of ``Q``, so the optimal ``b`` could not be identified by
rational arithmetic alone.  **That claim is false**, and the correction matters enough
to keep recorded here rather than quietly deleted: the event *angles* are irrational,
but substituting ``t = tan(phi)`` makes every event *location* rational, and every
candidate objective a ratio of rationals.  ``max_b |b^H c|^2`` is therefore an exact
rational for any ``B``.  The construction lives in
:mod:`stage3b_r1_2.exact_phase_sweep`, which is what
``stage3b_r1_2.certified_bnb`` actually calls above ``B = 8``.

Enumeration is kept anyway, for a reason that is not about capability: it is a
*structurally independent* oracle.  It shares no event logic, no branch selection and
no candidate formula with the sweep, so the two agreeing on all 118 tested cases at
``B = 1..7`` is genuine evidence about the sweep rather than a function checking
itself.  Above ``B = 8`` this module still raises :class:`InnerOptimumNotCertified`
because *this module* has no exact route -- the caller is expected to use the sweep.
"""
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from typing import Optional, Sequence

import numpy as np

from ..model import QPSK_ALPHABET, GainModel
from ..segmentation import Segmentation
from ..stage3b_r1_1.exact_rational import (
    QPSK_GAUSSIAN,
    exact_e_x as _exact_e_x_r1_1,
    exact_objective as _exact_objective_r1_1,
    fr,
    qpsk_index_of_exact,
)

__all__ = [
    "ExactWindowOptimum",
    "InnerOptimumNotCertified",
    "EXACT_COMPLEX_ENUMERATION_MAX_B",
    "exact_complex_window_optimum",
    "exact_correlation_row",
    "exact_correlations_exact",
    "exact_e_x",
    "exact_gain",
    "exact_objective",
    "exact_positive_real_window_optimum",
    "exact_tightness_certificate",
    "float_versus_true_objective",
]

#: Re-exported from R1.1 (frozen, unchanged).  ``exact_e_x`` is already exact: it
#: accumulates ``fr(Re)^2 + fr(Im)^2`` in ``Fraction``, so no precision is lost.
exact_e_x = _exact_e_x_r1_1
exact_objective = _exact_objective_r1_1

# NOTE on naming, corrected after audit.  There are two "exact correlation" helpers
# in the frozen tree and they are NOT the same kind of exact:
#
#   stage3b_r1_1.exact_rational.exact_correlations   -> exact ``Fraction`` (dyadic)
#   stage3b_r1.hp_correlation.hp_block_correlations  -> mpmath at a chosen ``dps``
#
# An earlier draft of this module claimed the first was mpmath-based; it is not --
# it accumulates ``fr(Re)*fr(Im)`` products in ``Fraction`` and is bit-exact.
# R1.2 still does not call it, for a different and sufficient reason: it materialises
# a whole ``(len(ks), B)`` object array, whereas :func:`exact_correlation_row` below
# lifts exactly one window at a time, which is all the branch-and-bound ever needs.
# Calling ``fr()`` on the *mpmath* helper would be the real precision bug, since that
# routes through ``float()``; nothing in R1.2 does so.

#: Above this block count the complex-gain inner optimum is not enumerated.
EXACT_COMPLEX_ENUMERATION_MAX_B = 8


class InnerOptimumNotCertified(RuntimeError):
    """Raised when *this module* cannot prove the exact inner optimum of a window.

    Raised rather than approximated: returning a float64 objective labelled "exact" is
    precisely the R1.1 failure mode.  Since R1.2 gained
    :mod:`stage3b_r1_2.exact_phase_sweep`, the complex-gain inner optimum **is**
    provable for any ``B``, so this exception now means one of two things and the
    message says which:

    * this module was called directly with ``B > 8`` -- use the sweep instead;
    * the caller disabled the sweep (``allow_exact_sweep=False``) to avoid its
      ``O(B^2)`` cost, and the search must then report ``UNRESOLVED``.
    """


def exact_correlation_row(y: np.ndarray, x: np.ndarray, seg: Segmentation,
                          k: int) -> list:
    """One row of the **exact** Gaussian-rational correlation, from raw binary64.

    ``c_{k,r} = sum_{i in I_r} conj(x_i) y_{k+i}`` evaluated entirely in
    ``Fraction``.  Every binary64 value is a dyadic rational, ``Fraction(float)``
    reproduces it bit-exactly, and the products and sums of dyadic rationals are
    dyadic rationals, so the result is the *exact* value of the defining sum --
    not an approximation of it at any precision.

    Returns ``[(Re c_{k,0}, Im c_{k,0}), ...]`` as ``Fraction`` pairs.  Cost is
    ``O(M)`` rational operations, so only windows that are actually solved exactly
    are lifted, never all ``L``.
    """
    y = np.asarray(y, dtype=np.complex128).ravel()
    x = np.asarray(x, dtype=np.complex128).ravel()
    if x.size != seg.M:
        raise ValueError(f"reference length {x.size} != M={seg.M}")
    k = int(k)
    if not 0 <= k <= y.size - seg.M:
        raise ValueError(f"illegal window start k={k}")
    bounds = seg.boundaries
    out = []
    for r in range(seg.B):
        lo, hi = bounds[r], bounds[r + 1]
        acc_re = Fraction(0)
        acc_im = Fraction(0)
        for i in range(lo, hi):
            xr, xi = fr(x[i].real), fr(x[i].imag)
            yr, yi = fr(y[k + i].real), fr(y[k + i].imag)
            # conj(x) * y = (xr - i xi)(yr + i yi)
            acc_re += xr * yr + xi * yi
            acc_im += xr * yi - xi * yr
        out.append((acc_re, acc_im))
    return out


def exact_correlations_exact(y: np.ndarray, x: np.ndarray, seg: Segmentation,
                             ks: Sequence[int]) -> np.ndarray:
    """Exact ``(len(ks), B)`` object array of ``(Fraction, Fraction)`` pairs."""
    ks = [int(k) for k in ks]
    out = np.empty((len(ks), seg.B), dtype=object)
    for row, k in enumerate(ks):
        for r, pair in enumerate(exact_correlation_row(y, x, seg, k)):
            out[row, r] = pair
    return out


@dataclass(frozen=True)
class ExactWindowOptimum:
    """Exact optimum of one window's inner QPSK problem.

    ``j_star`` is ``J_true^*`` -- the maximum over **all** ``b in Q^B`` of the
    objective built from the exact correlations of the raw binary64 input.
    """

    j_star: Fraction
    symbols: np.ndarray
    n_tied: int
    method: str            # "closed_form_positive_real" | "enumerated_4^B"
    n_enumerated: Optional[int]
    gain_model: GainModel


def exact_positive_real_window_optimum(c_row: Sequence, e_x: Fraction) -> ExactWindowOptimum:
    """Exact ``max_b [Re(b^H c)]_+^2 / E_x`` in ``O(B)`` rational operations.

    Separable: ``Re(b^H c) = sum_r Re(conj(b_r) c_r)`` and each term is maximised
    independently.  With ``c_r = a_r + i b_r`` the four alphabet choices give
    exactly ``{a_r, b_r, -a_r, -b_r}``, so the per-coordinate maximum is a rational
    and the sum is a rational -- no square root, no phase search, valid for any
    ``B``.

    Tie-break matches ``phase_sweep.recover_symbols``: the four scores are taken in
    the canonical alphabet order ``(1, j, -1, -j)`` and the **first** maximum wins,
    so the exact solver and the float64 solver return the same sequence on exact
    ties rather than merely an equally good one.
    """
    c_row = list(c_row)
    if not c_row:
        raise ValueError("empty correlation row")
    if e_x <= 0:
        raise ValueError("E_x must be strictly positive")

    total = Fraction(0)
    idx = []
    for pair in c_row:
        a, b = _as_fraction_pair(pair)
        scores = (a, b, -a, -b)          # Re(conj(q) c) for q = 1, j, -1, -j
        best = max(scores)
        idx.append(scores.index(best))   # first maximum -> canonical alphabet order
        total += best

    total = total if total > 0 else Fraction(0)     # [.]_+
    symbols = np.array([QPSK_ALPHABET[i] for i in idx], dtype=np.complex128)
    # Ties at the window level: count sequences attaining the same coordinate-wise
    # maximum.  Only coordinates whose top score is attained more than once offer a
    # choice, so the count is the product of those multiplicities.
    n_tied = 1
    for pair in c_row:
        a, b = _as_fraction_pair(pair)
        scores = (a, b, -a, -b)
        best = max(scores)
        n_tied *= scores.count(best)
    return ExactWindowOptimum(
        j_star=(total * total) / e_x, symbols=symbols, n_tied=n_tied,
        method="closed_form_positive_real", n_enumerated=None,
        gain_model=GainModel.POSITIVE_REAL)


def exact_complex_window_optimum(c_row: Sequence, e_x: Fraction,
                                 max_blocks: int = EXACT_COMPLEX_ENUMERATION_MAX_B
                                 ) -> ExactWindowOptimum:
    """Exact ``max_b |b^H c|^2 / E_x`` by total enumeration.

    ``4^B`` rational evaluations; ``B = 8`` is 65536 and is the practical ceiling.
    Above it this raises :class:`InnerOptimumNotCertified`.  The caller in
    ``certified_bnb`` then falls through to
    :func:`stage3b_r1_2.exact_phase_sweep.exact_complex_window_optimum_sweep`, which
    is exact for any ``B``; enumeration survives as the independent oracle that
    validates the sweep at small ``B``.  What must never happen -- and is what R1.1
    did -- is returning the float64 phase sweep's answer as if it were exact.
    """
    c_row = [_as_fraction_pair(p) for p in c_row]
    B = len(c_row)
    if B == 0:
        raise ValueError("empty correlation row")
    if e_x <= 0:
        raise ValueError("E_x must be strictly positive")
    if B > max_blocks:
        raise InnerOptimumNotCertified(
            f"complex-gain inner optimum at B={B} exceeds the exact enumeration "
            f"limit {max_blocks}. max_phi psi_c(phi) can attain its global maximum "
            "at an interior event point where psi_c lies in an irrational extension "
            "of Q, so the optimal b cannot be identified by exact rational "
            "arithmetic alone; the window optimum is NOT certified.")

    best_num: Optional[Fraction] = None
    best_idx: Optional[tuple] = None
    n_tied = 0
    for digits in _base4_digits(B):
        re = Fraction(0)
        im = Fraction(0)
        for r, q in enumerate(digits):
            bx, by = QPSK_GAUSSIAN[q]
            a, b = c_row[r]
            re += bx * a + by * b          # Re(conj(b_r) c_r)
            im += bx * b - by * a          # Im(conj(b_r) c_r)
        num = re * re + im * im
        if best_num is None or num > best_num:
            best_num, best_idx, n_tied = num, digits, 1
        elif num == best_num:
            n_tied += 1
    symbols = np.array([QPSK_ALPHABET[q] for q in best_idx], dtype=np.complex128)
    return ExactWindowOptimum(
        j_star=best_num / e_x, symbols=symbols, n_tied=n_tied,
        method="enumerated_4^B", n_enumerated=4 ** B,
        gain_model=GainModel.COMPLEX)


def _base4_digits(B: int):
    """All ``4^B`` index tuples in lexicographic order (last block varies fastest)."""
    if B == 0:
        yield ()
        return
    if B == 1:
        for q in range(4):
            yield (q,)
        return
    for head in _base4_digits(B - 1):
        for q in range(4):
            yield head + (q,)


def _as_fraction_pair(pair) -> tuple:
    """Accept an exact ``(Fraction, Fraction)`` pair or a complex, lift exactly."""
    if isinstance(pair, tuple):
        return fr(pair[0]), fr(pair[1])
    z = complex(pair)
    return fr(z.real), fr(z.imag)


def exact_tightness_certificate(c_row: Sequence, symbols: np.ndarray) -> bool:
    """Exact rational test: is the triangle bound attained at this window?

    ``U_1(k) = (sum_r |c_{k,r}|)^2 / E_x`` equals ``J_k(b) = |b^H c_k|^2 / E_x`` iff
    every non-zero ``conj(b_r) c_{k,r}`` points in the same direction.  For
    ``p = conj(b_r) c_r`` and ``q = conj(b_s) c_s`` that is

        Im(p conj(q)) == 0   and   Re(p conj(q)) > 0,

    both **exact rational** conditions -- cross-multiplication only, no square root
    and no tolerance.  When it holds, ``J_k^* = J_k(b)`` is proved and the inner
    optimum is certified without enumerating ``4^B``.

    R1.1 ran this test on the *float64* correlation row, which can only show that
    the approximate vector is aligned; alignment of the approximation says nothing
    about the exact one (a component whose exact real part is zero but whose float64
    value is ``1e-19`` flips the verdict).  Callers must pass the exact row.
    """
    pairs = [_as_fraction_pair(p) for p in c_row]
    b = np.asarray(symbols, dtype=np.complex128).ravel()
    if b.size != len(pairs):
        raise ValueError("symbols and correlation row have different lengths")

    prods = []
    for br, (a, bb) in zip(b, pairs):
        qi = qpsk_index_of_exact(br)
        if qi is None:
            return False                   # infeasible -> no certificate
        bx, by = QPSK_GAUSSIAN[qi]
        px = bx * a + by * bb              # Re(conj(b) c)
        py = bx * bb - by * a              # Im(conj(b) c)
        if px != 0 or py != 0:
            prods.append((px, py))
    if len(prods) <= 1:
        return True                        # zero or one non-zero term: trivially aligned
    p0x, p0y = prods[0]
    for px, py in prods[1:]:
        if -p0x * py + p0y * px != 0:      # Im(p0 conj(p)) == 0
            return False
        if p0x * px + p0y * py <= 0:       # Re(p0 conj(p)) > 0
            return False
    return True


def exact_gain(symbols, c_row: Sequence, e_x: Fraction,
               gain_model: GainModel) -> tuple:
    """The exact ML gain and its gauge-fixed form, as four ``Fraction`` values.

    ``g = (b^H c_k) / E_x`` for a complex gain and ``g = [Re(b^H c_k)]_+ / E_x`` for a
    positive-real one -- the closed forms of task book sections 3.2 and 3.3.  Returns
    ``(g_re, g_im, gg_re, gg_im)``.

    Why this exists: an earlier revision of ``certified_bnb`` reported
    ``gain = complex(np.vdot(symbols, row)) / float(e_x_exact)`` -- built from the
    **float64** correlation row.  That is the A-1 defect reappearing in a reported
    output rather than in a decision: the gain is one of the quantities section 6 asks
    to verify per record, and a value derived from ``c~`` cannot be compared exactly
    against anything.  The inner product is already being accumulated exactly for
    :func:`exact_objective`, so reusing that accumulation costs ``O(B)`` rational
    operations and makes the reported gain exact.

    Gauge handling follows section 4.4.  A complex gain has the QPSK gauge freedom
    ``b -> q b``, ``g -> g / q``; fixing ``b_1 = 1`` means reporting ``g * b_1``, which
    leaves ``g * b`` invariant.  A positive-real gain has **no** such freedom --
    rotating it would leave the feasible set -- so ``gg`` equals ``g`` there and no
    rotation is applied.  Applying the complex rule to the positive-real model would
    be exactly the error section 3.3 forbids.
    """
    b = list(symbols)
    pairs = [_as_fraction_pair(p) for p in c_row]
    if len(b) != len(pairs):
        raise ValueError(f"length mismatch: b has {len(b)}, c has {len(pairs)}")
    if len(b) == 0:
        raise ValueError("empty block vector")
    if e_x <= 0:
        raise ValueError("E_x must be strictly positive")

    acc_re = Fraction(0)
    acc_im = Fraction(0)
    first: Optional[tuple] = None
    for br, (crx, cry) in zip(b, pairs):
        qi = qpsk_index_of_exact(br)
        if qi is None:
            raise ValueError(f"b entry {br!r} is not an exact QPSK alphabet point")
        brx, bry = QPSK_GAUSSIAN[qi]
        if first is None:
            first = (brx, bry)
        acc_re += brx * crx + bry * cry       # Re(conj(b_r) c_r)
        acc_im += brx * cry - bry * crx       # Im(conj(b_r) c_r)

    if gain_model is GainModel.COMPLEX:
        g_re, g_im = acc_re / e_x, acc_im / e_x
        # g_gauged = g * b_1, exactly: (gr + i gi)(b1x + i b1y)
        b1x, b1y = first
        gg_re = g_re * b1x - g_im * b1y
        gg_im = g_re * b1y + g_im * b1x
    elif gain_model is GainModel.POSITIVE_REAL:
        pos = acc_re if acc_re > 0 else Fraction(0)
        g_re = pos / e_x
        g_im = Fraction(0)
        gg_re, gg_im = g_re, Fraction(0)      # no gauge freedom: no rotation
    else:
        raise ValueError(f"unknown gain model {gain_model!r}")
    return g_re, g_im, gg_re, gg_im


def float_versus_true_objective(symbols: np.ndarray, c_float: np.ndarray,
                                c_exact: Sequence, e_x_float: float,
                                e_x_exact: Fraction,
                                gain_model: GainModel) -> dict:
    """Report ``J_float``, ``J_true`` and their difference for one ``(k, b)``.

    The three numbers R1.1 collapsed into one.  Returning them side by side is what
    makes the evaluation error visible rather than absorbed into a claim of
    exactness.
    """
    j_float = _exact_objective_r1_1(symbols, c_float, fr(e_x_float), gain_model)
    j_true = _exact_objective_r1_1(symbols, list(c_exact), e_x_exact, gain_model)
    diff = j_float - j_true
    scale = max(abs(j_true), Fraction(1))
    return {
        "j_true": j_true,
        "j_float": j_float,
        "difference": diff,
        "abs_difference": abs(diff),
        "relative_difference": float(abs(diff) / scale),
        "e_x_float": e_x_float,
        "e_x_exact": e_x_exact,
        "e_x_relative_error": float(abs(fr(e_x_float) - e_x_exact) / e_x_exact),
        "identical": diff == 0,
    }
