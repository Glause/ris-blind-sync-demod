"""Stage 3B-R1.1, Problem B: exact rational comparison of candidate objectives.

Why exact arithmetic is *available* here, not merely desirable
--------------------------------------------------------------
Roadmap section 4.3 asks whether the Gaussian-rational structure of QPSK
correlations can be exploited.  It can, and completely:

* every binary64 value **is** an exact dyadic rational ``m * 2^e``, and
  ``Fraction(float)`` reproduces it bit-exactly -- no decimal string, no rounding;
* ``x`` and ``y`` are binary64, so the exact block correlation
  ``c_{k,r} = sum_i conj(x_i) y_{k+i}`` is a Gaussian rational: both its real and
  imaginary parts are dyadic rationals;
* ``Q = {1, j, -1, -j}`` are Gaussian integers, exactly representable;
* therefore ``b^H c`` has dyadic-rational real and imaginary parts, ``|b^H c|^2``
  is a non-negative dyadic rational, ``E_x = sum |x_i|^2`` is a positive dyadic
  rational, and

      J_k(b) = |b^H c_k|^2 / E_x      is an EXACT RATIONAL NUMBER.

Two consequences, and they are the point of this module:

1. ``J_{k1}(b1) == J_{k2}(b2)`` decided by ``Fraction`` comparison is a **proof of
   mathematical equality**, not an agreement to 50 or 120 digits.  The R1
   ``refine_candidates`` converted mpmath results to ``float`` and then sorted, so
   two distinct high-precision values that rounded to the same float64 were
   indistinguishable, and two equal float64 values were treated as proof of a tie.
   Neither inference is valid; both disappear here.
2. For ``B <= 8`` the whole window optimum ``J_k^* = max_b J_k(b)`` can be computed
   exactly by enumerating ``4^B`` sequences in ``Fraction`` arithmetic.  That gives
   an exact gold-standard oracle, so ``certify_winner`` can be validated against
   truth rather than against another approximation.

What exactness does and does not buy
------------------------------------
``J_k(b)`` is exact **for the correlation array it is given**.  If that array is
the float64 ``all_c`` produced by ``fast_block_correlations``, the exact value is
the optimum of the *computed* problem, which differs from the optimum of the true
``(x, y)`` problem by the correlation error bounded in
``stage3b_r1.hp_correlation``.  Both are provided:

``exact_window_optimum_from_c``
    exact in the given ``c`` -- used for candidate comparison and for the B<=8
    oracle, where ``c`` is itself computed exactly from ``x`` and ``y``;
``exact_correlations``
    the exact Gaussian-rational correlation of the raw binary64 ``x, y``, so the
    oracle never inherits the float64 correlation error it is meant to detect.

Section 4.3's warning is honoured explicitly: computing one exact rational for an
*approximately* optimal ``b`` does **not** establish the window's optimum.
``exact_window_optimum_from_c`` enumerates every ``b``; ``certify_candidate``
separates "``b`` is feasible and its objective is exactly this" from "``b`` is the
window's maximiser", and reports which of the two it has established.
"""
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from typing import Optional, Sequence

import numpy as np

from ..model import GainModel
from ..segmentation import Segmentation

__all__ = [
    "QPSK_GAUSSIAN",
    "ExactWindowOptimum",
    "certify_candidate",
    "exact_correlations",
    "exact_e_x",
    "exact_objective",
    "exact_window_optimum_from_c",
    "fr",
    "qpsk_index_of_exact",
]

#: The four QPSK points as exact Gaussian integers (real, imag) Fractions.
QPSK_GAUSSIAN: tuple[tuple[Fraction, Fraction], ...] = (
    (Fraction(1), Fraction(0)),
    (Fraction(0), Fraction(1)),
    (Fraction(-1), Fraction(0)),
    (Fraction(0), Fraction(-1)),
)


def fr(v) -> Fraction:
    """Exact ``Fraction`` from a float, int, or numpy scalar.

    ``Fraction(float)`` is bit-exact because binary64 *is* a dyadic rational.  A
    ``Decimal(str(v))`` route would silently truncate to 17 significant digits and
    is therefore forbidden here.
    """
    if isinstance(v, Fraction):
        return v
    if isinstance(v, (int, np.integer)):
        return Fraction(int(v))
    f = float(v)
    if f != f or f in (float("inf"), float("-inf")):
        raise ValueError(f"cannot represent {f!r} as an exact rational")
    return Fraction(f)


def qpsk_index_of_exact(z) -> Optional[int]:
    """Exact alphabet membership as Gaussian-integer equality, or ``None``."""
    try:
        pair = (fr(np.real(z)), fr(np.imag(z)))
    except (ValueError, TypeError):
        return None
    for i, q in enumerate(QPSK_GAUSSIAN):
        if pair == q:
            return i
    return None


def exact_e_x(x: np.ndarray) -> Fraction:
    """``E_x = ||x||^2`` as an exact positive rational."""
    x = np.asarray(x, dtype=np.complex128).ravel()
    if x.size == 0:
        raise ValueError("reference pulse is empty")
    total = Fraction(0)
    for v in x:
        re, im = fr(v.real), fr(v.imag)
        total += re * re + im * im
    if total <= 0:
        raise ValueError("E_x must be strictly positive")
    return total


def exact_correlations(y: np.ndarray, x: np.ndarray, seg: Segmentation,
                       ks: Sequence[int]) -> np.ndarray:
    """Exact Gaussian-rational ``c_{k,r}`` from the raw binary64 ``x`` and ``y``.

    Returns an object array of ``(Fraction, Fraction)`` pairs of shape
    ``(len(ks), B)``.  Cost is ``O(len(ks) * M)`` rational operations -- exact but
    slow, so this is an oracle for small problems, never a production path.
    """
    y = np.asarray(y, dtype=np.complex128).ravel()
    x = np.asarray(x, dtype=np.complex128).ravel()
    if x.size != seg.M:
        raise ValueError("reference length must equal M")
    bounds = seg.boundaries
    xr = [fr(v.real) for v in x]
    xi = [fr(v.imag) for v in x]
    yr = [fr(v.real) for v in y]
    yi = [fr(v.imag) for v in y]
    out = np.empty((len(ks), seg.B), dtype=object)
    for row, k in enumerate(ks):
        k = int(k)
        if not 0 <= k <= len(y) - seg.M:
            raise ValueError(f"illegal window start k={k}")
        for r in range(seg.B):
            lo, hi = bounds[r], bounds[r + 1]
            acc_re = Fraction(0)
            acc_im = Fraction(0)
            for i in range(lo, hi):
                # conj(x_i) * y_{k+i}
                a, b = xr[i], xi[i]
                c, d = yr[k + i], yi[k + i]
                acc_re += a * c + b * d
                acc_im += a * d - b * c
            out[row, r] = (acc_re, acc_im)
    return out


def exact_objective(b: Sequence, c_row: Sequence, e_x: Fraction,
                    gain_model: GainModel) -> Fraction:
    """``J_k(b) = |b^H c_k|^2 / E_x`` (or ``[Re]_+^2 / E_x``) as an exact rational.

    ``c_row`` entries may be ``(Fraction, Fraction)`` pairs or complex floats; both
    are lifted exactly.  ``b`` must be exact QPSK -- anything else raises, because
    an infeasible sequence must never yield an objective that could be mistaken for
    a certified lower bound.
    """
    b = list(b)
    c_row = list(c_row)
    if len(b) != len(c_row):
        raise ValueError(f"length mismatch: b has {len(b)}, c has {len(c_row)}")
    if len(b) == 0:
        raise ValueError("empty block vector")
    if e_x <= 0:
        raise ValueError("E_x must be strictly positive")

    acc_re = Fraction(0)
    acc_im = Fraction(0)
    for br, cr in zip(b, c_row):
        bi = qpsk_index_of_exact(br)
        if bi is None:
            raise ValueError(f"b entry {br!r} is not an exact QPSK alphabet point")
        brx, bry = QPSK_GAUSSIAN[bi]
        if isinstance(cr, tuple):
            crx, cry = fr(cr[0]), fr(cr[1])
        else:
            crx, cry = fr(np.real(cr)), fr(np.imag(cr))
        # conj(b_r) * c_r
        acc_re += brx * crx + bry * cry
        acc_im += brx * cry - bry * crx

    if gain_model is GainModel.COMPLEX:
        num = acc_re * acc_re + acc_im * acc_im
    elif gain_model is GainModel.POSITIVE_REAL:
        num = acc_re if acc_re > 0 else Fraction(0)
        num = num * num
    else:
        raise ValueError(f"unknown gain model {gain_model!r}")
    return num / e_x


@dataclass(frozen=True)
class ExactWindowOptimum:
    """The exact discrete optimum of one window, by total enumeration."""

    j_star: Fraction
    symbols: np.ndarray
    n_tied: int
    tied_symbols: tuple
    n_enumerated: int
    gain_model: GainModel


def exact_window_optimum_from_c(c_row: Sequence, e_x: Fraction,
                                gain_model: GainModel) -> ExactWindowOptimum:
    """``max_{b in Q^B} J_k(b)`` exactly, enumerating all ``4^B`` sequences.

    ``B <= 8`` costs at most 65536 rational evaluations.  Above that the call
    raises rather than silently sampling a subset: a partial enumeration is not an
    exact optimum and must not be labelled as one.
    """
    c_row = list(c_row)
    B = len(c_row)
    if B == 0:
        raise ValueError("empty correlation row")
    if B > 8:
        raise MemoryError(
            f"exact enumeration needs 4^{B} = {4 ** B} sequences; refusing above "
            "B=8. Use an interval bound for larger B and report it as a bound, "
            "not as an exact optimum.")

    # Pre-lift c once; enumeration then costs only rational add/compare.
    cre, cim = [], []
    for cr in c_row:
        if isinstance(cr, tuple):
            cre.append(fr(cr[0])); cim.append(fr(cr[1]))
        else:
            cre.append(fr(np.real(cr))); cim.append(fr(np.imag(cr)))

    positive = gain_model is GainModel.POSITIVE_REAL
    best: Optional[Fraction] = None
    best_idx: Optional[tuple] = None
    tied: list[tuple] = []
    idxs = [0, 1, 2, 3]

    def rec(depth: int, acc_re: Fraction, acc_im: Fraction, chosen: list) -> None:
        nonlocal best, best_idx, tied
        if depth == B:
            if positive:
                num = acc_re if acc_re > 0 else Fraction(0)
                val = num * num
            else:
                val = acc_re * acc_re + acc_im * acc_im
            if best is None or val > best:
                best = val
                best_idx = tuple(chosen)
                tied = [tuple(chosen)]
            elif val == best:
                tied.append(tuple(chosen))
            return
        for q in idxs:
            brx, bry = QPSK_GAUSSIAN[q]
            chosen.append(q)
            # conj(b) * c  accumulated exactly
            rec(depth + 1,
                acc_re + brx * cre[depth] + bry * cim[depth],
                acc_im + brx * cim[depth] - bry * cre[depth],
                chosen)
            chosen.pop()

    rec(0, Fraction(0), Fraction(0), [])
    from ..model import QPSK_ALPHABET
    syms = np.array([QPSK_ALPHABET[i] for i in best_idx], dtype=np.complex128)
    tied_syms = tuple(np.array([QPSK_ALPHABET[i] for i in t], dtype=np.complex128)
                      for t in tied)
    return ExactWindowOptimum(
        j_star=(best if best is not None else Fraction(0)) / e_x,
        symbols=syms, n_tied=len(tied), tied_symbols=tied_syms,
        n_enumerated=4 ** B, gain_model=GainModel(gain_model),
    )


@dataclass(frozen=True)
class CandidateCertification:
    """What has been *proved* about one candidate, kept separate from what is assumed."""

    k: int
    j_exact: Fraction
    j_exact_is_window_optimum: bool
    symbols_are_exact_qpsk: bool
    n_tied_at_this_window: Optional[int]
    evidence: str


def certify_candidate(k: int, symbols: np.ndarray, c_row: Sequence, e_x: Fraction,
                      gain_model: GainModel, *, exhaustive: bool = True
                      ) -> CandidateCertification:
    """Certify a candidate's objective, and say exactly how far the proof reaches.

    Two facts are separated because conflating them is the error section 4.3 warns
    about:

    ``j_exact``
        ``J_k(b)`` for the *given* ``b``, exact.  Always a valid lower bound on the
        window's optimum, and always attainable, because ``b`` is checked for exact
        alphabet membership first.
    ``j_exact_is_window_optimum``
        True only when the whole ``4^B`` set was enumerated and ``b`` attained the
        maximum.  When False, ``j_exact`` is a lower bound and nothing more.
    """
    feasible = all(qpsk_index_of_exact(z) is not None for z in np.asarray(symbols).ravel())
    if not feasible:
        raise ValueError(f"candidate at k={k} is not an exact QPSK sequence; "
                         "no certified objective can be produced")
    j = exact_objective(symbols, c_row, e_x, gain_model)
    is_opt = False
    n_tied = None
    evidence = "objective computed exactly for the supplied feasible sequence"
    if exhaustive and len(list(c_row)) <= 8:
        opt = exact_window_optimum_from_c(c_row, e_x, gain_model)
        is_opt = (opt.j_star == j)
        n_tied = opt.n_tied if is_opt else None
        evidence = ("exhaustive 4^B enumeration confirms this sequence attains the "
                    f"window optimum ({opt.n_enumerated} sequences, "
                    f"{opt.n_tied} tied)" if is_opt else
                    "exhaustive enumeration found a strictly better sequence, so the "
                    "supplied candidate is NOT the window optimum")
    return CandidateCertification(
        k=int(k), j_exact=j, j_exact_is_window_optimum=is_opt,
        symbols_are_exact_qpsk=True, n_tied_at_this_window=n_tied, evidence=evidence)
