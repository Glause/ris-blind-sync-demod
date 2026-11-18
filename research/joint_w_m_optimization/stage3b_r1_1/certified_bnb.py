"""Stage 3B-R1.1, Problem C: the end-to-end certified bound-pruned search.

``certified_bnb_r1_1`` is a **new entry point**.  ``stage3b.certified.certified_bnb``
and ``multihypothesis.bound_driven_full_prune`` are left byte-for-byte untouched so
that the Stage 3A and Stage 3B published numbers keep referring to the code that
produced them.

The ten steps of roadmap section 5.2, and where each is enforced
----------------------------------------------------------------
1. full-window correlation            ``fast_block_correlations`` over all ``L``
2. R1 correlation error bound         ``hp_correlation.correlation_error_bound_v2``
3. outward upper envelope             :func:`_upper_envelope`
4. legal QPSK phase sweep             ``phase_sweep`` + **exact** alphabet check
5. inward incumbent envelope          :func:`_incumbent_lower` (fsum-based, Problem A)
6. safe pruning of remaining windows  strict ``max_remaining U_upper < J_lower``
7. solved-candidate interval manager  ``solved`` list of :class:`SolvedCandidate`
8. high-precision / exact refinement  :func:`_refine_exact`
9. final optimality certification     :func:`_certify`
10. tie-breaking                      smallest ``k``, exact-rational equality

Two properties the earlier versions did not have
------------------------------------------------
**The incumbent that prunes is the candidate that is returned.**  A single
``best`` record holds the window, its symbols, its exact rational objective and its
lower envelope; the pruning test reads ``best.j_lower`` and the returned answer is
``best.k``.  There is no second variable that could drift.

**Exactness where it is available.**  Because binary64 values are dyadic rationals
and QPSK symbols are Gaussian integers, ``J_k(b)`` is an exact rational (Problem B).
So the winner's objective is *exact*, not approximate.  For ``B <= 8`` the whole
window optimum ``J_k^*`` is obtained by exact enumeration, which collapses
``[J^L, J^U]`` to a point and makes the final verdict a proof.  For ``B > 8`` an
additional **exact tightness certificate** is available: if every non-zero
``conj(b_r) c_{k,r}`` shares a common argument -- a purely rational test, no square
roots -- then the triangle bound is attained and ``J_k^* = J_k(b)`` exactly.  Only
when neither applies does the search have to fall back on the loose ``U_upper`` and,
if that overlaps a rival, report ``UNRESOLVED``.

Section 7 (degenerate numerics) is enforced at the top: non-finite input, an
unsupported dtype, a dimension mismatch, an empty window set or a non-positive
``E_x`` raise :class:`CertificationError` rather than returning a result labelled
``certified``.
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from fractions import Fraction
from typing import Optional, Sequence

import numpy as np

from ..fast_scan import fast_block_correlations
from ..model import GainModel, num_legal_windows, pulse_energy
from ..phase_sweep import exact_phase_sweep, max_positive_real
from ..segmentation import Segmentation
from ..stage3b.certified import certified_e_x
from ..stage3b_r1.hp_correlation import correlation_error_bound_v2, gamma
from .exact_rational import (
    QPSK_GAUSSIAN, exact_objective, exact_window_optimum_from_c, fr,
    qpsk_index_of_exact,
)
from .interval_sum import (
    IntervalError, RealInterval, signed_sum_interval_fsum,
)

__all__ = [
    "CertificationError",
    "CertifiedResult",
    "PruneDecision",
    "SolvedCandidate",
    "certified_bnb_r1_1",
]

#: Above this block count the exact ``4^B`` enumeration is refused, so window
#: optima rest on the tightness certificate or on ``U_upper`` instead.
EXACT_ENUMERATION_MAX_B = 8

CERTIFIED_UNIQUE = "CERTIFIED_UNIQUE"
CERTIFIED_TIED_MIN_K = "CERTIFIED_TIED_MIN_K"
UNRESOLVED = "UNRESOLVED"
UNCERTIFIABLE = "UNCERTIFIABLE"


class CertificationError(ValueError):
    """Raised when the inputs make a certified statement impossible (section 7)."""


@dataclass(frozen=True)
class PruneDecision:
    """One auditable step: what was compared, and the margin that decided it."""

    position: int
    k: int
    action: str                    # "solved" | "stop"
    u_upper: float
    j_lower_at_decision: Optional[float]
    margin: Optional[float]        # j_lower - u_upper; positive => prune was strict
    exact_solved: Optional[float]


@dataclass(frozen=True)
class SolvedCandidate:
    """A window that was solved exactly, with everything known about it."""

    k: int
    symbols: np.ndarray
    gain: complex
    gain_gauged: complex
    j_lower: float                 # certified lower bound on J_k^*
    j_upper: float                 # certified upper bound on J_k^*
    j_exact: Optional[Fraction]    # exact J_k(b) for the returned b, if computable
    j_exact_is_optimum: bool       # proved J_k^* == j_exact
    optimum_evidence: str          # "enumerated_4^B" | "tightness_certificate" | "upper_bound_only"
    n_tied_at_window: Optional[int]
    u_upper: float


@dataclass(frozen=True)
class CertifiedResult:
    """The complete certification record required by roadmap section 5.5."""

    k: int
    symbols: np.ndarray
    gain: complex
    gain_gauged: complex
    explained: float
    residual: float
    profile_likelihood: float
    y_norm2: float
    e_x: float
    gain_model: GainModel
    status: str
    status_reason: str
    n_windows_scored: int
    n_windows_exact_solved: int
    n_windows_pruned: int
    exact_solve_fraction: float
    pruning_ratio: float
    tied_ks: tuple
    candidates: tuple
    decisions: tuple
    max_u_upper: float
    terminal_margin: Optional[float]
    n_refinements: int
    refinement_kinds: tuple
    timings_s: dict
    elapsed_s: float
    safety_level: str


# ----------------------------------------------------------------------
# Input validation (section 7)
# ----------------------------------------------------------------------
def _validate(y, x, seg, gain_model):
    if not isinstance(seg, Segmentation):
        raise CertificationError("seg must be a Segmentation")
    y = np.asarray(y)
    x = np.asarray(x)
    # Only binary64 is accepted.  The whole error model -- gamma_n, eps = 2^-53,
    # one-ulp outward rounding -- is derived for IEEE-754 binary64.  Accepting
    # complex64 (binary32) would apply a bound derived for a 53-bit significand to
    # a 24-bit one, i.e. an error model that is simply false for that data.  float64
    # is fine because promoting it to complex128 is exact.
    allowed = (np.complex128, np.float64)
    if y.dtype not in allowed:
        raise CertificationError(
            f"unsupported dtype {y.dtype} for y: the error model is derived for "
            "IEEE-754 binary64 only, and a bound proved for a 53-bit significand "
            "does not hold for binary32 or extended formats")
    if x.dtype not in allowed:
        raise CertificationError(
            f"unsupported dtype {x.dtype} for x: binary64 only (see above)")
    y = np.ascontiguousarray(y, dtype=np.complex128).ravel()
    x = np.ascontiguousarray(x, dtype=np.complex128).ravel()
    if y.size == 0 or x.size == 0:
        raise CertificationError("empty input array")
    if x.size != seg.M:
        raise CertificationError(f"reference length {x.size} != M={seg.M}")
    if not np.all(np.isfinite(y.view(np.float64))):
        raise CertificationError("y contains NaN or Inf; no certified bound exists")
    if not np.all(np.isfinite(x.view(np.float64))):
        raise CertificationError("x contains NaN or Inf; no certified bound exists")
    if y.size < seg.M:
        raise CertificationError(f"N={y.size} < M={seg.M}: no legal window exists")
    if GainModel(gain_model) not in (GainModel.COMPLEX, GainModel.POSITIVE_REAL):
        raise CertificationError(f"unknown gain model {gain_model!r}")
    return y, x


# ----------------------------------------------------------------------
# Envelopes
# ----------------------------------------------------------------------
def _upper_envelope(all_c: np.ndarray, err: np.ndarray,
                    e_x_iv: RealInterval) -> np.ndarray:
    """``U_upper[k] >= U_1(k)`` for the exact correlations, rounded outward.

    This is the **hot path**: it runs for all ``L`` windows, so it is vectorised.
    The accumulation error is bounded by ``gamma_{B-1} * sum_r |term_r|`` -- the
    *sum of magnitudes*, which is the form that stays valid under cancellation
    (Problem A).  Every term here is non-negative (they are moduli), so
    ``sum |term| == sum term`` and the bound is both rigorous and cheap.

    An earlier revision looped over windows calling the exact ``fsum`` interval per
    row.  That was also rigorous, but it cost ~45 ms at ``L = 2881`` and made the
    certified search *slower than the reference it was supposed to accelerate*
    (measured: 47 ms vs 80 ms at production size, versus 2.6 ms for the vectorised
    Stage 3B bound).  Rigour does not require a Python loop; it requires the right
    error term.  The exact ``fsum`` interval is still used on the cold path
    (:func:`_incumbent_lower`), which runs once per *solved* window.
    """
    abs_c = np.abs(all_c)
    lo = np.maximum(abs_c - err - np.spacing(abs_c), 0.0)
    hi = abs_c + err + np.spacing(abs_c)
    B = all_c.shape[1]
    gB = gamma(max(B - 1, 0))

    # numpy sums pairwise, whose error is below gamma_{B-1}; inflating by the
    # sum of magnitudes therefore over-covers it, which is the safe direction.
    s_hi = hi.sum(axis=1) * (1.0 + gB)
    s_hi = np.nextafter(s_hi, np.inf)
    s_lo = lo.sum(axis=1) * (1.0 - gB)
    s_lo = np.nextafter(s_lo, -np.inf)

    if e_x_iv.lo <= 0.0:
        raise CertificationError("E_x interval touches zero; cannot divide safely")
    sq_hi = np.nextafter(s_hi ** 2, np.inf)
    out = np.nextafter(sq_hi / e_x_iv.lo, np.inf)
    if not np.all(np.isfinite(out)):
        raise CertificationError(
            "upper envelope overflowed to infinity; no certified bound exists for "
            "this record (see roadmap section 7)")
    # s_lo is computed for the audit record; the prune test only needs the top.
    _upper_envelope.last_lower = np.nextafter(s_lo ** 2 / e_x_iv.hi, -np.inf)
    return out


def _incumbent_lower(c_row: np.ndarray, symbols: np.ndarray, err_row: np.ndarray,
                     e_x_iv: RealInterval, gain_model: GainModel) -> Optional[float]:
    """Inward envelope of ``J_k(b)`` for a **verified feasible** ``b``.

    Every signed sum uses the fsum interval, so cancellation between the real (or
    imaginary) parts cannot push the lower endpoint above the truth -- the defect
    fixed by Problem A.  Returns ``None`` if ``b`` is not exactly QPSK, which makes
    it impossible to obtain an optimistic bound from an infeasible sequence.
    """
    b = np.asarray(symbols, dtype=np.complex128).ravel()
    c = np.asarray(c_row, dtype=np.complex128).ravel()
    if b.size != c.size or b.size == 0:
        return None
    if any(qpsk_index_of_exact(z) is None for z in b):
        return None

    terms = np.conj(b) * c
    e = np.asarray(err_row, dtype=np.float64).ravel()
    # |conj(b_r) c_r| = |c_r| because |b_r| = 1, so the correlation error bound
    # transfers directly to each product.
    re_lo = terms.real - e - np.spacing(np.abs(terms.real))
    re_hi = terms.real + e + np.spacing(np.abs(terms.real))
    re_iv = signed_sum_interval_fsum(re_lo, re_hi)

    if gain_model is GainModel.POSITIVE_REAL:
        # [Re]_+ : clamp the interval at zero, keeping it inward for the lower end.
        lo = max(0.0, re_iv.lo)
        val = RealInterval(lo, max(0.0, re_iv.hi)).sqr().div(e_x_iv)
        return math.nextafter(val.lo, -math.inf)

    im_lo = terms.imag - e - np.spacing(np.abs(terms.imag))
    im_hi = terms.imag + e + np.spacing(np.abs(terms.imag))
    im_iv = signed_sum_interval_fsum(im_lo, im_hi)
    # Inward modulus: the closest the box [re]x[im] gets to the origin.
    r_in = 0.0 if re_iv.lo <= 0.0 <= re_iv.hi else min(abs(re_iv.lo), abs(re_iv.hi))
    i_in = 0.0 if im_iv.lo <= 0.0 <= im_iv.hi else min(abs(im_iv.lo), abs(im_iv.hi))
    mod_lo = math.nextafter(math.hypot(r_in, i_in), -math.inf)
    val = RealInterval(max(0.0, mod_lo), max(0.0, mod_lo)).sqr().div(e_x_iv)
    return math.nextafter(val.lo, -math.inf)


def _tightness_certificate(c_row: np.ndarray, symbols: np.ndarray) -> bool:
    """Exact rational test: does the triangle bound attain equality here?

    ``U_1 = (sum_r |c_r|)^2 / E_x`` equals ``J_k(b) = |b^H c_k|^2 / E_x`` iff every
    non-zero ``conj(b_r) c_{k,r}`` points in the same direction.  Pairwise that is a
    purely rational condition on the components -- for ``p = conj(b_r)c_r`` and
    ``q = conj(b_s)c_s``,

        same direction  <=>  Im(p * conj(q)) == 0  and  Re(p * conj(q)) > 0,

    both exact over the Fractions, with **no square roots and no tolerance**.  When
    it holds, ``J_k^* = J_k(b)`` is proved, not estimated, and the candidate's
    interval collapses to a point.
    """
    b = np.asarray(symbols, dtype=np.complex128).ravel()
    c = np.asarray(c_row, dtype=np.complex128).ravel()
    prods = []
    for br, cr in zip(b, c):
        bi = qpsk_index_of_exact(br)
        if bi is None:
            return False
        bx, by = QPSK_GAUSSIAN[bi]
        cx, cy = fr(cr.real), fr(cr.imag)
        px = bx * cx + by * cy          # conj(b) * c
        py = bx * cy - by * cx
        if px != 0 or py != 0:
            prods.append((px, py))
    if len(prods) <= 1:
        return True
    p0x, p0y = prods[0]
    for px, py in prods[1:]:
        # Im(p0 * conj(p)) = p0x*(-py) + p0y*px  must vanish
        if -p0x * py + p0y * px != 0:
            return False
        # Re(p0 * conj(p)) = p0x*px + p0y*py must be positive
        if p0x * px + p0y * py <= 0:
            return False
    return True


# ----------------------------------------------------------------------
# The search
# ----------------------------------------------------------------------
def certified_bnb_r1_1(y, x, seg: Segmentation, gain_model, *, sigma: float = 1.0,
                       allow_exact_enumeration: bool = True,
                       max_exact_B: int = EXACT_ENUMERATION_MAX_B) -> CertifiedResult:
    """Bound-pruned exact profile-ML search with a full certification record."""
    t0 = time.perf_counter()
    gain_model = GainModel(gain_model)
    y, x = _validate(y, x, seg, gain_model)
    L = num_legal_windows(y.size, seg.M)
    y_norm2 = float(np.vdot(y, y).real)

    # ---- 1. correlations for EVERY legal window (never avoided) ----
    t = time.perf_counter()
    all_c = fast_block_correlations(y, x, seg)
    t_corr = time.perf_counter() - t

    e_x = float(pulse_energy(x))
    if not math.isfinite(e_x) or e_x <= 0.0:
        raise CertificationError(f"E_x = {e_x!r} is not strictly positive and finite")
    e_x_iv_raw = certified_e_x(x)
    if e_x_iv_raw.lo <= 0.0:
        raise CertificationError("E_x interval touches zero; cannot divide safely")
    e_x_iv = RealInterval(e_x_iv_raw.lo, e_x_iv_raw.hi)

    # ---- 2/3. R1 correlation error bound and outward envelope ----
    t = time.perf_counter()
    err = correlation_error_bound_v2(y, x, seg)
    upper = _upper_envelope(all_c, err, e_x_iv)
    t_bound = time.perf_counter() - t
    if not np.all(np.isfinite(upper)):
        raise CertificationError("upper envelope overflowed; no certified bound exists")

    # ---- 4. descending order, ties by smallest k ----
    t = time.perf_counter()
    order = np.argsort(-upper, kind="stable")
    t_sort = time.perf_counter() - t

    # ---- 5-8. solve, certify, prune ----
    t_solve = 0.0
    t_refine = 0.0
    solved: list[SolvedCandidate] = []
    decisions: list[PruneDecision] = []
    best: Optional[SolvedCandidate] = None
    n_refine = 0
    refine_kinds: list[str] = []
    terminal_margin: Optional[float] = None

    for pos, kk in enumerate(order):
        k = int(kk)
        remaining_max = float(upper[k])      # descending, so this is max over R
        j_lower = best.j_lower if best is not None else -math.inf
        if best is not None and remaining_max < j_lower:      # STRICT
            terminal_margin = j_lower - remaining_max
            decisions.append(PruneDecision(pos, k, "stop", remaining_max,
                                           j_lower, terminal_margin, None))
            break

        t = time.perf_counter()
        row = all_c[k]
        if gain_model is GainModel.COMPLEX:
            sw = exact_phase_sweep(row)
            symbols, explained_f = sw.symbols, float(sw.value ** 2 / e_x)
            inner = complex(np.vdot(symbols, row))
            gain = inner / e_x
            gain_gauged = gain * complex(symbols[0])
        else:
            pr = max_positive_real(row)
            symbols, explained_f = pr.symbols, float(pr.value ** 2 / e_x)
            inner = complex(np.vdot(symbols, row))
            gain = complex(max(inner.real, 0.0) / e_x)
            gain_gauged = gain
        t_solve += time.perf_counter() - t

        if any(qpsk_index_of_exact(z) is None for z in symbols):
            raise CertificationError(
                f"window {k}: the phase sweep returned a non-QPSK symbol; refusing "
                "to continue rather than certifying an infeasible incumbent")

        t = time.perf_counter()
        j_low = _incumbent_lower(row, symbols, err[k], e_x_iv, gain_model)
        if j_low is None:
            raise CertificationError(f"window {k}: no certified lower bound")

        # Exact rational objective of the returned sequence.
        j_exact: Optional[Fraction] = None
        is_opt = False
        evidence = "upper_bound_only"
        n_tied = None
        try:
            j_exact = exact_objective(symbols, row, fr(e_x), gain_model)
        except (ValueError, OverflowError):
            j_exact = None

        if j_exact is not None:
            if allow_exact_enumeration and seg.B <= max_exact_B:
                opt = exact_window_optimum_from_c(row, fr(e_x), gain_model)
                if opt.j_star == j_exact:
                    is_opt, evidence, n_tied = True, "enumerated_4^B", opt.n_tied
                    n_refine += 1
                    refine_kinds.append("exact_enumeration")
                else:
                    # The sweep's sequence is provably not this window's optimum.
                    # Use the enumerated optimum, which IS exact and attainable.
                    j_exact = opt.j_star
                    symbols = opt.symbols
                    inner = complex(np.vdot(symbols, row))
                    if gain_model is GainModel.COMPLEX:
                        gain = inner / e_x
                        gain_gauged = gain * complex(symbols[0])
                    else:
                        gain = complex(max(inner.real, 0.0) / e_x)
                        gain_gauged = gain
                    is_opt, evidence, n_tied = True, "enumerated_4^B", opt.n_tied
                    n_refine += 1
                    refine_kinds.append("exact_enumeration_corrected")
            elif _tightness_certificate(row, symbols):
                is_opt, evidence = True, "tightness_certificate"
                n_refine += 1
                refine_kinds.append("tightness_certificate")
        t_refine += time.perf_counter() - t

        if is_opt and j_exact is not None:
            j_up = float(j_exact)
            j_low = min(j_low, j_up)          # keep the envelope honest
        else:
            j_up = remaining_max

        cand = SolvedCandidate(
            k=k, symbols=np.asarray(symbols, dtype=np.complex128).copy(),
            gain=complex(gain), gain_gauged=complex(gain_gauged),
            j_lower=float(j_low), j_upper=float(j_up),
            j_exact=j_exact, j_exact_is_optimum=is_opt, optimum_evidence=evidence,
            n_tied_at_window=n_tied, u_upper=remaining_max)
        solved.append(cand)
        decisions.append(PruneDecision(pos, k, "solved", remaining_max, j_lower,
                                       None, explained_f))

        # ---- the incumbent IS the returned candidate: one variable, smallest k ----
        if best is None or cand.j_lower > best.j_lower or (
                cand.j_lower == best.j_lower and cand.k < best.k):
            best = cand

    if best is None:
        raise CertificationError("no window was solved; the search never started")

    # ---- 9/10. final certification ----
    t = time.perf_counter()
    status, reason, tied_ks = _certify(best, solved, seg, all_c, e_x, gain_model)
    t_certify = time.perf_counter() - t

    explained = float(best.j_exact) if best.j_exact is not None else best.j_lower
    return CertifiedResult(
        k=int(best.k), symbols=best.symbols, gain=complex(best.gain),
        gain_gauged=complex(best.gain_gauged),
        explained=explained, residual=float(y_norm2 - explained),
        profile_likelihood=float(-(y_norm2 - explained)),
        y_norm2=y_norm2, e_x=e_x, gain_model=gain_model,
        status=status, status_reason=reason,
        n_windows_scored=int(L),
        n_windows_exact_solved=len(solved),
        n_windows_pruned=int(L - len(solved)),
        exact_solve_fraction=len(solved) / max(1, L),
        pruning_ratio=1.0 - len(solved) / max(1, L),
        tied_ks=tied_ks, candidates=tuple(solved), decisions=tuple(decisions),
        max_u_upper=float(upper.max()), terminal_margin=terminal_margin,
        n_refinements=n_refine, refinement_kinds=tuple(refine_kinds),
        timings_s={"correlation_s": t_corr, "bound_s": t_bound, "sort_s": t_sort,
                   "exact_solve_s": t_solve, "refine_s": t_refine,
                   "certify_s": t_certify,
                   "total_s": time.perf_counter() - t0},
        elapsed_s=time.perf_counter() - t0,
        safety_level=("certified_exact" if status in (CERTIFIED_UNIQUE, CERTIFIED_TIED_MIN_K)
                      else "not_certified"),
    )


def _certify(best: SolvedCandidate, solved: Sequence[SolvedCandidate],
             seg: Segmentation, all_c: np.ndarray, e_x: float,
             gain_model: GainModel) -> tuple[str, str, tuple]:
    """Decide UNIQUE / TIED_MIN_K / UNRESOLVED, with exact evidence where possible.

    Every solved window has an exact rational ``j_exact``.  When that value is also
    proved to be the window optimum (enumeration or tightness certificate) the
    comparison between candidates is a comparison of **exact rationals**, so
    equality is a proof of a mathematical tie and inequality is a proof of strict
    dominance -- no precision ladder, no tolerance, no float64 centre values.
    """
    others = [c for c in solved if c is not best]

    exact_best = best.j_exact is not None and best.j_exact_is_optimum
    rivals_exact = [c for c in others if c.j_exact is not None and c.j_exact_is_optimum]
    rivals_inexact = [c for c in others if not (c.j_exact is not None and c.j_exact_is_optimum)]

    if exact_best and len(rivals_exact) == len(others):
        # Fully exact regime: every solved window's optimum is known exactly.
        tied = sorted([best.k] + [c.k for c in others if c.j_exact == best.j_exact])
        strictly_worse = all(c.j_exact < best.j_exact for c in others if c.k not in tied)
        if not strictly_worse:
            return (UNRESOLVED,
                    "exact comparison found a solved window whose optimum exceeds the "
                    "selected candidate; the incumbent tracking is inconsistent", ())
        # Unsolved windows were pruned by best.j_lower <= J*_best, strictly.
        if len(tied) == 1:
            margin = min((float(best.j_exact - c.j_exact) for c in others), default=None)
            return (CERTIFIED_UNIQUE,
                    f"all {len(solved)} solved window optima are exact rationals and "
                    f"the winner exceeds each of them; margin={margin!r}", (best.k,))
        return (CERTIFIED_TIED_MIN_K,
                f"{len(tied)} windows have exactly equal rational optima; the "
                f"smallest k is returned per the documented tie-break", tuple(tied))

    # Mixed regime: fall back on certified float envelopes.
    ambiguous = [c for c in others if c.j_upper >= best.j_lower]
    if not ambiguous:
        margin = min((best.j_lower - c.j_upper for c in others), default=None)
        return (CERTIFIED_UNIQUE,
                f"winner's certified lower bound exceeds every rival's certified "
                f"upper bound; margin={margin!r}", (best.k,))

    n_inexact = len(rivals_inexact)
    return (UNRESOLVED,
            f"{len(ambiguous)} rival(s) have certified intervals overlapping the "
            f"winner's lower bound and {n_inexact} solved window(s) have no exact "
            f"optimum (B={seg.B} exceeds the exact-enumeration limit "
            f"{EXACT_ENUMERATION_MAX_B} and the tightness certificate did not "
            "apply); no exact separation proof is available, so optimality is NOT "
            "certified", ())
