"""Stage 3B-R1.2: end-to-end certified bound-pruned exact profile-ML search.

What changed relative to R1.1, and why it matters
-------------------------------------------------
R1.1 certified the wrong problem.  Its exact rational arithmetic was applied to the
**float64** block correlations and to ``float(pulse_energy(x))``, so what it proved
exactly was

    J~_k(b) = |b^H c~_k|^2 / E~_x

while the paper's claim is about ``J_k(b)`` built from the exact ``c_k`` and ``E_x``
of the received data.  Measured on a real record, ``J~ - J`` is 2.8e-17 to 1.7e-16
relative and ``E~_x`` differs from the exact ``E_x`` by 1.8e-17 relative: small, but
it is exactly the magnitude at which pruning decisions are made, and a proof about
``J~`` is not a proof about ``J``.

R1.2 closes the chain from the raw input to the returned ``(k, b)``:

1. **``E_x`` is exact.**  ``exact_e_x(x)`` accumulates ``fr(Re)^2 + fr(Im)^2`` in
   ``Fraction``.  Its float interval is obtained by rounding that exact rational
   *down* and *up*, not by inflating a float with ``gamma`` -- so the interval is
   exact by construction and only two ulps wide.
2. **Upper bounds for all ``L`` windows** come from the float64 correlations plus
   ``correlation_error_bound_r12``, which is derived against the sequential
   ``np.correlate`` path actually executed and covers the rounding of the bound's
   own accumulation.  Windows where the bound is not valid (subnormal / overflow)
   are refused, not silently skipped.
3. **Every solved window is re-lifted to exact arithmetic.**  Its correlations are
   recomputed from the raw binary64 ``x, y`` in ``Fraction``
   (:func:`exact_correlation_row`), and the inner QPSK problem is solved *exactly*:
   positive-real by an ``O(B)`` rational closed form valid for any ``B``; complex by
   ``4^B`` enumeration for ``B <= 8``, or by the exact rational tightness
   certificate when the triangle bound is attained.
4. **The incumbent is an exact rational ``J*``** of a window whose inner optimum is
   proved, so pruning compares a certified outward float bound against an exact
   rational rounded *downward*.  Strict ``<`` throughout.
5. **The final verdict compares exact rationals**, so ``CERTIFIED_TIED_MIN_K`` means
   the objectives are provably equal, not that two floats matched.

When certification is impossible
---------------------------------
With :mod:`stage3b_r1_2.exact_phase_sweep` the inner optimum of a complex-gain window
is an exact rational for **any** ``B``: substituting ``t = tan(phi)`` turns every event
location and every candidate objective into a rational, so no irrational extension is
involved.  The earlier draft of this module recorded the opposite as a fundamental
limitation; that claim was wrong and the disproof is the sweep module, validated
against ``4^B`` enumeration on 118 small cases with zero mismatches.

``UNRESOLVED`` is therefore reachable in exactly two situations, and both are explicit
rather than silent:

* the caller passed ``allow_exact_sweep=False``, trading the sweep's ``O(B^2)`` cost
  per solved window for a possibly inconclusive verdict.  At ``B = 320`` that cost is
  measured at 1.5 s per window, so the trade is real for low-SNR samplewise runs where
  hundreds of windows are solved;
* incumbent tracking is inconsistent -- some solved window's exact objective exceeds
  the selected candidate's.  That is a bug guard; if it ever fires, the search reports
  it instead of returning a winner it has not proved.

A window that cannot be certified can still be *pruned* soundly, because pruning needs
only an upper bound.  The asymmetry worth remembering is the other one: an uncertified
window can never become a certified **winner**, so ``UNRESOLVED`` is about the leader,
not about the pruned majority.
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass
from fractions import Fraction
from typing import Optional, Sequence

import numpy as np

from ..fast_scan import fast_block_correlations
from ..model import GainModel, num_legal_windows
from ..phase_sweep import exact_phase_sweep, max_positive_real
from ..segmentation import Segmentation
from . import interval_sum as _iv
from .correlation_bounds import correlation_error_bound_r12, sum_of_moduli_upper
from .exact_phase_sweep import exact_complex_window_optimum_sweep
from .exact_rational import (
    EXACT_COMPLEX_ENUMERATION_MAX_B,
    InnerOptimumNotCertified,
    exact_complex_window_optimum,
    exact_correlation_row,
    exact_e_x,
    exact_gain,
    exact_objective,
    exact_positive_real_window_optimum,
    exact_tightness_certificate,
    fr,
    qpsk_index_of_exact,
)

__all__ = [
    "CERTIFIED_TIED_MIN_K",
    "CERTIFIED_UNIQUE",
    "CertificationError",
    "PruneStep",
    "R12Result",
    "SolvedWindow",
    "UNRESOLVED",
    "certified_bnb_r1_2",
    "certified_norm2",
    "float_down",
    "float_up",
]

#: Terminal statuses.  Only these two may be described as an optimality proof.
CERTIFIED_UNIQUE = "CERTIFIED_UNIQUE"
CERTIFIED_TIED_MIN_K = "CERTIFIED_TIED_MIN_K"
#: Evidence is insufficient to prove global optimality.  Never silently downgraded to
#: a float64 choice that is then labelled certified.
UNRESOLVED = "UNRESOLVED"

# There is deliberately no UNCERTIFIABLE status.  R1.1 defined one, exported it, and
# never returned it -- a status constant that no code path can produce is worse than
# no constant, because a reader reasonably assumes some input reaches it.  Inputs that
# violate the error model (NaN/Inf, a non-binary64 dtype, N < M, an empty record, an
# exact value that does not fit in binary64) raise CertificationError instead, which
# task book section 7 permits as the alternative to a status.  Three outcomes is a
# contract a caller can actually check exhaustively.


class CertificationError(ValueError):
    """Input violates an assumption the certification rests on (section 7)."""


def float_down(q: Fraction) -> float:
    """Largest float64 ``<= q``.  Used for the incumbent, so pruning stays safe.

    Delegates to :func:`stage3b_r1_2.interval_sum.float_down`, where the platform
    guarantee it rests on (``float(Fraction)`` being correctly rounded) is stated and
    verified rather than assumed, and translates the failure mode into this module's
    exception.

    Refuses to overflow (section 7).  ``float(Fraction)`` raises a bare
    ``OverflowError`` whose message ("integer division result too large for a float")
    says nothing about what failed; an exact ``E_x`` of ``1e616`` -- reachable from a
    record containing ``1e308`` -- used to surface that way.  Returning ``inf`` instead
    would be worse: ``inf`` compares predictably but *wrongly* here, since an infinite
    incumbent lower bound would prune nothing while an infinite upper bound prunes
    everything.
    """
    try:
        return _iv.float_down(q)
    except _iv.IntervalError as exc:
        raise CertificationError(
            f"the exact value {q} cannot be rounded into binary64: {exc}") from None


def float_up(q: Fraction) -> float:
    """Smallest float64 ``>= q``.  Used for upper bounds.  See :func:`float_down`."""
    try:
        return _iv.float_up(q)
    except _iv.IntervalError as exc:
        raise CertificationError(
            f"the exact value {q} cannot be rounded into binary64: {exc}") from None


@dataclass(frozen=True)
class PruneStep:
    """One auditable decision: what was compared and by how much it was decided."""

    position: int
    k: int
    action: str                 # "solved" | "stop"
    u_upper: float
    incumbent_lower: Optional[float]
    margin: Optional[float]     # incumbent_lower - u_upper at a "stop"; > 0 required
    exact_j_star: Optional[str] # the Fraction as a string, losslessly


@dataclass(frozen=True)
class SolvedWindow:
    """A window solved exactly, with the *provenance* of its optimality."""

    k: int
    symbols: np.ndarray
    gain: complex
    gain_gauged: complex
    #: The same two gains as exact Gaussian rationals, computed from the exact
    #: correlation row rather than from the float64 one.  Kept alongside the floats
    #: so a reader can tell which of the two a downstream number was built from.
    gain_exact: complex
    gain_gauged_exact: complex
    j_star_exact: Optional[Fraction]   # exact J*_k, or None if not certified
    j_feasible_exact: Fraction         # exact J_k(b) for the b actually found
    inner_optimum_certified: bool
    inner_method: str     # closed_form | enumerated_4^B | tightness | exact_rational_phase_sweep | feasible_only
    n_tied_sequences: Optional[int]
    u_upper: float


@dataclass(frozen=True)
class R12Result:
    """Complete certification record (roadmap section 5.5)."""

    k: int
    symbols: np.ndarray
    gain: complex
    gain_gauged: complex
    explained: float
    explained_exact: Optional[str]
    residual: float
    profile_likelihood: float
    y_norm2: float
    #: Certified absolute bound on ``y_norm2``: the exact ``||y||^2`` lies in
    #: ``[y_norm2 - err, y_norm2 + err]``.  ``residual`` and ``profile_likelihood``
    #: inherit exactly this uncertainty plus one ulp of their own subtraction, since
    #: the ``explained`` term subtracted from it is an exact rational.
    y_norm2_abs_err: float
    e_x_exact: str
    e_x_float: float
    gain_model: GainModel
    status: str
    status_reason: str
    n_windows_scored: int
    n_windows_exact_solved: int
    n_windows_pruned: int
    n_inner_uncertified: int
    n_bound_invalid: int
    n_bound_nonfinite: int
    exact_solve_fraction: float
    pruning_ratio: float
    tied_ks: tuple
    solved_windows: tuple
    prune_steps: tuple
    max_u_upper: float
    terminal_margin: Optional[float]
    timings_s: dict
    elapsed_s: float
    safety_level: str


def _validate(y, x, seg, gain_model):
    """Section 7: reject anything the error model does not cover."""
    if not isinstance(seg, Segmentation):
        raise CertificationError("seg must be a Segmentation")
    y = np.asarray(y)
    x = np.asarray(x)
    allowed = (np.complex128, np.float64)
    if y.dtype not in allowed:
        raise CertificationError(
            f"unsupported dtype {y.dtype} for y: every bound here is derived for "
            "IEEE-754 binary64; a bound proved for a 53-bit significand is simply "
            "false for binary32 or extended formats")
    if x.dtype not in allowed:
        raise CertificationError(f"unsupported dtype {x.dtype} for x: binary64 only")
    y = np.ascontiguousarray(y, dtype=np.complex128).ravel()
    x = np.ascontiguousarray(x, dtype=np.complex128).ravel()
    if y.size == 0:
        raise CertificationError("empty record y")
    if x.size == 0:
        raise CertificationError("empty reference x")
    if x.size != seg.M:
        raise CertificationError(f"reference length {x.size} != M={seg.M}")
    if not np.all(np.isfinite(y.view(np.float64))):
        raise CertificationError("y contains NaN or Inf; no certified bound exists")
    if not np.all(np.isfinite(x.view(np.float64))):
        raise CertificationError("x contains NaN or Inf; no certified bound exists")
    if y.size < seg.M:
        raise CertificationError(f"N={y.size} < M={seg.M}: no legal window exists")
    gm = GainModel(gain_model)
    if gm not in (GainModel.COMPLEX, GainModel.POSITIVE_REAL):
        raise CertificationError(f"unknown gain model {gain_model!r}")
    return y, x, gm


def certified_bnb_r1_2(y, x, seg: Segmentation, gain_model, *,
                       allow_exact_enumeration: bool = True,
                       max_exact_B: int = EXACT_COMPLEX_ENUMERATION_MAX_B,
                       allow_exact_sweep: bool = True,
                       ) -> R12Result:
    """Bound-pruned exact search certified against the **original** binary64 input.

    Inner optimisation, in the order tried for a complex gain:

    1. ``4^B`` exact enumeration when ``B <= max_exact_B``.  Not because the sweep
       cannot handle small ``B`` -- it can -- but because enumeration is a
       *structurally independent* oracle (it shares no event logic, no branch
       selection and no candidate formula with the sweep), so agreement between the
       two on every small case is real evidence about the sweep.
    2. the exact rational tightness certificate, ``O(B)``.  Cheap, and when the
       triangle bound is attained it settles ``J* = J(b)`` with no sweep at all.
    3. the exact rational phase sweep, ``O(B^2)``
       (:mod:`stage3b_r1_2.exact_phase_sweep`).  Always decisive.

    ``allow_exact_sweep=False`` stops after step 2 and leaves large-``B`` complex
    windows uncertified, which makes the search return ``UNRESOLVED`` instead of
    paying ``O(B^2)`` rational arithmetic per solved window.  That is a speed/certainty
    trade the caller may make explicitly; it is never made silently, and the status
    string says which route was refused.

    There is deliberately no ``sigma`` parameter.  R1.1 accepted one and never used
    it, so its result record could not be tied to any noise model; an unused
    parameter that looks like a modelling input is worse than no parameter, because
    a reader reasonably assumes it took effect.  The objective ``J_k(b)`` is scale
    invariant in ``sigma`` -- the ML gain absorbs it -- so the search genuinely does
    not need it.
    """
    t0 = time.perf_counter()
    y, x, gm = _validate(y, x, seg, gain_model)
    L = num_legal_windows(y.size, seg.M)

    # ||y||^2 is needed only for the reported residual, but it is computed here rather
    # than at the end so that a record whose norm overflows binary64 fails immediately
    # instead of after a full search has been paid for.
    t = time.perf_counter()
    y_norm2, y_norm2_err = certified_norm2(y)
    t_norm2 = time.perf_counter() - t

    # ---- exact E_x, and its two-ulp float interval obtained by directed rounding
    t = time.perf_counter()
    e_x_exact = exact_e_x(x)                     # Fraction, exact
    e_x_lo = float_down(e_x_exact)
    e_x_hi = float_up(e_x_exact)
    if e_x_lo <= 0.0:
        raise CertificationError(
            f"E_x rounds down to {e_x_lo!r}; cannot divide safely")
    t_exact_ex = time.perf_counter() - t

    # ---- 1. correlations for EVERY legal window (B1 never avoids this) ----
    t = time.perf_counter()
    all_c = fast_block_correlations(y, x, seg)
    t_corr = time.perf_counter() - t

    # ---- 2/3. error bound on the executed np.correlate path, then U_upper ----
    t = time.perf_counter()
    cb = correlation_error_bound_r12(y, x, seg)
    # sum_of_moduli_upper never evaluates a complex modulus, so the hypot rounding
    # that R1.1 covered with a single np.spacing does not appear here at all.
    s_hi = sum_of_moduli_upper(all_c, cb.error)
    # s_hi**2 and the division each round once, so each is paid its own outward ulp.
    # R1.1 used a single trailing nextafter for both.
    upper = np.nextafter(np.nextafter(s_hi ** 2, np.inf) / e_x_lo, np.inf)
    t_bound = time.perf_counter() - t
    # A non-finite entry is NOT an error and must not be "fixed" by clamping: inf
    # fails every strict `<` test, so such a window can never be pruned and is
    # always solved exactly instead.  The safe direction is automatic.  Windows whose
    # bound is invalid for a *modelling* reason (subnormal) are handled by cb.valid.
    n_bound_nonfinite = int(np.count_nonzero(~np.isfinite(upper)))

    # ---- 4. descending order, ties by smallest k (stable) ----
    t = time.perf_counter()
    order = np.argsort(-upper, kind="stable")
    t_sort = time.perf_counter() - t

    solved: list[SolvedWindow] = []
    steps: list[PruneStep] = []
    best: Optional[SolvedWindow] = None
    best_lower = -math.inf          # float_down of best.j_star_exact, or of J(b)
    t_solve = t_lift = t_certify = 0.0
    terminal_margin: Optional[float] = None
    n_inner_uncertified = 0

    for pos, kk in enumerate(order):
        k = int(kk)

        # Sections 2 and 7: a window whose bound is not valid cannot be pruned on
        # that bound, so it must be solved exactly instead of trusted.
        bound_trustworthy = cb.window_valid(k)

        if best is not None and bound_trustworthy and float(upper[k]) < best_lower:
            terminal_margin = best_lower - float(upper[k])
            steps.append(PruneStep(pos, k, "stop", float(upper[k]), best_lower,
                                   terminal_margin,
                                   None if best is None else str(_best_exact(best))))
            break

        # ---- exact per-window solve (float64 sweep for the candidate sequence) ----
        t = time.perf_counter()
        row = all_c[k]
        if gm is GainModel.COMPLEX:
            sw = exact_phase_sweep(row)
            symbols = np.asarray(sw.symbols, dtype=np.complex128)
        else:
            symbols = np.asarray(max_positive_real(row).symbols, dtype=np.complex128)
        if any(qpsk_index_of_exact(z) is None for z in symbols):
            raise CertificationError(
                f"window {k}: the inner solver returned a non-QPSK symbol; refusing "
                "to certify an infeasible incumbent")
        t_solve += time.perf_counter() - t

        # ---- lift this window to exact arithmetic from the RAW input ----
        t = time.perf_counter()
        c_exact = exact_correlation_row(y, x, seg, k)
        j_feasible = exact_objective(symbols, c_exact, e_x_exact, gm)
        j_star: Optional[Fraction] = None
        inner_ok = False
        method = "feasible_only"
        n_tied_seq: Optional[int] = None
        try:
            if gm is GainModel.POSITIVE_REAL:
                opt = exact_positive_real_window_optimum(c_exact, e_x_exact)
                j_star, inner_ok = opt.j_star, True
                method, n_tied_seq = opt.method, opt.n_tied
                symbols = np.asarray(opt.symbols, dtype=np.complex128)
            elif allow_exact_enumeration and seg.B <= max_exact_B:
                opt = exact_complex_window_optimum(c_exact, e_x_exact, max_exact_B)
                j_star, inner_ok = opt.j_star, True
                method, n_tied_seq = opt.method, opt.n_tied
                symbols = np.asarray(opt.symbols, dtype=np.complex128)
            elif exact_tightness_certificate(c_exact, symbols):
                # Triangle bound attained: J* == J(b) is a rational identity, and it
                # costs O(B) instead of the sweep's O(B^2).
                j_star, inner_ok = j_feasible, True
                method = "tightness_certificate"
                n_tied_seq = None
            elif allow_exact_sweep:
                j_star, syms, n_tied_seq, _ = exact_complex_window_optimum_sweep(
                    c_exact, e_x_exact)
                symbols = np.asarray(syms, dtype=np.complex128)
                inner_ok = True
                method = "exact_rational_phase_sweep"
            else:
                raise InnerOptimumNotCertified(
                    f"complex gain at B={seg.B} exceeds the enumeration limit "
                    f"{max_exact_B}, the triangle bound is not attained, and the "
                    "exact rational phase sweep was disabled by the caller")
        except InnerOptimumNotCertified:
            j_star, inner_ok, method = None, False, "inner_optimum_not_certified"
        if not inner_ok:
            n_inner_uncertified += 1
        t_lift += time.perf_counter() - t

        # Exact gain from the exact correlation row.  The float64 route this replaces
        # (`complex(np.vdot(symbols, row)) / float(e_x_exact)`) was the A-1 defect
        # reappearing in a *reported* output rather than in a decision: the gain is one
        # of the quantities task book section 6 asks to verify per record, and a value
        # built from c~ cannot be compared exactly against anything.
        g_re, g_im, gg_re, gg_im = exact_gain(symbols, c_exact, e_x_exact, gm)
        gain = complex(_finite_float(g_re, "Re gain"), _finite_float(g_im, "Im gain"))
        gain_gauged = complex(_finite_float(gg_re, "Re gauged gain"),
                              _finite_float(gg_im, "Im gauged gain"))

        w = SolvedWindow(
            k=k, symbols=symbols, gain=gain, gain_gauged=gain_gauged,
            gain_exact=complex(g_re, g_im), gain_gauged_exact=complex(gg_re, gg_im),
            j_star_exact=j_star, j_feasible_exact=j_feasible,
            inner_optimum_certified=inner_ok, inner_method=method,
            n_tied_sequences=n_tied_seq, u_upper=float(upper[k]))
        solved.append(w)
        steps.append(PruneStep(pos, k, "solved", float(upper[k]), best_lower,
                               None, str(j_star) if j_star is not None else str(j_feasible)))

        # ---- incumbent: exact J* when certified, else the feasible value ----
        cand_exact = j_star if inner_ok else j_feasible
        cand_lower = float_down(cand_exact)
        if best is None or cand_exact > _best_exact(best) or (
                cand_exact == _best_exact(best) and (k < best.k or not best.inner_optimum_certified)):
            best, best_lower = w, cand_lower

    if best is None:
        raise CertificationError("no window was solved; the search never started")

    # ---- 9/10. final certification on exact rationals ----
    t = time.perf_counter()
    status, reason, tied = _certify(best, solved, L)
    t_certify = time.perf_counter() - t

    explained_exact = _best_exact(best)
    explained = _finite_float(explained_exact, "the winning objective J*")
    safety = ("certified_exact_original_input"
              if status in (CERTIFIED_UNIQUE, CERTIFIED_TIED_MIN_K) else "not_certified")
    total_s = time.perf_counter() - t0
    accounted = (t_corr + t_bound + t_sort + t_solve + t_lift + t_certify
                 + t_exact_ex + t_norm2)
    return R12Result(
        k=int(best.k), symbols=best.symbols, gain=complex(best.gain),
        gain_gauged=complex(best.gain_gauged), explained=explained,
        explained_exact=str(explained_exact),
        residual=float(y_norm2 - explained),
        profile_likelihood=float(-(y_norm2 - explained)),
        y_norm2=y_norm2, y_norm2_abs_err=y_norm2_err, e_x_exact=str(e_x_exact),
        e_x_float=_finite_float(e_x_exact, "E_x"),
        gain_model=gm, status=status, status_reason=reason,
        n_windows_scored=int(L), n_windows_exact_solved=len(solved),
        n_windows_pruned=int(L - len(solved)),
        n_inner_uncertified=n_inner_uncertified,
        n_bound_invalid=cb.n_invalid,
        n_bound_nonfinite=n_bound_nonfinite,
        exact_solve_fraction=len(solved) / max(1, L),
        pruning_ratio=1.0 - len(solved) / max(1, L),
        tied_ks=tied, solved_windows=tuple(solved), prune_steps=tuple(steps),
        max_u_upper=float(upper.max()), terminal_margin=terminal_margin,
        timings_s={"correlation_s": t_corr, "bound_s": t_bound, "sort_s": t_sort,
                   "exact_solve_s": t_solve, "exact_lift_s": t_lift,
                   "certify_s": t_certify, "exact_e_x_s": t_exact_ex,
                   "norm2_s": t_norm2,
                   # Reported explicitly so the decomposition is complete *by
                   # construction* rather than by hope.  An earlier revision left the
                   # exact ||y||^2 outside every segment and 28 ms of a 51 ms run was
                   # simply unaccounted for -- invisible in the table, which is worse
                   # than being slow.
                   "other_s": max(0.0, total_s - accounted),
                   "total_s": total_s},
        elapsed_s=total_s, safety_level=safety)


def _best_exact(w: SolvedWindow) -> Fraction:
    """The exact objective backing ``w`` as a candidate: J* if proved, else J(b)."""
    return w.j_star_exact if (w.inner_optimum_certified and w.j_star_exact is not None) \
        else w.j_feasible_exact


def _finite_float(q: Fraction, what: str) -> float:
    """``Fraction -> float64`` for a *reported* quantity, refusing to overflow."""
    try:
        return float(q)
    except OverflowError:
        raise CertificationError(
            f"{what} = {q} does not fit in binary64; it can be reported exactly as a "
            "string but not as a float, so the record is refused rather than "
            "published with an inf in it") from None


def certified_norm2(y: np.ndarray) -> tuple:
    """``||y||^2`` as a float64 value plus a **certified absolute error bound**.

    R1.1 used ``float(np.vdot(y, y).real)`` -- a float64 sum of ``N`` non-negative
    terms carrying no bound at all -- and then subtracted an exact objective from it to
    report ``residual`` and ``profile_likelihood``.  The measured relative deviation
    was ``2.4e-17``: harmless in size, but it left two published numbers uncertified
    inside a structure labelled a certification record.

    The first fix tried here was to make the norm exact in ``Fraction``.  That is
    rigorous but costs ``O(N)`` rational squarings -- **26.2 ms at N = 3200**, which
    was more than the entire rest of the certified search (23.0 ms) and sat outside
    every timed segment, leaving a 28 ms hole in the timing decomposition.  Exactness
    was being bought for a quantity that influences no pruning decision and no
    verdict, at the price of doubling the runtime.

    So the norm is bounded instead of lifted, and the derivation is short because
    every term is non-negative (no cancellation anywhere, which is what makes a
    ``gamma``-form bound tight rather than merely valid)::

        sq_i = fl(fl(re_i^2) + fl(im_i^2))     ->  |sq_i - (re_i^2+im_i^2)| <= gamma_2 * (re_i^2+im_i^2)
        s    = pairwise sum of sq_i            ->  |s - sum sq_i| <= gamma_{N-1} * sum sq_i
        sum sq_i <= (1 + gamma_2) * S
        =>  |s - S| <= gamma_{N+1} * S   via   gamma_a + gamma_b + gamma_a gamma_b = gamma_{a+b}

    ``gamma_{N-1}`` over-covers pairwise summation (whose true bound is
    ``gamma_{ceil(log2 N)}``), which is the safe direction.  Returned as an absolute
    bound so callers can state ``S in [s - err, s + err]`` without re-deriving it.
    """
    from .correlation_bounds import gamma

    y = np.asarray(y, dtype=np.complex128).ravel()
    n = y.size
    if n == 0:
        raise CertificationError("cannot take the norm of an empty record")
    with np.errstate(over="ignore"):
        sq = y.real ** 2 + y.imag ** 2
        s = float(np.sum(sq))
    if not math.isfinite(s):
        raise CertificationError(
            "||y||^2 overflowed binary64; no certified residual can be reported")
    err = math.nextafter(s * gamma(n + 1), math.inf)
    return s, err


def _certify(best: SolvedWindow, solved: Sequence[SolvedWindow],
             L: int) -> tuple[str, str, tuple]:
    """Final verdict, decided on exact rationals of the original problem.

    Two separate things must be proved before any ``CERTIFIED_*`` status is issued,
    and conflating them is the error this function exists to prevent:

    **(i) the returned window is globally optimal** -- every other window's exact
    ``J*`` is smaller (solved rivals compared exactly; unsolved ones bounded by a
    certified outward ``U_upper`` strictly below the leader);

    **(ii) the returned symbol sequence is optimal *within* that window** -- i.e.
    ``J_k(b) = J_k^*``, not merely ``J_k(b) <= J_k^*``.

    (ii) is what ``inner_optimum_certified`` records.  Without it the search has
    proved that no *other window* can beat the returned pair, but not that no other
    *modulation sequence in the same window* can -- so the pair ``(k, b)`` is not
    certified as a joint optimum and the honest status is ``UNRESOLVED``.  Roadmap
    section 5.5 forbids downgrading that silently, and section 9 lists "the final
    incumbent's inner optimality is proved" as an acceptance criterion.
    """
    best_j = _best_exact(best)
    rivals = [w for w in solved if w is not best]

    # (ii) first: without it no CERTIFIED_* status is available at all.
    if not best.inner_optimum_certified:
        return (UNRESOLVED,
                f"window k={best.k} is the unique global optimum among windows "
                f"(all {L - len(solved)} unsolved windows were pruned by a strict "
                "comparison against this candidate's exact feasible objective), but "
                "the returned QPSK sequence is NOT proved optimal within that "
                f"window: inner_method={best.inner_method}. The exact rational phase "
                "sweep settles this for any B, so reaching this branch means the "
                "caller disabled it (allow_exact_sweep=False) to avoid its O(B^2) "
                "cost. Refusing to report CERTIFIED rather than passing the float64 "
                "sweep's answer off as proved.", ())

    # Any rival whose own inner optimum is uncertified can only be excluded by its
    # upper bound, never by an exact comparison.
    uncertain = [w for w in rivals if not w.inner_optimum_certified]
    if uncertain:
        blocking = [w for w in uncertain if w.u_upper >= float_down(best_j)]
        if blocking:
            ks = sorted(w.k for w in blocking)
            return (UNRESOLVED,
                    f"{len(blocking)} solved window(s) {ks} have no certified inner "
                    "optimum (the exact rational phase sweep was disabled by the "
                    "caller) and their upper bound reaches the leader's exact "
                    "objective, so the leader cannot be proved globally optimal. "
                    "Not downgraded to a float64 decision.", ())

    tied = sorted([best.k] + [w.k for w in rivals if _best_exact(w) == best_j])
    worse = [w for w in rivals if _best_exact(w) < best_j]
    if len(tied) + len(worse) != len(solved):
        return (UNRESOLVED,
                "a solved window's exact objective exceeds the selected candidate's; "
                "incumbent tracking is inconsistent -- refusing to certify", ())

    n_pruned = L - len(solved)
    if len(tied) == 1:
        return (CERTIFIED_UNIQUE,
                f"the winner's exact rational window optimum J*={best_j} is proved "
                f"attained by the returned sequence (inner_method={best.inner_method}), "
                f"is strictly greater than the exact optimum of all {len(worse)} other "
                f"solved window(s), and all {n_pruned} unsolved windows were pruned by "
                f"a strict comparison against this same value", (best.k,))
    return (CERTIFIED_TIED_MIN_K,
            f"{len(tied)} windows have provably equal exact rational optima "
            f"J*={best_j}; the smallest k={min(tied)} is returned per the documented "
            f"tie-break and every tied window is listed", tuple(tied))
