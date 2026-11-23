"""Stage 3B-R1.3: the certified search, with the invalid-window hole closed.

Defect A, the one this round exists for
---------------------------------------
R1.2 sorted *all* windows by descending ``U_upper`` and broke out of the loop as soon
as the current window's bound fell below the incumbent, checking ``bound_trustworthy``
only for the window it was looking at:

    for pos, kk in enumerate(order):
        if best is not None and cb.window_valid(kk) and upper[kk] < best_lower:
            break

An invalid window sitting *after* that point in the order was never solved, yet
``_certify`` counted it among the windows "pruned by a strict comparison against the
leader's exact objective".  It had not been pruned by anything: the break was justified
by a *different* window's valid bound, and an invalid bound justifies nothing.

Reproduced on a real record (``M=8``, ``N=24``, normal pulse then a subnormal tail):
17 windows, 4 valid, 13 invalid; R1.2 solved ``[0, 4]``, reported
``n_windows_pruned = 15``, and left invalid windows ``[5..16]`` unsolved.  Two of those
had true ``J* = 0.125`` -- **not** negligible, because a window is invalid if *any*
block is subnormal while another block of the same window still carries normal signal.
A 63-trial randomised search (15 mixed-validity cases) produced no wrong answer, so A
is a broken *proof* rather than a demonstrated wrong answer; both facts are reported.

The fix: two explicit phases
----------------------------
    phase 1: every window whose bound is invalid is solved exactly, in ascending k.
             No pruning is possible or attempted here.
    phase 2: the remaining (all valid) windows are visited in descending U_upper,
             ties by ascending k, and the loop stops at the first strict
             U_upper < incumbent_lower.

Termination is now sound by construction: at the break, every *remaining* window is
valid and has ``U_upper <= U_upper[k] < incumbent_lower``, and every invalid window was
already solved in phase 1.  There is no third category.  Checking validity inside a
single mixed loop cannot give this guarantee, because the break skips the tail.

Equivalence to the recommended formulation is direct: phase 1 is "all invalid windows
enter exact solving first", phase 2 is "valid windows in descending U_upper, stop only
when the remaining maximum is strictly below the incumbent lower bound".  The remaining
set in phase 2 is all-valid by construction, so the maximum over it is just the current
window's bound.

Everything else carried over from R1.2 unchanged in substance: exact ``E_x`` and exact
per-window correlations from the raw binary64 input, exact inner optimisation, an exact
rational incumbent, strict ``<`` pruning, and a final verdict on exact rationals.
What changed besides A: the correlation path is now controlled (defect B'), the bound
carries an absolute underflow floor, ``gain_exact`` really holds Fractions (F), the
residual carries every error contribution (E), and the two tie counts are named
separately (H).
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from fractions import Fraction
from typing import Optional, Sequence

import numpy as np

from ..model import GainModel, num_legal_windows
from ..phase_sweep import exact_phase_sweep, max_positive_real
from ..segmentation import Segmentation
from .correlation_bounds import (
    controlled_block_correlations,
    correlation_error_bound_r13,
    upper_envelope,
)
from .exact_rational import (
    InnerNotCertified,
    exact_correlation_row,
    exact_e_x,
    exact_gain,
    exact_objective,
    norm2_interval,
    residual_interval,
    solve_inner,
)
from .interval_sum import (
    UnderflowEnvironmentError,
    check_underflow_environment,
    float_down,
    float_down_sat,
    float_up,
)
from ..stage3b_r1_1.exact_rational import qpsk_index_of_exact

__all__ = [
    "CERTIFIED_TIED_MIN_K",
    "CERTIFIED_UNIQUE",
    "CertificationError",
    "PruneStep",
    "R13Result",
    "SolvedWindow",
    "UNRESOLVED",
    "certified_bnb_r1_3",
]

CERTIFIED_UNIQUE = "CERTIFIED_UNIQUE"
CERTIFIED_TIED_MIN_K = "CERTIFIED_TIED_MIN_K"
UNRESOLVED = "UNRESOLVED"

# No UNCERTIFIABLE status: inputs outside the model raise CertificationError, which
# task book section 7 permits as the alternative.  R1.1 defined a fourth status it
# never returned; a constant no code path can produce is worse than no constant.


class CertificationError(ValueError):
    """The inputs or the environment make a certified statement impossible."""


@dataclass(frozen=True)
class PruneStep:
    """One auditable decision, tagged with the phase that produced it."""

    phase: str                  # "invalid_first" | "valid_descending"
    position: int
    k: int
    action: str                 # "solved" | "stop"
    u_upper: float
    incumbent_lower: Optional[float]
    margin: Optional[float]
    exact_j_star: Optional[str]
    bound_valid: bool


@dataclass(frozen=True)
class SolvedWindow:
    """A window solved exactly, with the provenance of its optimality."""

    k: int
    symbols: np.ndarray
    #: Display fields: the correctly rounded float images of the exact gains.
    gain: complex
    gain_gauged: complex
    #: Defect F fix -- the exact gains as Fraction pairs, not as a Python complex.
    #: ``complex(g_re, g_im)`` would silently round both components, so a field named
    #: ``_exact`` must not hold one.
    gain_exact_re: Fraction
    gain_exact_im: Fraction
    gain_gauged_exact_re: Fraction
    gain_gauged_exact_im: Fraction
    j_star_exact: Optional[Fraction]
    j_feasible_exact: Fraction
    inner_optimum_certified: bool
    inner_method: str
    #: Defect H fix -- two different quantities, two different names.
    n_optimal_sequences: Optional[int]
    n_tied_at_selected_parameter: Optional[int]
    u_upper: float
    bound_valid: bool


@dataclass(frozen=True)
class R13Result:
    """The complete certification record."""

    k: int
    symbols: np.ndarray
    gain: complex
    gain_gauged: complex
    explained: float
    explained_exact: str
    explained_abs_err: float
    residual: float
    residual_lo: float
    residual_hi: float
    profile_likelihood: float
    profile_likelihood_lo: float
    profile_likelihood_hi: float
    y_norm2: float
    y_norm2_lo: float
    y_norm2_hi: float
    e_x_exact: str
    e_x_float: float
    gain_model: GainModel
    status: str
    status_reason: str
    n_windows_scored: int
    n_windows_invalid: int
    n_windows_invalid_solved: int
    n_windows_valid_solved: int
    n_windows_valid_pruned: int
    n_windows_exact_solved: int
    n_inner_uncertified: int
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
    environment: dict
    #: Stage 5B-C: which phase-sweep implementation produced the inner optima
    #: ("reference" = untouched O(B^2); "accelerated" = O(B log B), value-identical).
    sweep_impl: str = "reference"
    #: Stage 5B-C: aggregated diagnostic counters of the accelerated sweep (empty for
    #: reference).  Diagnostic only; never affects the statistic or certification.
    sweep_counters: dict = field(default_factory=dict)


def _validate(y, x, seg, gain_model):
    if not isinstance(seg, Segmentation):
        raise CertificationError("seg must be a Segmentation")
    y = np.asarray(y)
    x = np.asarray(x)
    allowed = (np.complex128, np.float64)
    if y.dtype not in allowed:
        raise CertificationError(
            f"unsupported dtype {y.dtype} for y: every bound here is derived for "
            "IEEE-754 binary64; a bound proved for a 53-bit significand is false for "
            "binary32 or extended formats")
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


def _best_exact(w: SolvedWindow) -> Fraction:
    return w.j_star_exact if (w.inner_optimum_certified and w.j_star_exact is not None) \
        else w.j_feasible_exact


def certified_bnb_r1_3(y, x, seg: Segmentation, gain_model, *,
                       allow_exact_enumeration: bool = True,
                       max_exact_B: int = 8,
                       allow_exact_sweep: bool = True,
                       sweep_impl: str = "reference",
                       sweep_counters: Optional[dict] = None) -> R13Result:
    """Bound-pruned exact search certified against the original binary64 input.

    ``allow_exact_sweep=False`` trades the sweep's ``O(B^2)`` cost per solved window
    for a possibly inconclusive verdict; the status then says ``UNRESOLVED`` and names
    the switch.  It is never made silently.

    ``sweep_impl`` selects the inner phase-sweep implementation (Stage 5B-C): the default
    ``"reference"`` is the untouched O(B^2) reference; ``"accelerated"`` is the value-identical
    O(B log B) migration.  ``sweep_counters`` optionally aggregates diagnostic counters.
    """
    t0 = time.perf_counter()
    y, x, gm = _validate(y, x, seg, gain_model)
    L = num_legal_windows(y.size, seg.M)
    if sweep_impl == "accelerated" and sweep_counters is None:
        sweep_counters = {}          # record diagnostics by default when accelerated

    # The outward-rounding argument depends on gradual underflow.  Check it, do not
    # assume it: with FTZ/DAZ every bound in this package is invalid.
    t = time.perf_counter()
    try:
        env = check_underflow_environment()
    except UnderflowEnvironmentError as exc:
        raise CertificationError(str(exc)) from None
    t_env = time.perf_counter() - t

    t = time.perf_counter()
    y_lo, y_hi = norm2_interval(y)
    t_norm = time.perf_counter() - t

    t = time.perf_counter()
    e_x_exact = exact_e_x(x)
    e_x_lo = float_down(e_x_exact)
    if e_x_lo <= 0.0:
        raise CertificationError(f"E_x rounds down to {e_x_lo!r}; cannot divide safely")
    t_ex = time.perf_counter() - t

    # ---- correlations on the CONTROLLED path, then the bound derived for it ----
    t = time.perf_counter()
    all_c = controlled_block_correlations(y, x, seg)
    t_corr = time.perf_counter() - t

    t = time.perf_counter()
    cb = correlation_error_bound_r13(y, x, seg)
    upper = upper_envelope(all_c, cb.error, e_x_lo)
    t_bound = time.perf_counter() - t
    if np.any(np.isnan(upper)):
        raise CertificationError("U_upper contains NaN; refusing to certify from it")

    # ---- DEFECT A FIX: partition first, then two explicit phases ----
    t = time.perf_counter()
    valid_mask = cb.valid.all(axis=1)
    invalid_ks = [int(k) for k in np.flatnonzero(~valid_mask)]
    valid_ks = np.flatnonzero(valid_mask)
    # Descending bound, ties by ascending k.  np.lexsort's LAST key is primary, so
    # (indices, -upper) gives exactly that total order, in C rather than through a
    # Python key function called once per window (which cost 14 ms at L=2881).
    valid_order = [int(k) for k in
                   valid_ks[np.lexsort((valid_ks, -upper[valid_ks]))]]
    t_sort = time.perf_counter() - t

    solved: list[SolvedWindow] = []
    steps: list[PruneStep] = []
    best: Optional[SolvedWindow] = None
    best_lower = -math.inf
    t_solve = t_lift = 0.0
    terminal_margin: Optional[float] = None
    n_inner_uncertified = 0

    def solve_one(k: int, phase: str, pos: int) -> None:
        nonlocal best, best_lower, t_solve, t_lift, n_inner_uncertified
        t = time.perf_counter()
        row = all_c[k]
        if gm is GainModel.COMPLEX:
            hint = np.asarray(exact_phase_sweep(row).symbols, dtype=np.complex128)
        else:
            hint = np.asarray(max_positive_real(row).symbols, dtype=np.complex128)
        if any(qpsk_index_of_exact(z) is None for z in hint):
            raise CertificationError(
                f"window {k}: the inner solver returned a non-QPSK symbol; refusing "
                "to certify an infeasible incumbent")
        t_solve += time.perf_counter() - t

        t = time.perf_counter()
        c_exact = exact_correlation_row(y, x, seg, k)
        j_feasible = exact_objective(hint, c_exact, e_x_exact, gm)
        try:
            inner = solve_inner(c_exact, e_x_exact, gm,
                                max_enum_B=(max_exact_B if allow_exact_enumeration else 0),
                                allow_sweep=allow_exact_sweep, symbols_hint=hint,
                                sweep_impl=sweep_impl, sweep_counters=sweep_counters)
            j_star, symbols = inner.j_star, inner.symbols
            inner_ok, method = True, inner.method
            n_opt, n_local = inner.n_optimal_sequences, inner.n_tied_at_selected_parameter
        except InnerNotCertified:
            j_star, symbols = None, hint
            inner_ok, method = False, "inner_optimum_not_certified"
            n_opt = n_local = None
        if not inner_ok:
            n_inner_uncertified += 1

        g_re, g_im, gg_re, gg_im = exact_gain(symbols, c_exact, e_x_exact, gm)
        t_lift += time.perf_counter() - t

        w = SolvedWindow(
            k=k, symbols=np.asarray(symbols, dtype=np.complex128),
            gain=complex(float(g_re), float(g_im)),
            gain_gauged=complex(float(gg_re), float(gg_im)),
            gain_exact_re=g_re, gain_exact_im=g_im,
            gain_gauged_exact_re=gg_re, gain_gauged_exact_im=gg_im,
            j_star_exact=j_star, j_feasible_exact=j_feasible,
            inner_optimum_certified=inner_ok, inner_method=method,
            n_optimal_sequences=n_opt, n_tied_at_selected_parameter=n_local,
            u_upper=float(upper[k]), bound_valid=bool(cb.window_valid(k)))
        solved.append(w)
        steps.append(PruneStep(phase, pos, k, "solved", float(upper[k]), best_lower,
                               None, str(j_star if j_star is not None else j_feasible),
                               w.bound_valid))
        cand = j_star if inner_ok else j_feasible
        if best is None or cand > _best_exact(best) or (
                cand == _best_exact(best) and (k < best.k or not best.inner_optimum_certified)):
            # Saturating rather than strict: an exact J* beyond binary64 still prunes
            # soundly, because every finite U_upper is below it.  See float_down_sat.
            best, best_lower = w, float_down_sat(cand)

    # ---- phase 1: every invalid window, exactly, no pruning ----
    for pos, k in enumerate(invalid_ks):
        solve_one(k, "invalid_first", pos)
    n_invalid_solved = len(invalid_ks)

    # ---- phase 2: valid windows, descending bound, strict stop ----
    n_valid_pruned = 0
    for pos, k in enumerate(valid_order):
        if best is not None and float(upper[k]) < best_lower:
            terminal_margin = best_lower - float(upper[k])
            steps.append(PruneStep("valid_descending", pos, k, "stop", float(upper[k]),
                                   best_lower, terminal_margin,
                                   str(_best_exact(best)), True))
            # Every remaining window is valid and has bound <= upper[k] < best_lower.
            n_valid_pruned = len(valid_order) - pos
            break
        solve_one(k, "valid_descending", pos)

    if best is None:
        raise CertificationError("no window was solved; the search never started")

    t = time.perf_counter()
    status, reason, tied = _certify(best, solved, L, n_invalid_solved, n_valid_pruned)
    t_certify = time.perf_counter() - t

    j_best = _best_exact(best)
    res = residual_interval(y_lo, y_hi, j_best)
    total_s = time.perf_counter() - t0
    accounted = (t_env + t_norm + t_ex + t_corr + t_bound + t_sort + t_solve
                 + t_lift + t_certify)
    n_solved = len(solved)
    return R13Result(
        k=int(best.k), symbols=best.symbols, gain=best.gain, gain_gauged=best.gain_gauged,
        explained=res["explained_float"], explained_exact=str(j_best),
        explained_abs_err=res["explained_abs_err"],
        residual=res["residual_float"], residual_lo=res["residual_lo"],
        residual_hi=res["residual_hi"],
        profile_likelihood=-res["residual_float"],
        profile_likelihood_lo=res["profile_likelihood_lo"],
        profile_likelihood_hi=res["profile_likelihood_hi"],
        y_norm2=(y_lo + y_hi) / 2.0, y_norm2_lo=y_lo, y_norm2_hi=y_hi,
        e_x_exact=str(e_x_exact), e_x_float=float(e_x_exact),
        gain_model=gm, status=status, status_reason=reason,
        n_windows_scored=int(L),
        n_windows_invalid=len(invalid_ks),
        n_windows_invalid_solved=n_invalid_solved,
        n_windows_valid_solved=n_solved - n_invalid_solved,
        n_windows_valid_pruned=n_valid_pruned,
        n_windows_exact_solved=n_solved,
        n_inner_uncertified=n_inner_uncertified,
        exact_solve_fraction=n_solved / max(1, L),
        pruning_ratio=1.0 - n_solved / max(1, L),
        tied_ks=tied, solved_windows=tuple(solved), prune_steps=tuple(steps),
        max_u_upper=float(np.max(upper)), terminal_margin=terminal_margin,
        timings_s={"environment_s": t_env, "norm2_s": t_norm, "exact_e_x_s": t_ex,
                   "correlation_s": t_corr, "bound_s": t_bound, "sort_s": t_sort,
                   "exact_solve_s": t_solve, "exact_lift_s": t_lift,
                   "certify_s": t_certify,
                   "other_s": max(0.0, total_s - accounted), "total_s": total_s},
        elapsed_s=total_s,
        safety_level=("certified_exact_original_input"
                      if status in (CERTIFIED_UNIQUE, CERTIFIED_TIED_MIN_K)
                      else "not_certified"),
        environment=env,
        sweep_impl=sweep_impl,
        sweep_counters=dict(sweep_counters or {}))


def _certify(best: SolvedWindow, solved: Sequence[SolvedWindow], L: int,
             n_invalid_solved: int, n_valid_pruned: int) -> tuple:
    """Final verdict on exact rationals, with the window accounting made explicit.

    Two propositions must both hold before any ``CERTIFIED_*`` is issued:
    (i) no other window beats the leader, (ii) the returned sequence is optimal inside
    its own window.  R1.1 conflated them; R1.2 separated them but its window accounting
    could count an unsolved invalid window as pruned.  Here the accounting is checked
    against the two phases rather than inferred from ``L - len(solved)``.
    """
    best_j = _best_exact(best)
    rivals = [w for w in solved if w is not best]

    if not best.inner_optimum_certified:
        return (UNRESOLVED,
                f"window k={best.k} is the best among the {len(solved)} solved windows, "
                "but the returned QPSK sequence is NOT proved optimal within that "
                f"window: inner_method={best.inner_method}. The exact rational phase "
                "sweep settles this for any B, so reaching this branch means the caller "
                "disabled it (allow_exact_sweep=False). Refusing to report CERTIFIED.", ())

    uncertain = [w for w in rivals if not w.inner_optimum_certified]
    if uncertain:
        blocking = [w for w in uncertain if w.u_upper >= float_down_sat(best_j)]
        if blocking:
            ks = sorted(w.k for w in blocking)
            return (UNRESOLVED,
                    f"{len(blocking)} solved window(s) {ks} have no certified inner "
                    "optimum (the rational phase sweep was disabled) and their upper "
                    "bound reaches the leader's exact objective, so the leader cannot "
                    "be proved globally optimal.", ())

    tied = sorted([best.k] + [w.k for w in rivals if _best_exact(w) == best_j])
    worse = [w for w in rivals if _best_exact(w) < best_j]
    if len(tied) + len(worse) != len(solved):
        return (UNRESOLVED,
                "a solved window's exact objective exceeds the selected candidate's; "
                "incumbent tracking is inconsistent -- refusing to certify", ())

    # Accounting identity: every window is either solved or valid-and-pruned.  An
    # invalid window can never be in the pruned count, because phase 1 solves all of
    # them before phase 2 is allowed to stop.
    if len(solved) + n_valid_pruned != L:
        return (UNRESOLVED,
                f"window accounting does not close: solved={len(solved)} + "
                f"valid_pruned={n_valid_pruned} != L={L}. Refusing to certify.", ())
    if any(not w.bound_valid for w in solved) and \
            sum(1 for w in solved if not w.bound_valid) != n_invalid_solved:
        return (UNRESOLVED,
                "an invalid window was not solved in phase 1; the two-phase guarantee "
                "is broken -- refusing to certify", ())

    accounting = (f"{n_invalid_solved} invalid-bound window(s) were all solved exactly "
                  f"in phase 1, {len(solved) - n_invalid_solved} valid window(s) were "
                  f"solved in phase 2, and {n_valid_pruned} valid window(s) were pruned "
                  f"by a strict U_upper < incumbent comparison")
    if len(tied) == 1:
        return (CERTIFIED_UNIQUE,
                f"the winner's exact rational window optimum J*={best_j} is proved "
                f"attained by the returned sequence (inner_method={best.inner_method}), "
                f"is strictly greater than the exact optimum of all {len(worse)} other "
                f"solved window(s); {accounting}", (best.k,))
    return (CERTIFIED_TIED_MIN_K,
            f"{len(tied)} windows have provably equal exact rational optima J*={best_j}; "
            f"the smallest k={min(tied)} is returned per the documented tie-break; "
            f"{accounting}", tuple(tied))
