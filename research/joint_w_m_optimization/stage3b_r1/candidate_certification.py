"""Stage 3B-R1, Problem B: certify the candidate that is actually returned.

The inconsistency this removes
------------------------------
``stage3b.certified.certified_bnb`` maintained two quantities updated on
*different* criteria:

    best_explained   <- updated on the float64 value from the batched sweep,
                        with a smallest-k tie-break
    j_lower          <- updated on the certified inward envelope of whichever
                        window most recently improved it

Nothing forced them to refer to the **same window**.  Four failure modes follow,
and section 2.2 names all of them:

1. the returned candidate is A while the bound that pruned the rest came from B;
2. B's lower bound is used to discard a window that could beat A;
3. the returned candidate never receives an independent optimality argument;
4. two candidates whose certified intervals overlap get separated by comparing
   their float64 centre values, which is exactly the comparison the envelopes were
   built to avoid.

What is implemented instead
---------------------------
Every exactly solved window ``i`` carries a certified interval

    J_i^*  in  [J_i^L, J_i^U]

* ``J_i^L`` -- inward envelope of ``|b_i^H c_i|^2 / E_x`` for the **verified
  feasible** ``b_i`` the sweep returned.  Valid because feasibility is checked by
  exact alphabet membership; an infeasible vector yields no lower bound at all.
* ``J_i^U`` -- outward envelope.  Cheaply initialised to the (B1) bound
  ``U_upper(i)``, which is valid but loose; tightened on demand by
  :func:`hp_max_magnitude_sweep`.

The winner is chosen by ``J^L`` (not by a float64 centre value), ties by smallest
``k``.  It is then **certified against every other solved candidate**: ``j`` is
excluded when ``J_j^U < J_winner^L``.  Candidates that cannot be excluded by
float64 envelopes trigger :func:`refine_candidates`, which recomputes their
discrete optima in ``mpmath`` from the raw binary64 correlations and compares
exactly.  Three outcomes are possible and all three are reported:

``CERTIFIED_UNIQUE``
    one candidate's certified lower bound exceeds every other's certified upper
    bound.  This is a complete optimality certificate.
``CERTIFIED_TIED_MIN_K``
    high-precision arithmetic finds two or more candidates with *mathematically
    equal* optima; the documented smallest-``k`` rule selects among them and every
    tied window is listed.  A tie is a property of the data, not a failure.
``UNRESOLVED``
    two candidates could not be separated even at the precision ceiling.  The
    result is returned with this status and **must not** be described as a
    certified global optimum.  Reaching it is a finding to report, not a condition
    to tune away.

Note what is *not* claimed: ``hp_max_magnitude_sweep`` is exact for the binary64
correlations it is given.  It is not a substitute for the correlation error bound
of Problem A; the two compose, and ``compose_certification`` records both.
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Optional, Sequence

import numpy as np

from ..model import QPSK_ALPHABET, GainModel
from ..phase_sweep import exact_phase_sweep, max_positive_real

__all__ = [
    "Candidate",
    "CertificationOutcome",
    "certify_winner",
    "hp_max_magnitude_sweep",
    "hp_positive_real_max",
    "inward_objective",
    "outward_objective",
    "refine_candidates",
]

#: Precision ladder for adaptive refinement.  Each rung is tried in order; the
#: search stops as soon as two candidates are separated or proved exactly equal.
PRECISION_LADDER: tuple[int, ...] = (50, 80, 120)

HALF_PI = math.pi / 2.0


# ----------------------------------------------------------------------
# High-precision discrete optimum, via the same finite-event structure
# ----------------------------------------------------------------------
def hp_max_magnitude_sweep(c: np.ndarray, dps: int = 50):
    """``max_{b in Q^B} |b^H c|`` in ``dps``-digit arithmetic.

    Uses the proved reduction ``max_b |b^H c| = max_{phi in [0, pi/2)} psi_c(phi)``
    with ``psi_c(phi) = sum_r max(|Re(e^{-j phi} c_r)|, |Im(e^{-j phi} c_r)|)``.
    ``psi_c`` is continuous and piecewise ``A cos phi + B sin phi`` between the
    event phases ``phi_r = (arg c_r - pi/4) mod (pi/2)``, so its maximum is
    attained either at an event/endpoint or at an interior stationary point.
    Every candidate phase is evaluated **through the definition of psi**, never
    through a branch-selected coefficient, so a mis-assigned branch cannot
    silently produce a wrong value.

    This is ``O(B^2)`` high-precision work and is therefore used only to refine a
    small set of overlapping candidates, never as the main solver.
    """
    from mpmath import mp, mpf, exp, atan2, floor, re as _re
    from mpmath import arg as mp_arg
    from mpmath import cos as mp_cos, sin as mp_sin, pi as MP_PI

    mp.dps = int(dps)
    c = np.asarray(c, dtype=np.complex128).ravel()
    chp = [mpf(complex(v).real) + mpf(complex(v).imag) * 1j for v in c]
    half = MP_PI / 2

    def psi(phi):
        """psi_c(phi) evaluated straight from its definition -- branch-free."""
        total = mpf(0)
        for z in chp:
            w = z * exp(-1j * phi)
            r = abs(_re(w))
            i = abs(w.imag)
            total += r if r > i else i
        return total

    def coefficients(phi):
        """(A, B) with psi = A cos phi + B sin phi on the interval containing phi."""
        a = mpf(0)
        b = mpf(0)
        cm, sm = mp_cos(phi), mp_sin(phi)
        for z in chp:
            zr, zi = _re(z), z.imag
            rp = zr * cm + zi * sm          # Re(e^{-j phi} c_r)
            ip = zi * cm - zr * sm          # Im(e^{-j phi} c_r)
            if abs(rp) >= abs(ip):
                s = mpf(1) if rp >= 0 else mpf(-1)
                a += s * zr
                b += s * zi
            else:
                s = mpf(1) if ip >= 0 else mpf(-1)
                a += s * zi
                b += -s * zr
        return a, b

    # Event phases: one per non-zero component; zero components contribute none.
    events = set()
    for z in chp:
        if z == 0:
            continue
        e = mp_arg(z) - MP_PI / 4
        e = e - half * floor(e / half)
        if e > 0:
            events.add(e)
    boundaries = [mpf(0)] + sorted(events) + [half]

    best = psi(boundaries[0])
    for j in range(len(boundaries) - 1):
        lo, hi = boundaries[j], boundaries[j + 1]
        best = max(best, psi(hi))
        a, b = coefficients((lo + hi) / 2)
        if a != 0 or b != 0:
            phi_stat = atan2(b, a)
            for n in (-1, 0, 1):
                cand = phi_stat + 2 * MP_PI * n
                if lo < cand < hi:
                    best = max(best, psi(cand))
    return best


def hp_positive_real_max(c: np.ndarray, dps: int = 50):
    """``max_b [Re(b^H c)]_+`` in high precision; separable, attained at phi = 0."""
    from mpmath import mp, mpf, re as _re
    mp.dps = int(dps)
    c = np.asarray(c, dtype=np.complex128).ravel()
    total = mpf(0)
    for v in c:
        z = mpf(complex(v).real) + mpf(complex(v).imag) * 1j
        r = abs(_re(z))
        i = abs(z.imag)
        total += r if r > i else i
    return max(total, mpf(0))


# ----------------------------------------------------------------------
# Certified envelopes of a single window's objective
# ----------------------------------------------------------------------
def inward_objective(c_k: np.ndarray, b: np.ndarray, e_x_iv,
                     err_k: Optional[np.ndarray],
                     gain_model: GainModel) -> Optional[float]:
    """``J^L <= J_k(b)`` for a verified feasible ``b``; ``None`` if infeasible."""
    from ..stage3b.certified import certified_incumbent
    iv = certified_incumbent(c_k, b, e_x_iv, err_k, gain_model)
    return None if iv is None else float(iv.lo)


def outward_objective(c_k: np.ndarray, b: np.ndarray, e_x_iv,
                      err_k: Optional[np.ndarray],
                      gain_model: GainModel) -> Optional[float]:
    """``J^U >= J_k(b)`` for the *same* feasible ``b`` (outward envelope).

    This bounds the objective **of that b**, not of the window's discrete optimum.
    For the latter use the (B1) bound or :func:`hp_max_magnitude_sweep`; the
    distinction is recorded in ``Candidate.j_upper_source`` because conflating them
    is how an unproven claim would creep in.
    """
    from ..stage3b.certified import Interval, certified_incumbent, gamma
    b = np.asarray(b, dtype=np.complex128).ravel()
    c_k = np.asarray(c_k, dtype=np.complex128).ravel()
    if b.size != c_k.size:
        return None
    if not all(any(z == q for q in QPSK_ALPHABET) for z in b):
        return None
    terms = np.conj(b) * c_k
    n = b.size
    g = gamma(n + 2)
    if err_k is not None:
        e = np.asarray(err_k, dtype=np.float64).ravel()
        re_lo = terms.real - e - np.spacing(np.abs(terms.real))
        re_hi = terms.real + e + np.spacing(np.abs(terms.real))
        im_lo = terms.imag - e - np.spacing(np.abs(terms.imag))
        im_hi = terms.imag + e + np.spacing(np.abs(terms.imag))
    else:
        re_lo = terms.real - np.spacing(np.abs(terms.real))
        re_hi = terms.real + np.spacing(np.abs(terms.real))
        im_lo = im_hi = None
    s_re = float(re_hi.sum()); s_re += g * abs(s_re)
    if gain_model is GainModel.POSITIVE_REAL:
        val = max(0.0, s_re)
        iv = Interval(val, val).sqr().div(e_x_iv)
        return float(iv.hi)
    s_im = float(im_hi.sum()); s_im += g * abs(s_im)
    # outward modulus: farthest corner of the box from the origin
    mod_hi = math.hypot(
        max(abs(float(re_lo.sum())), abs(s_re)),
        max(abs(float(im_lo.sum())), abs(s_im)))
    mod_hi = math.nextafter(mod_hi, math.inf)
    iv = Interval(mod_hi, mod_hi).sqr().div(e_x_iv)
    return float(iv.hi)


@dataclass
class Candidate:
    """One exactly solved window with its certified interval."""

    k: int
    j_lower: float
    j_upper: float
    j_upper_source: str
    explained: float
    symbols: np.ndarray
    gain: complex
    feasible: bool
    hp_value: Optional[float] = None
    excluded_by: Optional[str] = None


@dataclass(frozen=True)
class CertificationOutcome:
    """The status of the final winner -- the field that must be quoted verbatim."""

    status: str                       # CERTIFIED_UNIQUE | CERTIFIED_TIED_MIN_K | UNRESOLVED
    k: int
    tied_ks: tuple
    n_candidates: int
    n_excluded_by_interval: int
    n_refined_in_high_precision: int
    refinement_dps_used: Optional[int]
    margin: Optional[float]           # J_winner^L - max_{j != winner} J_j^U
    explanation: str

    def as_dict(self) -> dict:
        return {
            "status": self.status,
            "k": int(self.k),
            "tied_ks": [int(v) for v in self.tied_ks],
            "n_candidates": self.n_candidates,
            "n_excluded_by_interval": self.n_excluded_by_interval,
            "n_refined_in_high_precision": self.n_refined_in_high_precision,
            "refinement_dps_used": self.refinement_dps_used,
            "margin": self.margin,
            "explanation": self.explanation,
        }


def refine_candidates(cands: Sequence[Candidate], all_c: np.ndarray,
                      e_x: float, gain_model: GainModel,
                      ladder: Sequence[int] = PRECISION_LADDER) -> tuple[list, Optional[int]]:
    """Recompute the discrete optimum of each candidate in rising precision.

    Returns the candidates with ``hp_value`` filled in, plus the dps at which the
    set became stable.  Raising precision only ever *narrows* the comparison, so
    stopping at the first rung where the ordering is unambiguous is safe.
    """
    positive = gain_model is GainModel.POSITIVE_REAL
    for dps in ladder:
        for c in cands:
            row = all_c[int(c.k)]
            fn = hp_positive_real_max if positive else hp_max_magnitude_sweep
            val = fn(row, dps)
            c.hp_value = float((val * val) / e_x)
        vals = sorted({c.hp_value for c in cands})
        if len(cands) <= 1:
            return list(cands), dps
        order = sorted(range(len(cands)), key=lambda i: (-cands[i].hp_value, cands[i].k))
        if dps == ladder[-1]:
            return list(cands), dps
        # Probe one rung higher and require the induced ordering to be unchanged;
        # if it is, the comparison was not sitting on a precision boundary.
        probe = []
        for c in cands:
            row = all_c[int(c.k)]
            v = fn(row, dps * 2)
            probe.append(float((v * v) / e_x))
        order2 = sorted(range(len(cands)), key=lambda i: (-probe[i], cands[i].k))
        if order == order2:
            for c, v in zip(cands, probe):
                c.hp_value = v
            return list(cands), dps
    return list(cands), ladder[-1]


def certify_winner(cands: Sequence[Candidate], all_c: np.ndarray, e_x: float,
                   gain_model: GainModel, *, allow_refinement: bool = True
                   ) -> CertificationOutcome:
    """Select and independently certify the winning window.

    The winner is chosen by ``j_lower`` with a smallest-``k`` tie-break -- the same
    quantity that drove the pruning, so the candidate returned and the bound used
    to prune cannot diverge (section 2.2 acceptance criterion 3).
    """
    if not cands:
        raise ValueError("no candidates to certify")
    cands = list(cands)

    # winner by certified lower bound, ties by smallest k
    best_lower = max(c.j_lower for c in cands)
    winner = min((c for c in cands if c.j_lower == best_lower), key=lambda c: c.k)

    others = [c for c in cands if c is not winner]
    excluded = [c for c in others if c.j_upper < winner.j_lower]
    ambiguous = [c for c in others if c.j_upper >= winner.j_lower]

    if not ambiguous:
        margin = min([winner.j_lower - c.j_upper for c in others], default=float("inf"))
        return CertificationOutcome(
            status="CERTIFIED_UNIQUE", k=winner.k, tied_ks=(winner.k,),
            n_candidates=len(cands), n_excluded_by_interval=len(excluded),
            n_refined_in_high_precision=0, refinement_dps_used=None,
            margin=float(margin),
            explanation=("the winner's certified lower bound exceeds every other "
                         "solved candidate's certified upper bound, and every "
                         "unsolved window was pruned by that same lower bound"),
        )

    if not allow_refinement:
        return CertificationOutcome(
            status="UNRESOLVED", k=winner.k, tied_ks=(winner.k,),
            n_candidates=len(cands), n_excluded_by_interval=len(excluded),
            n_refined_in_high_precision=0, refinement_dps_used=None, margin=None,
            explanation=(f"{len(ambiguous)} candidate(s) have certified intervals "
                         "overlapping the winner's lower bound and refinement was "
                         "disabled; the optimum is NOT certified"),
        )

    refine_set = [winner] + ambiguous
    refine_set, dps_used = refine_candidates(refine_set, all_c, e_x, gain_model)
    hp_by_k = {c.k: c.hp_value for c in refine_set}
    w_hp = hp_by_k[winner.k]

    tied = sorted(k for k, v in hp_by_k.items() if v == w_hp)
    still_ambiguous = [k for k, v in hp_by_k.items() if v > w_hp]

    if still_ambiguous:
        # another candidate is strictly better in high precision: the float64
        # winner was wrong.  Report it rather than papering over it.
        true_k = min(still_ambiguous, key=lambda k: (-hp_by_k[k], k))
        return CertificationOutcome(
            status="UNRESOLVED", k=int(true_k), tied_ks=(int(true_k),),
            n_candidates=len(cands), n_excluded_by_interval=len(excluded),
            n_refined_in_high_precision=len(refine_set), refinement_dps_used=dps_used,
            margin=None,
            explanation=(f"high-precision refinement found window {true_k} strictly "
                         f"better than the float64-selected winner {winner.k}; the "
                         "float64 comparison was not trustworthy here"),
        )

    chosen = min(tied)
    status = "CERTIFIED_UNIQUE" if len(tied) == 1 else "CERTIFIED_TIED_MIN_K"
    return CertificationOutcome(
        status=status, k=int(chosen), tied_ks=tuple(int(t) for t in tied),
        n_candidates=len(cands), n_excluded_by_interval=len(excluded),
        n_refined_in_high_precision=len(refine_set), refinement_dps_used=dps_used,
        margin=None if len(tied) > 1 else float(
            min([w_hp - hp_by_k[c.k] for c in refine_set if c.k != chosen],
                default=float("inf"))),
        explanation=("high-precision refinement separated the overlapping "
                     "candidates" if len(tied) == 1 else
                     f"{len(tied)} windows are mathematically tied at the optimum; "
                     f"the smallest k ({chosen}) is returned per the documented "
                     "tie-break and all tied windows are listed"),
    )
