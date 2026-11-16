"""Exact QPSK phase sweep: ``max_{b in Q^B} |b^H c|`` in ``O(B log B)``.

Problem
-------
For a fixed window ``k`` the profile likelihood reduces (see
``profile_likelihood.py``) to maximising ``|b^H c_k|`` over the discrete set
``Q^B``, ``Q = {1, j, -1, -j}``.  Brute force costs ``4^B``.

Reduction to a one-dimensional phase search
-------------------------------------------
Using ``|z| = max_{phi in [0, 2pi)} Re(e^{-j phi} z)`` and the fact that a
maximum over a finite set commutes with a maximum over a compact interval,

    max_{b in Q^B} |b^H c|
      = max_b max_phi Re( e^{-j phi} sum_r conj(b_r) c_r )
      = max_phi max_b sum_r Re( e^{-j phi} conj(b_r) c_r )
      = max_phi sum_r max_{q in Q} Re( e^{-j phi} conj(q) c_r )
      = max_phi psi_c(phi),

    psi_c(phi) = sum_r max( |Re(e^{-j phi} c_r)| , |Im(e^{-j phi} c_r)| ).

The last step holds because at fixed ``phi`` the terms are separable in ``r``:
``conj(q)`` runs over ``{1, -j, -1, j}``, so
``max_q Re(e^{-j phi} conj(q) c_r) = max(|Re z_r|, |Im z_r|)`` with
``z_r = e^{-j phi} c_r``.

Equality is attained: if ``phi*`` maximises ``psi_c`` and ``b*`` maximises the
inner separable problem at ``phi*``, then

    |b*^H c| >= Re(e^{-j phi*} b*^H c) = psi_c(phi*) >= max_b |b^H c| >= |b*^H c|,

so all inequalities are equalities, ``|b*^H c| = psi_c(phi*) = max_b |b^H c|``
and ``b*^H c = psi_c(phi*) e^{j phi*}``.  Consequently the gain follows as
``g* = psi_c(phi*) e^{j phi*} / E_x`` without any further search.

Four-fold symmetry
------------------
``psi_c(phi + pi/2) = psi_c(phi)`` because ``e^{-j(phi+pi/2)} c = -j e^{-j phi} c``
swaps ``|Re|`` and ``|Im|``.  It therefore suffices to search the closed segment
``phi in [0, pi/2]`` (searched as a *segment*, not as a circle: the individual
functions ``Re(e^{-j phi} c_r)`` and ``Im(e^{-j phi} c_r)`` have period ``2 pi``,
only ``psi_c`` has period ``pi/2``).

Finite event set and the piecewise-sinusoid structure
-----------------------------------------------------
Write ``c_r = p_r + j q_r = rho_r e^{j alpha_r}`` and ``u_r = alpha_r - phi``:

    R_r(phi) := Re(e^{-j phi} c_r) = rho_r cos(u_r) = p_r cos(phi) + q_r sin(phi)
    I_r(phi) := Im(e^{-j phi} c_r) = rho_r sin(u_r) = q_r cos(phi) - p_r sin(phi)

The branch of component ``r`` switches exactly where ``|R_r| = |I_r|``, i.e.
where ``|cos u_r| = |sin u_r|``, i.e. ``u_r = pi/4 (mod pi/2)``, i.e.

    phi = alpha_r - pi/4   (mod pi/2).                              (event)

So **each non-zero component contributes exactly one event in ``[0, pi/2)``**,
giving at most ``B`` events; ``rho_r = 0`` contributes none (its term is
identically zero and no branch exists).

Between two consecutive events the branch of every component is fixed, and on
that open interval the chosen branch has a *fixed sign*: the branch ``|R_r|`` is
active exactly when ``u_r`` lies within ``pi/4`` of a multiple of ``pi``, where
``cos u_r`` cannot vanish; likewise ``|I_r|`` is active where ``sin u_r`` cannot
vanish.  Hence on every interval

    psi_c(phi) = A cos(phi) + Bcoef sin(phi)

with interval-constant coefficients

    component uses  +R_r : (a_r, b_r) = (+p_r, +q_r)
    component uses  -R_r : (a_r, b_r) = (-p_r, -q_r)
    component uses  +I_r : (a_r, b_r) = (+q_r, -p_r)
    component uses  -I_r : (a_r, b_r) = (-q_r, +p_r)

and ``A = sum_r a_r``, ``Bcoef = sum_r b_r``.  On ``[lo, hi]``

    max (A cos phi + Bcoef sin phi) = hypot(A, Bcoef)   if psi0 in [lo, hi],
                                      else max at the endpoints,
    psi0 = atan2(Bcoef, A).

Because the interval length is at most ``pi/2 < 2 pi``, at most one translate
``psi0 + 2 pi n`` can fall inside it.  Evaluating every interval endpoint and
every interior stationary point therefore yields the **exact global maximum**.

Complexity
----------
``B`` events are computed in ``O(B)``, sorted in ``O(B log B)``, and the
coefficients are updated *incrementally* across each event in ``O(1)`` (only the
components whose event is being crossed change).  The scan over at most ``B+1``
intervals with ``O(1)`` work each is ``O(B)``.  Symbol recovery at ``phi*`` and
the constant-size numerical polish are ``O(B)``.  Total: **``O(B log B)``,
dominated by the sort** -- no ``phi`` grid, no iteration, no ``4^B`` term.
The returned counters (``n_events``, ``n_intervals``) make this auditable; the
per-interval cost is independent of ``B``.

Determinism and ties
--------------------
* alphabet order is ``(1, j, -1, -j)``; ``np.argmax`` returns the *first*
  maximum, so a component tie resolves to the earliest alphabet point;
* a zero component (``c_r = 0``) has all four scores equal to ``0`` and
  therefore resolves to ``b_r = 1``;
* among phase maximisers the **smallest ``phi``** is selected (intervals are
  scanned in increasing order and the best value is replaced only on a strict
  improvement);
* no tolerance is used anywhere in the branch/event logic, so the result is a
  deterministic function of the input bits.

Global phase gauge (complex gain only)
--------------------------------------
The model is invariant under ``b -> q b``, ``g -> g / q`` for ``q in Q``.  The
canonical gauge ``b_1 = 1`` is applied with ``q = conj(b_1)``:

    b_gauge = conj(b_1) * b,     g_gauge = g / q = g * b_1,

which leaves the reconstructed signal unchanged because
``g_gauge * b_gauge = g * b``.  A global QPSK rotation is *not* a symbol error.
The positive-real gain model admits no such gauge and must not use it.
"""
from __future__ import annotations

import itertools
from dataclasses import dataclass
from typing import Optional

import numpy as np

from .model import QPSK_ALPHABET

__all__ = [
    "PhaseSweepResult",
    "PositiveRealResult",
    "apply_gauge",
    "brute_force_max_positive_real",
    "brute_force_max_qpsk_magnitude",
    "brute_force_optimal_set",
    "component_coefficients",
    "exact_phase_sweep",
    "interval_coefficients",
    "max_positive_real",
    "objective",
    "recover_symbols",
    "snap_to_qpsk",
    "switch_points",
    "switch_points_with_owners",
]

HALF_PI = 0.5 * np.pi


# ----------------------------------------------------------------------
# Direct (reference) evaluation of the phase objective
# ----------------------------------------------------------------------
def objective(c: np.ndarray, phi: float) -> float:
    """``psi_c(phi) = sum_r max(|Re(e^{-j phi} c_r)|, |Im(e^{-j phi} c_r)|)``.

    Direct ``O(B)`` evaluation; this is the quantity the sweep maximises and the
    reference against which the piecewise-sinusoid representation is checked.
    """
    z = np.asarray(c, dtype=np.complex128) * np.exp(-1j * float(phi))
    return float(np.sum(np.maximum(np.abs(z.real), np.abs(z.imag))))


def switch_points_with_owners(c: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Event phases sorted ascending, together with the owning component index.

    Returns ``(events, owners)`` with ``events[i]`` the unique branch-switch
    phase of component ``owners[i]`` inside ``[0, pi/2)``.  Exactly one event per
    non-zero component; zero components contribute no event because their
    objective term is identically zero.
    """
    c = np.asarray(c, dtype=np.complex128).ravel()
    nonzero = np.abs(c) > 0.0
    owners = np.flatnonzero(nonzero)
    if owners.size == 0:
        return np.empty(0), owners
    alpha = np.angle(c[owners])
    events = np.mod(alpha - 0.25 * np.pi, HALF_PI)
    events = np.where(events >= HALF_PI, 0.0, events)  # defensive: np.mod range
    order = np.argsort(events, kind="stable")
    return events[order], owners[order]


def switch_points(c: np.ndarray) -> np.ndarray:
    """Sorted event phases ``phi_r = (alpha_r - pi/4) mod (pi/2)`` for ``c_r != 0``."""
    return switch_points_with_owners(c)[0]


def component_coefficients(c: np.ndarray, phi: float) -> tuple[np.ndarray, np.ndarray]:
    """Per-component sinusoid coefficients valid in a neighbourhood of ``phi``.

    Returns ``(a, bcoef)`` such that
    ``max(|Re(e^{-j phi} c_r)|, |Im(e^{-j phi} c_r)|) = a_r cos(phi) + b_r sin(phi)``
    for all ``phi`` in the interval containing ``phi`` on which no component
    switches branch.  ``phi`` must not be an event point of the interval whose
    coefficients are wanted; pass an interval midpoint.
    """
    c = np.asarray(c, dtype=np.complex128).ravel()
    p, q = c.real, c.imag
    cosf, sinf = np.cos(phi), np.sin(phi)
    real_part = p * cosf + q * sinf          # R_r(phi)
    imag_part = q * cosf - p * sinf          # I_r(phi)
    use_real = np.abs(real_part) >= np.abs(imag_part)
    sign_real = np.where(real_part < 0.0, -1.0, 1.0)
    sign_imag = np.where(imag_part < 0.0, -1.0, 1.0)
    a = np.where(use_real, sign_real * p, sign_imag * q)
    bcoef = np.where(use_real, sign_real * q, -sign_imag * p)
    return a, bcoef


def interval_coefficients(c: np.ndarray, phi_mid: float) -> tuple[float, float]:
    """``(A, Bcoef)`` with ``psi_c(phi) = A cos phi + Bcoef sin phi`` near ``phi_mid``."""
    a, bcoef = component_coefficients(c, phi_mid)
    return float(a.sum()), float(bcoef.sum())


# ----------------------------------------------------------------------
# Symbol recovery and gauge
# ----------------------------------------------------------------------
def recover_symbols(c: np.ndarray, phi: float) -> np.ndarray:
    """``b_r = argmax_{q in Q} Re(e^{-j phi} conj(q) c_r)``, deterministic.

    With ``z_r = e^{-j phi} c_r = R + jI`` the four candidate scores are

        q =  1 -> Re( conj(1) z) = +R
        q =  j -> Re( conj(j) z) = +I
        q = -1 -> Re(conj(-1) z) = -R
        q = -j -> Re(conj(-j) z) = -I

    i.e. ``[R, I, -R, -I]`` in the canonical alphabet order ``(1, j, -1, -j)``.
    ``np.argmax`` returns the first maximum, which fixes every tie (including
    ``c_r = 0``, where all four scores are ``0`` and ``b_r = 1`` is chosen).
    """
    z = np.asarray(c, dtype=np.complex128).ravel() * np.exp(-1j * float(phi))
    real_part, imag_part = z.real, z.imag
    scores = np.stack([real_part, imag_part, -real_part, -imag_part], axis=0)
    return QPSK_ALPHABET[np.argmax(scores, axis=0)]


def snap_to_qpsk(values: np.ndarray) -> np.ndarray:
    """Deterministically map complex values to the alphabet point maximising
    ``Re(conj(q) v)``; exact alphabet points are reproduced bit-exactly."""
    v = np.asarray(values, dtype=np.complex128)
    scores = np.stack([v.real, v.imag, -v.real, -v.imag], axis=0)
    return QPSK_ALPHABET[np.argmax(scores, axis=0)]


def apply_gauge(b: np.ndarray, g: Optional[complex] = None) -> tuple[np.ndarray, Optional[complex]]:
    """Apply the canonical gauge ``b_1 = 1`` and co-rotate the gain.

    ``q = conj(b_0)``; ``b_gauge = q * b`` and ``g_gauge = g / q = g * b_0``, so
    ``g_gauge * b_gauge = g * b`` and the reconstructed signal is unchanged.
    Must **not** be used for the positive-real gain model.
    """
    b = np.asarray(b, dtype=np.complex128).ravel()
    if b.size == 0:
        raise ValueError("gauge needs at least one symbol")
    q = np.conj(b[0])
    b_gauge = snap_to_qpsk(q * b)
    if g is None:
        return b_gauge, None
    return b_gauge, complex(g) * complex(b[0])


# ----------------------------------------------------------------------
# The exact sweep
# ----------------------------------------------------------------------
@dataclass(frozen=True)
class PhaseSweepResult:
    """Result of the exact complex-gain QPSK phase sweep for one ``c``."""

    value: float
    """``max_{b in Q^B} |b^H c|``, evaluated as ``|b*^H c|`` (always attainable)."""

    upper_bound: float
    """Maximum of the piecewise sinusoid; equals ``value`` up to rounding."""

    phi: float
    """Phase in ``[0, pi/2]`` at which ``symbols`` were recovered.

    Chosen as the smallest candidate phase whose *attainable* objective
    ``|recover_symbols(c, phi)^H c|`` reaches ``value``.  Note that ``phi``
    need not equal ``arg(inner)``: the attainable objective at a candidate
    phase can exceed ``psi_c(phi)`` there, so ``phi`` is the recovery phase,
    while ``arg(inner)`` is a phase at which the piecewise sinusoid ``psi_c``
    itself attains its global maximum.
    """

    inner: complex
    """``b*^H c``, satisfying exactly ``|inner| = value``.

    The verified relations are

        Re(exp(-1j*phi) * inner) = psi_c(phi),
        psi_c(arg(inner))        = value = max_phi psi_c(phi),

    i.e. ``arg(inner)`` is a genuine maximiser of the piecewise sinusoid.
    ``inner = value * exp(1j*phi)`` holds only when ``phi == arg(inner)``,
    which is *not* guaranteed -- do not rely on it.
    """

    symbols: np.ndarray
    """``b*`` as recovered at ``phi*``, before gauge fixing."""

    symbols_gauge: np.ndarray
    """``b*`` with ``b_1 = 1`` (canonical gauge)."""

    gauge_rotation: complex
    """``q = conj(b*_1)`` with ``symbols_gauge = q * symbols``."""

    n_events: int
    n_intervals: int
    n_zero_components: int
    n_branch_ties: int

    def gain(self, e_x: float) -> complex:
        """Closed-form complex gain ``g* = b*^H c / E_x`` (ungauged)."""
        return self.inner / float(e_x)

    def gauged_gain(self, e_x: float) -> complex:
        """Gain co-rotated with the gauge, ``g_gauge = g * b*_1``.

        ``g_gauge * symbols_gauge == g * symbols`` elementwise, so the
        reconstructed signal ``g A_k b`` is unchanged.
        """
        return self.gain(e_x) * complex(self.symbols[0])


def _candidates_scan(c: np.ndarray, boundaries: np.ndarray,
                     event_owner: list[np.ndarray]) -> tuple[float, float]:
    """Incremental ``O(B)`` scan of all intervals; returns ``(best_value, best_phi)``.

    ``boundaries`` is strictly increasing, so every interval is non-degenerate.
    The per-component coefficients ``(a_r, b_r)`` are computed once for the
    first interval midpoint and then updated only for the components whose event
    is being crossed, i.e. ``O(1)`` amortised per event.
    """
    best_value = -np.inf
    best_phi = 0.0
    a_coef = b_coef = None
    A = Bcoef = 0.0

    for j in range(len(boundaries) - 1):
        lo, hi = float(boundaries[j]), float(boundaries[j + 1])
        mid = 0.5 * (lo + hi)
        if a_coef is None:
            a_coef, b_coef = component_coefficients(c, mid)
            A, Bcoef = float(a_coef.sum()), float(b_coef.sum())
        else:
            owners = event_owner[j]          # components switching at `lo`
            if owners.size:
                a_new, b_new = component_coefficients(c[owners], mid)
                A += float(a_new.sum()) - float(a_coef[owners].sum())
                Bcoef += float(b_new.sum()) - float(b_coef[owners].sum())
                a_coef[owners] = a_new
                b_coef[owners] = b_new

        # Endpoint candidates (O(1) each, from the interval representation).
        for phi_end in (lo, hi):
            value_end = A * np.cos(phi_end) + Bcoef * np.sin(phi_end)
            if value_end > best_value:       # strict -> smallest phi wins ties
                best_value, best_phi = float(value_end), phi_end

        # Interior stationary point of A cos(phi) + Bcoef sin(phi).
        amplitude = float(np.hypot(A, Bcoef))
        psi0 = float(np.arctan2(Bcoef, A))
        for n in (-1, 0, 1):
            phi_stat = psi0 + 2.0 * np.pi * n
            if lo < phi_stat < hi and amplitude > best_value:
                best_value, best_phi = amplitude, phi_stat

    return best_value, best_phi


def exact_phase_sweep(c: np.ndarray, *, polish: bool = True) -> PhaseSweepResult:
    """Exact global solution of ``max_{b in Q^B} |b^H c|`` for complex gain.

    ``polish`` re-evaluates the *attainable* objective ``|b^H c|`` at ``phi*``
    and at a constant number of neighbouring candidate phases and keeps the
    best.  It is numerical insurance only: it can never decrease the achieved
    value, it is deterministic, and it does not change the ``O(B log B)`` cost.
    """
    c = np.asarray(c, dtype=np.complex128).ravel()
    if c.size == 0:
        raise ValueError("c must contain at least one block correlation")

    events_sorted, owners_sorted = switch_points_with_owners(c)
    n_zero = int(c.size - owners_sorted.size)

    # Events exactly at 0 coincide with the left endpoint of the search segment;
    # keeping them would create a zero-length interval without changing any
    # branch on (0, pi/2), so they are represented by the boundary 0 alone.
    interior = events_sorted > 0.0
    events_sorted, owners_sorted = events_sorted[interior], owners_sorted[interior]
    unique_events, counts = np.unique(events_sorted, return_counts=True)
    owner_lists = np.split(owners_sorted, np.cumsum(counts)[:-1]) if unique_events.size else []

    boundaries = np.concatenate(([0.0], unique_events, [HALF_PI]))
    event_owner: list[np.ndarray] = [np.empty(0, dtype=np.intp)]
    event_owner.extend(np.asarray(o, dtype=np.intp) for o in owner_lists)

    upper_bound, phi = _candidates_scan(c, boundaries, event_owner)
    n_intervals = len(boundaries) - 1

    candidate_phis = [float(phi)]
    if polish:
        idx = int(np.searchsorted(boundaries, phi))
        for j in (idx - 1, idx, idx + 1):
            if 0 <= j < len(boundaries):
                candidate_phis.append(float(boundaries[j]))
        candidate_phis.extend([0.0, float(HALF_PI)])

    best_value = -np.inf
    best_phi = float(phi)
    best_b = recover_symbols(c, phi)
    seen: set[float] = set()
    for candidate in candidate_phis:
        if candidate in seen:
            continue
        seen.add(candidate)
        b_try = recover_symbols(c, candidate)
        value_try = float(abs(np.vdot(b_try, c)))
        # strict improvement keeps the smallest phi among equal maximisers
        if value_try > best_value or (value_try == best_value and candidate < best_phi):
            best_value, best_phi, best_b = value_try, candidate, b_try

    b_gauge, _ = apply_gauge(best_b, None)
    z = c * np.exp(-1j * best_phi)
    n_ties = int(np.count_nonzero(np.abs(z.real) == np.abs(z.imag)))

    return PhaseSweepResult(
        value=best_value,
        upper_bound=float(upper_bound),
        phi=best_phi,
        inner=complex(np.vdot(best_b, c)),
        symbols=best_b,
        symbols_gauge=b_gauge,
        gauge_rotation=complex(np.conj(best_b[0])),
        n_events=int(unique_events.size),
        n_intervals=n_intervals,
        n_zero_components=n_zero,
        n_branch_ties=n_ties,
    )


# ----------------------------------------------------------------------
# Positive-real gain: closed form, no phase search
# ----------------------------------------------------------------------
@dataclass(frozen=True)
class PositiveRealResult:
    """Exact solution of ``max_{b in Q^B} [Re(b^H c)]_+`` (``g in R_{>=0}``)."""

    value: float
    """``max_b [Re(b^H c)]_+ = sum_r max(|Re c_r|, |Im c_r|)`` (non-negative)."""

    symbols: np.ndarray
    """``b*`` -- uniquely determined up to zero components; **no gauge** applied."""


def max_positive_real(c: np.ndarray) -> PositiveRealResult:
    """Exact per-coordinate solution for a positive-real gain.

    ``Re(b^H c) = sum_r Re(conj(b_r) c_r)`` and the terms are separable, so

        max_b Re(b^H c) = sum_r max(|Re c_r|, |Im c_r|) = psi_c(0),

    which is non-negative; therefore ``max_b [Re(b^H c)]_+`` equals the same sum
    and the positive part is only active in the degenerate all-zero case.  No
    unknown common phase exists (the gain phase is pinned to ``0``), so there is
    no four-fold ambiguity and **no ``b_1 = 1`` gauge**.
    """
    c = np.asarray(c, dtype=np.complex128).ravel()
    if c.size == 0:
        raise ValueError("c must contain at least one block correlation")
    b = recover_symbols(c, 0.0)
    value = float(max(np.real(np.vdot(b, c)), 0.0))
    return PositiveRealResult(value=value, symbols=b)


# ----------------------------------------------------------------------
# Brute-force references (validation only -- exponential by design)
# ----------------------------------------------------------------------
def brute_force_max_qpsk_magnitude(c: np.ndarray) -> tuple[float, np.ndarray]:
    """Exhaustive ``max_{b in Q^B} |b^H c|`` over all ``4^B`` sequences.

    Reference implementation for the tests; ties resolve to the
    lexicographically first index tuple because the comparison is strict ``>``.
    """
    c = np.asarray(c, dtype=np.complex128).ravel()
    n_blocks = c.size
    best_value = -np.inf
    best_b = np.ones(n_blocks, dtype=np.complex128)
    for indices in itertools.product(range(QPSK_ALPHABET.size), repeat=n_blocks):
        b = QPSK_ALPHABET[list(indices)]
        value = float(abs(np.vdot(b, c)))
        if value > best_value:
            best_value, best_b = value, b
    return best_value, best_b


def brute_force_max_positive_real(c: np.ndarray) -> tuple[float, np.ndarray]:
    """Exhaustive ``max_{b in Q^B} [Re(b^H c)]_+`` over all ``4^B`` sequences."""
    c = np.asarray(c, dtype=np.complex128).ravel()
    n_blocks = c.size
    best_value = -np.inf
    best_b = np.ones(n_blocks, dtype=np.complex128)
    for indices in itertools.product(range(QPSK_ALPHABET.size), repeat=n_blocks):
        b = QPSK_ALPHABET[list(indices)]
        value = float(max(np.vdot(b, c).real, 0.0))
        if value > best_value:
            best_value, best_b = value, b
    return best_value, best_b


def brute_force_optimal_set(c: np.ndarray, tol: float = 1e-12) -> list[np.ndarray]:
    """All ``b`` whose ``|b^H c|`` is within ``tol`` of the brute-force maximum.

    Used to build test cases with a *deliberately non-unique* optimum and to
    check that the sweep returns a member of the optimal set.
    """
    c = np.asarray(c, dtype=np.complex128).ravel()
    values = []
    vectors = []
    for indices in itertools.product(range(QPSK_ALPHABET.size), repeat=c.size):
        b = QPSK_ALPHABET[list(indices)]
        values.append(float(abs(np.vdot(b, c))))
        vectors.append(b)
    best = max(values)
    return [v for v, val in zip(vectors, values) if best - val <= tol]
