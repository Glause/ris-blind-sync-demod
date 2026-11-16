"""Fair segmented re-parameterisation of the production LS-EXPP-I baseline.

Why this module exists
----------------------
Stage 2 (task section 8) asks for the current ``LS-EXPP-I`` as one of the
compared methods, but warns explicitly: *do not treat a mismatched per-sample
demodulator as a fair baseline for the segmented model*.  The production solver
(:func:`ris_blind_sync.solver.core.ls_expp_i`, read-only here) optimises a
length-``M`` complex vector ``m`` with a *sample-level* TV term, while the
physical model of this research line is piecewise constant, ``m = S b`` with
``B`` degrees of freedom and ``B << M``.  Handing it ``M`` free variables lets
it fit noise inside each block and its TV term penalises within-block noise
rather than genuine block transitions, so a direct comparison would measure
the mismatch, not the algorithm.

The fix is not to weaken the baseline but to *pull it back exactly* onto the
segmented model and keep every algorithmic choice identical.

The production objective
------------------------
On an extracted window ``y_ext = P_k^H y`` in ``C^M``, with ``X = diag(x)``,

    min_{m in P4^M}  (1/2)||y_ext - g X m||^2
                   + (alpha/2)||D_M m||^2
                   - (penalty/2)||m||^2

where ``P4`` is the QPSK convex hull (a square rotated by 45 degrees with
half-width ``sqrt(2)/2``), ``g`` is refreshed in closed form between outer
passes, ``penalty`` follows the homotopy ``linspace(-1, 5, inner) * curvature/2
- 1``, the projected-gradient step is ``1/(curvature + |penalty|)`` and
``curvature = |g|^2 max|x|^2 + 4 alpha``.  Gradients in the production code are
real-coordinate gradients, i.e. ``2 dF/dm*``; this module keeps that convention.

Exact pullback under ``m = S b``
--------------------------------
1. Data term.  With ``A = X S`` in ``C^{M x B}`` the block supports are
   disjoint, so ``A^H A = S^H X^H X S = diag(d)`` with
   ``d_r = sum_{i in block r} |x_i|^2`` (Stage 1 ``block_energies``), and
   ``A^H y_ext = S^H X^H P_k^H y = c`` (Stage 1 ``block_correlations_at``).
   Hence

       (1/2)||y_ext - g A b||^2
         = const - Re(conj(g) b^H c) + (1/2)|g|^2 sum_r d_r |b_r|^2 .

2. TV term.  ``||D_M S b||^2 = ||D_b b||^2`` exactly -- within-block
   differences vanish and each boundary is crossed once, independently of the
   block lengths (Stage 1 ``sampled_difference_identity``, violation ``0.0``).

3. Polarisation term.  ``||m||^2 = ||S b||^2 = sum_r q_r |b_r|^2``, i.e. the
   EXPP push towards unit modulus acquires the *block-length* weights ``q_r``.
   This weighting is not a design choice: it is what ``||S b||^2`` is.

So the pulled-back objective over ``b in P4^B`` is

    F(b) = -Re(conj(g) b^H c) + (1/2)|g|^2 sum_r d_r |b_r|^2
           + (alpha/2)||D_b b||^2 - (penalty/2) sum_r q_r |b_r|^2

with real-coordinate gradient

    grad F = -conj(g) c + |g|^2 (d * b) + alpha D_b^H D_b b - penalty (q * b)

and the same closed-form gain update, now in block terms:

    complex gain:        g = b^H c / sum_r d_r |b_r|^2
    positive-real gain:  g = [Re(b^H c)]_+ / sum_r d_r |b_r|^2

The denominator is exactly the production ``<m, |x|^2 m>`` pulled back.

Step size.  The Hessian is ``|g|^2 diag(d) + alpha D_b^H D_b - penalty diag(q)``
and ``lambda_max(D_b^H D_b) = 4 cos^2(pi/(2B)) < 4``, so

    curvature = |g|^2 max_r d_r + 4 alpha
    step      = 1 / (curvature + |penalty| max_r q_r + eps)

which reduces term-for-term to the production formula in the degenerate
per-sample case ``d_r = |x_i|^2``, ``q_r = 1``.

What is held fixed versus what changes
--------------------------------------
Unchanged: homotopy schedule, ``alpha`` value, diamond projection, outer and
inner iteration counts, when ``g`` is refreshed, the fourth-power phase
initialisation rule, the hard-decision rule.  Changed: the variable dimension
``M -> B`` and the ``d``/``q`` weights that the pullback necessarily produces.
That is what makes the comparison fair -- same algorithm family, same
hyper-parameters, same objective, correct parameterisation.

The per-sample solver is still exposed (:func:`per_sample_ls_expp_i`) so the
report can show the mismatch quantitatively, but it is labelled as such and is
never presented as the fair baseline.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from time import perf_counter
from typing import Optional, Sequence

import numpy as np

from .model import (
    GainModel,
    QPSK_ALPHABET,
    block_correlations_at,
    block_energies,
    extract_window,
)
from .phase_sweep import snap_to_qpsk
from .prior_alpha import LEGACY_ALPHA_TV, transition_cost
from .segmentation import Segmentation, block_difference_operator, expand_symbols

__all__ = [
    "PerSampleLSExppResult",
    "SegmentedLSExppResult",
    "dense_per_sample_objective",
    "diamond_project",
    "expand_to_samples",
    "per_sample_ls_expp_i",
    "pullback_gradient",
    "pullback_objective",
    "segmented_ls_expp_i",
    "segmented_sign_init",
]

#: Same ``1e-8`` guard the production solver uses in its gain denominator.
_EPS = 1e-8

#: Diamond (rotated-box) half-width of the QPSK convex hull P4.
_BOUND = np.sqrt(2.0) / 2.0

_ROTATE = np.exp(1j * np.pi / 4)
_INVERSE_ROTATE = np.exp(-1j * np.pi / 4)


# ----------------------------------------------------------------------
# Geometry of the QPSK convex hull
# ----------------------------------------------------------------------
def diamond_project(b: np.ndarray) -> np.ndarray:
    """Euclidean projection onto ``P4`` -- bit-identical to the production code.

    ``P4 = {z : |Re(e^{j pi/4} z)| <= sqrt(2)/2, |Im(e^{j pi/4} z)| <= sqrt(2)/2}``
    is the unit-modulus QPSK alphabet's convex hull: rotate by 45 degrees, clip
    each coordinate to ``[-sqrt(2)/2, sqrt(2)/2]``, rotate back.

    The property that matters here is *bit-identity with the production solver*,
    because a baseline is only fair if its geometry is literally the same; that
    is verified against ``ris_blind_sync.solver.core`` in the test suite.

    Note what is **not** exact: the rotate/clip/rotate-back round trip costs one
    ulp, so an alphabet point comes back as ``q + O(2^-52)`` rather than ``q``
    bit-for-bit, and the projected coordinate can overshoot ``sqrt(2)/2`` by one
    ulp.  Both residuals are inherited from the production code and are measured
    (``<= 2.3e-16``) rather than assumed away.  They are harmless because the
    solver's output goes through ``snap_to_qpsk``, which has a margin of order 1.
    """
    b = np.asarray(b, dtype=np.complex128)
    rotated = _ROTATE * b
    clipped = (np.clip(rotated.real, -_BOUND, _BOUND)
               + 1j * np.clip(rotated.imag, -_BOUND, _BOUND))
    return _INVERSE_ROTATE * clipped


def segmented_sign_init(c: np.ndarray) -> np.ndarray:
    """Block-level counterpart of the production ``m_sign_init``.

    The production rule dechirps the window, estimates one global phase from the
    fourth power, rotates and takes ``sign(Re) + j sign(Im)`` sample by sample.
    The pulled-back rule does exactly the same on the *block sufficient
    statistics* ``c`` (the only way the segmented solver is allowed to see the
    data): ``phi_0 = angle(sum_r c_r^4)/4``, then the sign of ``e^{-j phi_0} c``.
    Zero coordinates map to ``+1``, matching the production tie rule.
    """
    c = np.asarray(c, dtype=np.complex128).ravel()
    if c.size == 0:
        raise ValueError("c must contain at least one block correlation")
    fourth_power = float(np.angle(np.sum(c ** 4))) / 4.0
    rotated = c * np.exp(-1j * fourth_power)
    estimate = np.sign(rotated.real) + 1j * np.sign(rotated.imag)
    estimate[(estimate.real == 0) & (estimate.imag == 0)] = 1.0 + 1.0j
    return estimate.astype(np.complex128)


# ----------------------------------------------------------------------
# The pulled-back objective and its gradient
# ----------------------------------------------------------------------
def pullback_objective(b: np.ndarray, c: np.ndarray, d: np.ndarray, q: np.ndarray,
                       gain: complex, alpha: float, penalty: float) -> float:
    """``F(b)`` of the module docstring, evaluated explicitly (no shortcuts).

    Deliberately written out term by term so that tests can compare it against a
    dense recomputation of the *original* per-sample objective at ``m = S b``.
    The two differ only by the constant ``(1/2)||y_ext||^2``, which neither the
    solver nor any ranking depends on:

        dense_per_sample_objective(S b, ...) == pullback_objective(b, ...) + ||y_ext||^2/2
    """
    b = np.asarray(b, dtype=np.complex128).ravel()
    c = np.asarray(c, dtype=np.complex128).ravel()
    d = np.asarray(d, dtype=np.float64).ravel()
    q = np.asarray(q, dtype=np.float64).ravel()
    data = (-float(np.real(np.conj(gain) * np.vdot(b, c)))
            + 0.5 * float(abs(gain) ** 2) * float(np.sum(d * np.abs(b) ** 2)))
    tv = 0.5 * float(alpha) * transition_cost(b)
    polarisation = -0.5 * float(penalty) * float(np.sum(q * np.abs(b) ** 2))
    return data + tv + polarisation


def pullback_gradient(b: np.ndarray, c: np.ndarray, d: np.ndarray, q: np.ndarray,
                      gain: complex, alpha: float, penalty: float,
                      difference_gram: np.ndarray) -> np.ndarray:
    """Real-coordinate gradient ``2 dF/db*`` of :func:`pullback_objective`.

    Convention matches the production solver and Stage 1 ``validation.py``:
    ``grad`` is the gradient with respect to the real coordinates, obtained as
    ``2 dF/db*``, so that ``b <- b - step * grad`` is a descent step.
    """
    b = np.asarray(b, dtype=np.complex128).ravel()
    c = np.asarray(c, dtype=np.complex128).ravel()
    d = np.asarray(d, dtype=np.float64).ravel()
    q = np.asarray(q, dtype=np.float64).ravel()
    return (-np.conj(gain) * c
            + float(abs(gain) ** 2) * (d * b)
            + float(alpha) * (difference_gram @ b)
            - float(penalty) * (q * b))


def _closed_form_gain(b: np.ndarray, c: np.ndarray, d: np.ndarray,
                      gain_model: GainModel) -> complex:
    """``argmin_g`` of the pulled-back data term, per gain model.

    Complex gain gives the unconstrained least-squares scalar; positive-real gain
    clips to the non-negative real axis, which is the correct constrained
    solution because the objective is a parabola in ``g`` with its vertex at
    ``Re(b^H c) / sum d_r |b_r|^2``.
    """
    numerator = complex(np.vdot(np.asarray(b, dtype=np.complex128),
                                np.asarray(c, dtype=np.complex128)))
    denominator = float(np.sum(np.asarray(d, dtype=np.float64)
                               * np.abs(np.asarray(b)) ** 2)) + _EPS
    if gain_model is GainModel.COMPLEX:
        return numerator / denominator
    if gain_model is GainModel.POSITIVE_REAL:
        return complex(max(numerator.real, 0.0) / denominator)
    raise ValueError(f"unknown gain model {gain_model!r}")


# ----------------------------------------------------------------------
# The baseline itself
# ----------------------------------------------------------------------
@dataclass
class SegmentedLSExppResult:
    """Outcome of one :func:`segmented_ls_expp_i` run.

    Attributes
    ----------
    symbols:
        Hard-decided ``b`` in ``Q^B``.  For the complex gain model it is only
        defined up to the global QPSK gauge; ``symbols_gauge`` fixes ``b_1 = 1``.
    symbols_gauge:
        ``symbols`` rotated so the first entry is ``1`` (complex gain only; for
        the positive-real model no gauge exists and this equals ``symbols``).
    gain:
        Final closed-form gain, complex or positive real per ``gain_model``.
    soft:
        The last projected iterate, before hard decision.  Useful for diagnosing
        whether the homotopy actually pushed it onto the alphabet.
    objective:
        The *penalty-free* pulled-back objective ``F(b_hard)`` at ``penalty = 0``
        of the hard decision, i.e. the quantity comparable across methods.
    penalised_objective:
        ``F(b_hard)`` at the terminal homotopy penalty, what the solver itself
        was descending.
    alpha, penalty_terminal, gain_model:
        Provenance, so no number can be reported without its configuration.
    runtime_s, gradient_steps:
        Cost accounting; ``gradient_steps = outer * inner`` by construction.
    """

    symbols: np.ndarray
    symbols_gauge: np.ndarray
    gain: complex
    soft: np.ndarray
    objective: float
    penalised_objective: float
    alpha: float
    penalty_terminal: float
    gain_model: GainModel
    runtime_s: float
    gradient_steps: int
    B: int
    M: int
    lengths: tuple = field(default_factory=tuple)


def segmented_ls_expp_i(y: np.ndarray, x: np.ndarray, seg: Segmentation, k: int,
                        *, alpha: float = LEGACY_ALPHA_TV,
                        outer_iterations: int = 2, inner_iterations: int = 60,
                        gain_model: GainModel = GainModel.COMPLEX,
                        b_init: Optional[np.ndarray] = None,
                        penalty_mode: str = "homotopy") -> SegmentedLSExppResult:
    """Fair segmented LS-EXPP-I: the production solver pulled back to ``m = S b``.

    Parameters mirror the production signature (``alpha_tv``,
    ``outer_iterations``, ``inner_iterations``, ``penalty_mode``) so a comparison
    at matched hyper-parameters is literal rather than approximate.  The window
    is *given* by ``k`` -- this is an oracle-window baseline, it does not search.

    Only the block sufficient statistics ``c`` and ``d`` are ever formed, so the
    cost is ``O(M + 16 B)`` per gradient step instead of ``O(M)`` per sample
    times ``M`` variables; no dense ``A`` is built.
    """
    if outer_iterations < 1 or inner_iterations < 1:
        raise ValueError("outer_iterations and inner_iterations must be positive")
    if penalty_mode not in ("homotopy", "none", "fixed_terminal"):
        raise ValueError(f"unknown penalty mode {penalty_mode!r}")
    if not isinstance(gain_model, GainModel):
        raise ValueError(f"unknown gain model {gain_model!r}")

    started = perf_counter()
    x = np.asarray(x, dtype=np.complex128)
    if x.size != seg.M:
        raise ValueError("reference length must equal M")

    c = block_correlations_at(y, x, seg, k)
    d = block_energies(x, seg).astype(np.float64)
    q = np.asarray(seg.lengths, dtype=np.float64)
    difference_gram = block_difference_operator(seg.B).T @ block_difference_operator(seg.B)

    b = (segmented_sign_init(c) if b_init is None
         else np.asarray(b_init, dtype=np.complex128).ravel().copy())
    if b.size != seg.B:
        raise ValueError(f"b_init must have length B={seg.B}, got {b.size}")

    gain = _closed_form_gain(b, c, d, gain_model)
    homotopy = np.linspace(-1.0, 5.0, inner_iterations)
    base_curvature = float(np.max(d))
    max_q = float(np.max(q))
    terminal_penalty = 2.5 * (float(abs(gain) ** 2) * base_curvature
                              + 4.0 * float(alpha) + _EPS) - 1.0

    penalty = 0.0
    for _ in range(outer_iterations):
        gain_squared = float(abs(gain) ** 2)
        curvature = gain_squared * base_curvature + 4.0 * float(alpha) + _EPS
        for value in homotopy:
            penalty = (value * curvature / 2.0 - 1.0 if penalty_mode == "homotopy"
                       else terminal_penalty if penalty_mode == "fixed_terminal"
                       else 0.0)
            step = 1.0 / (curvature + abs(penalty) * max_q + _EPS)
            gradient = pullback_gradient(b, c, d, q, gain, alpha, penalty, difference_gram)
            b = diamond_project(b - step * gradient)
        gain = _closed_form_gain(b, c, d, gain_model)

    symbols = snap_to_qpsk(b)
    if gain_model is GainModel.COMPLEX:
        rotation = np.conj(symbols[0])
        symbols_gauge = snap_to_qpsk(rotation * symbols)
    else:
        symbols_gauge = symbols

    runtime = perf_counter() - started
    return SegmentedLSExppResult(
        symbols=symbols,
        symbols_gauge=symbols_gauge,
        gain=complex(gain),
        soft=b,
        objective=pullback_objective(symbols, c, d, q, gain, alpha, 0.0),
        penalised_objective=pullback_objective(symbols, c, d, q, gain, alpha, penalty),
        alpha=float(alpha),
        penalty_terminal=float(penalty),
        gain_model=gain_model,
        runtime_s=runtime,
        gradient_steps=int(outer_iterations * inner_iterations),
        B=int(seg.B),
        M=int(seg.M),
        lengths=tuple(int(v) for v in seg.lengths),
    )


# ----------------------------------------------------------------------
# The mismatched per-sample solver, exposed only to quantify the mismatch
# ----------------------------------------------------------------------
@dataclass
class PerSampleLSExppResult:
    """Result of the *unmodified* production per-sample solver.

    ``block_symbols`` is the hard-decided ``m`` averaged over each block and then
    snapped to the alphabet, which is the only way a length-``M`` estimate can be
    read as a length-``B`` one.  ``fair`` is always ``False``: this is reported as
    a mismatched baseline, never as the fair comparison.
    """

    symbols: np.ndarray
    block_symbols: np.ndarray
    gain: complex
    soft: np.ndarray
    runtime_s: float
    gradient_steps: int
    alpha: float
    fair: bool
    M: int
    B: int


def _load_production_solver():
    """Import the production solver read-only; this package never modifies it."""
    try:
        from ris_blind_sync.solver.core import hard_quantize, ls_expp_i, m_sign_init
    except ImportError as exc:  # pragma: no cover - depends on sys.path
        raise ImportError(
            "the production LS-EXPP-I lives in src/ris_blind_sync/solver/core.py; "
            "add that directory to sys.path (pyproject.toml already sets "
            "pythonpath=['src'] for pytest)"
        ) from exc
    return ls_expp_i, m_sign_init, hard_quantize


def per_sample_ls_expp_i(y: np.ndarray, x: np.ndarray, seg: Segmentation, k: int,
                         *, alpha: float = LEGACY_ALPHA_TV,
                         outer_iterations: int = 2, inner_iterations: int = 60,
                         penalty_mode: str = "homotopy") -> PerSampleLSExppResult:
    """Run the untouched production solver on the oracle window ``k``.

    Kept only so the report can *measure* the model mismatch the task warns
    about.  The returned ``block_symbols`` is derived by averaging the per-sample
    estimate within each block and snapping to QPSK; that averaging is a reading
    of the output, not part of the solver, and the solver itself is never edited.
    """
    ls_expp_i, m_sign_init, hard_quantize = _load_production_solver()
    started = perf_counter()
    window = extract_window(y, k, seg.M)
    soft, gain = ls_expp_i(window, x, m_sign_init(window, x), alpha,
                           outer_iterations, inner_iterations,
                           penalty_mode=penalty_mode)
    hard = hard_quantize(soft)
    runtime = perf_counter() - started

    # Per-sample -> per-block: majority vote by complex mean inside each block.
    blocks = seg.matrix.astype(np.float64)
    sums = blocks.T @ hard
    block_symbols = snap_to_qpsk(sums)
    return PerSampleLSExppResult(
        symbols=hard,
        block_symbols=block_symbols,
        gain=complex(gain),
        soft=soft,
        runtime_s=runtime,
        gradient_steps=int(outer_iterations * inner_iterations),
        alpha=float(alpha),
        fair=False,
        M=int(seg.M),
        B=int(seg.B),
    )


# ----------------------------------------------------------------------
# Dense cross-check helper (used by the tests, not by the solvers)
# ----------------------------------------------------------------------
def dense_per_sample_objective(m: np.ndarray, y_ext: np.ndarray, x: np.ndarray,
                               gain: complex, alpha: float, penalty: float) -> float:
    """The *original* per-sample objective, evaluated densely.

    ``(1/2)||y_ext - g X m||^2 + (alpha/2)||D_M m||^2 - (penalty/2)||m||^2``.
    Tests use it to confirm that :func:`pullback_objective` at ``b`` equals this
    at ``m = S b`` up to the ``k``-independent constant that both drop.
    """
    m = np.asarray(m, dtype=np.complex128).ravel()
    y_ext = np.asarray(y_ext, dtype=np.complex128).ravel()
    x = np.asarray(x, dtype=np.complex128).ravel()
    residual = y_ext - complex(gain) * x * m
    data = 0.5 * float(np.vdot(residual, residual).real)
    tv = 0.5 * float(alpha) * float(np.vdot(np.diff(m), np.diff(m)).real)
    polarisation = -0.5 * float(penalty) * float(np.vdot(m, m).real)
    return data + tv + polarisation


def expand_to_samples(seg: Segmentation, b: np.ndarray) -> np.ndarray:
    """``m = S b`` -- the sampled modulation implied by block symbols ``b``."""
    return expand_symbols(seg, b)
