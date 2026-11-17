"""Stage 3A-1: the *existing* solvers, wrapped as fair baselines.

Task section 4.1 names four competitors.  Three of them already exist in the
production package and are called here **verbatim and read-only**; the fourth is
the exact full-record profile-ML scan built in Stage 1/2 and accelerated (with a
verified equivalence proof) in :mod:`fast_scan`.

    direct_search            src.ris_blind_sync.experiments.taes_extension
                             ``argmax_k |<x, y_k>|^2`` then ``direct_slice``
    expp_1d                  src.ris_blind_sync.solver.core ``expp_1d`` seeded at
                             the STCI coarse delay, then ``demodulate``
    topk_candidate_search    src.ris_blind_sync.solver.candidate_search
                             ``solve_joint(**A2_FINAL_PRESET)``
    exact_ml_full_window     research.fast_scan.exact_ml_scan over all L windows

Two auxiliary rows (``stci_direct``, ``stci_ls_expp``) are also existing
production recipes from the frozen TAES extension.  They are *diagnostics* that
attribute the Top-K pipeline's accuracy to its coarse stage or to its
demodulator; they are not part of the four required competitors.

Fairness contract
-----------------
Every method receives the identical record ``y``, the identical reference ``x``,
the identical segmentation ``S``, and is scored by the identical metric
functions in :func:`evaluate_method`.  **No baseline's internal assumption is
altered to make it comparable.**  In particular all three production solvers are
complex-gain methods: ``direct_slice`` and ``m_sign_init`` estimate one global
phase by the fourth-power trick, ``ls_expp_i`` returns a free complex gain, and
none of them can express ``arg(g) = 0``.  Under the positive-real gain model that
is a genuine model mismatch, so it is *reported* through
``supports_positive_real`` / ``model_mismatch`` and their output is used exactly
as produced.

What *is* shared, and must be, is the measuring stick: for every method the
reported likelihood is the full-record profile likelihood of section 3 evaluated
at that method's own ``(k_hat, b_hat)``,

    J_{k_hat}(b_hat) = |b^H c_k|^2 / E_x            (complex gain)
                     = [Re(b^H c_k)]_+^2 / E_x      (positive-real gain)

with ``c_k = S^H X^H P_k^H y``.  This is a function of the *answer*, not of the
algorithm, so it is comparable across methods and across gain models without
touching any solver.

How a baseline's per-sample output becomes block symbols
--------------------------------------------------------
``direct_slice``, ``ls_expp_i`` and ``solve_joint`` all return a length-``M``
per-sample modulation, because the production model has no segmentation.  This
research model is ``m = S b``, so the reading is

    b_hat = snap_to_qpsk(S^T m_hat)

i.e. the complex mean inside each block snapped to the constellation.  This is a
*reading of the output*, identical to the convention already established in
:mod:`baseline_ls_expp`, and the solvers themselves are never edited.  It is also
the only reading available: no production method is told the block boundaries,
which is exactly the information asymmetry section 4.1 asks us to expose rather
than hide.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Callable, Dict, Optional

import numpy as np

from .fast_scan import block_correlations_subset, exact_ml_scan
from .model import (
    QPSK_ALPHABET,
    GainModel,
    SimulationRecord,
    expand_symbols,
    num_legal_windows,
    pulse_energy,
)
from .multihypothesis import MultiHypothesisResult
from .phase_sweep import apply_gauge, snap_to_qpsk
from .segmentation import Segmentation

__all__ = [
    "ALL_METHODS",
    "AUXILIARY_METHODS",
    "MH_EXTRA_KEYS",
    "MethodOutput",
    "PRIMARY_METHODS",
    "PRODUCTION_MISMATCH",
    "evaluate_method",
    "least_squares_gain",
    "measure_shared_overhead",
    "method_output_from_multihypothesis",
    "per_sample_to_block_symbols",
    "run_all_methods",
    "run_direct_search",
    "run_exact_ml",
    "run_expp_1d",
    "run_stci_direct",
    "run_stci_ls_expp",
    "run_topk_candidate_search",
]

PRIMARY_METHODS = (
    "direct_search",
    "expp_1d",
    "topk_candidate_search",
    "exact_ml_full_window",
)
"""The four competitors required by task section 4.1, in report order."""

AUXILIARY_METHODS = ("stci_direct", "stci_ls_expp")
"""Existing production recipes kept as attribution diagnostics."""

ALL_METHODS = PRIMARY_METHODS + AUXILIARY_METHODS

PRODUCTION_MISMATCH = (
    "the production solver models a free complex gain (a single global phase from "
    "the fourth-power trick, or an unconstrained complex scalar from LS-EXPP-I) "
    "and cannot express arg(g) = 0; under the positive-real gain model its output "
    "is used exactly as produced and the mismatch is reported, not repaired"
)

#: 1D-EXPP as invoked by the frozen TAES extension baseline task.
EXPP_1D_ITERATIONS = 30
EXPP_1D_GATE_FRACTION = 2  # gate_half_width = M // 2
#: LS-EXPP-I demodulation preset used by ``taes_extension.demodulate``.
LEGACY_ALPHA_TV = 6.0
LEGACY_LS_OUTER = 2
LEGACY_LS_INNER = 60

_SYMBOL_TOL = 1e-9

#: Stage 3A-2 bookkeeping that a multi-hypothesis strategy puts in its ``extra``
#: dict and that the metric row must carry through.  Listed once, because it is
#: consulted both when packaging a result as a :class:`MethodOutput` and when
#: scoring that output -- two sites that would otherwise drift apart.
MH_EXTRA_KEYS = (
    "n_prunable", "bound_looseness_at_global_optimum",
    "bound_rank_of_global_optimum", "pruning_ratio", "exact_solve_fraction",
    "n_subset_blocks", "refine_radius", "min_separation", "n_rounds",
    "soft_mass_at_selected",
)


# ----------------------------------------------------------------------
# Read-only access to the production package
# ----------------------------------------------------------------------
def _load_production():
    """Import the production solvers read-only; this package never modifies them."""
    try:
        from ris_blind_sync.experiments.taes_extension import demodulate, direct_slice
        from ris_blind_sync.solver.candidate_search import A2_FINAL_PRESET, solve_joint
        from ris_blind_sync.solver.core import (
            best_phase_acc,
            build_sliding_matrix,
            expp_1d,
            hard_quantize,
            ls_expp_i,
            m_sign_init,
            stci_coarse,
        )
    except ImportError as exc:  # pragma: no cover - depends on sys.path
        raise ImportError(
            "the Stage 3A baselines call the production solvers in "
            "src/ris_blind_sync; add that directory to sys.path (pyproject.toml "
            "already sets pythonpath=['src'] for pytest)"
        ) from exc
    return {
        "demodulate": demodulate,
        "direct_slice": direct_slice,
        "solve_joint": solve_joint,
        "preset": dict(A2_FINAL_PRESET),
        "best_phase_acc": best_phase_acc,
        "build_sliding_matrix": build_sliding_matrix,
        "expp_1d": expp_1d,
        "hard_quantize": hard_quantize,
        "ls_expp_i": ls_expp_i,
        "m_sign_init": m_sign_init,
        "stci_coarse": stci_coarse,
    }


# ----------------------------------------------------------------------
# Shared helpers
# ----------------------------------------------------------------------
def per_sample_to_block_symbols(seg: Segmentation, m_hat: np.ndarray) -> np.ndarray:
    """``b_hat = snap_to_qpsk(S^T m_hat)`` -- block mean of a per-sample estimate.

    A reading of a production output, not a change to it.  For a per-sample
    estimate that is already piecewise constant this is the identity on blocks.
    """
    m_hat = np.asarray(m_hat, dtype=np.complex128).ravel()
    if m_hat.size != seg.M:
        raise ValueError(f"expected a length-M={seg.M} per-sample estimate, got {m_hat.size}")
    return snap_to_qpsk(seg.matrix.astype(np.float64).T @ m_hat)


def least_squares_gain(y: np.ndarray, x: np.ndarray, seg: Segmentation, k: int,
                       b_hat: np.ndarray) -> complex:
    """``g = <x m_hat, y_k> / E_x`` -- the exact complex LS gain for a given ``b_hat``.

    Used only for baselines that return a modulation but no gain.  The product
    ``g * m_hat`` is the orthogonal projection of ``y_k`` onto ``span{x m_hat}``
    and is invariant to the QPSK gauge, so this reading cannot invent accuracy.
    """
    y = np.asarray(y, dtype=np.complex128).ravel()
    x = np.asarray(x, dtype=np.complex128).ravel()
    m_hat = expand_symbols(seg, b_hat)
    template = x * m_hat
    e_x = float(np.vdot(x, x).real)
    window = y[int(k):int(k) + seg.M]
    return complex(np.vdot(template, window) / e_x)


def _wrong_fraction(b_hat: np.ndarray, b_true: np.ndarray) -> float:
    return float(np.mean(np.abs(np.asarray(b_hat).ravel() - np.asarray(b_true).ravel()) > _SYMBOL_TOL))


def _gauge_resolved(b_hat: np.ndarray, b_true: np.ndarray) -> tuple[float, complex, bool]:
    """Best symbol-error rate over the four-fold global QPSK gauge.

    Returns ``(ser, q, tie_at_identity)``.  ``q`` is the rotation achieving the
    minimum; ties are resolved towards the identity so that a correct estimate
    is never reported as a rotation of itself.
    """
    best = _wrong_fraction(b_hat, b_true)
    best_q = complex(1.0)
    for q in QPSK_ALPHABET[1:]:
        ser = _wrong_fraction(q * b_hat, b_true)
        if ser < best - _SYMBOL_TOL:
            best, best_q = ser, complex(q)
    return best, best_q, best_q == 1.0


# ----------------------------------------------------------------------
# One method's raw output
# ----------------------------------------------------------------------
@dataclass(frozen=True)
class MethodOutput:
    """What a method produced, before any metric is applied."""

    method: str
    k: int
    block_symbols: np.ndarray
    per_sample_symbols: Optional[np.ndarray]
    gain_own: Optional[complex]
    runtime_s: float
    n_windows_scored: int
    n_windows_demodulated: int
    n_windows_exact_solved: int
    supports_positive_real: bool
    model_mismatch: str = ""
    extra: dict = field(default_factory=dict)


def _production_output(method: str, y: np.ndarray, x: np.ndarray, seg: Segmentation,
                       k: int, m_hat: np.ndarray, gain_own: Optional[complex],
                       started: float, *, scored: int, demodulated: int,
                       extra: Optional[dict] = None) -> MethodOutput:
    return MethodOutput(
        method=method,
        k=int(k),
        block_symbols=per_sample_to_block_symbols(seg, m_hat),
        per_sample_symbols=np.asarray(m_hat, dtype=np.complex128).ravel(),
        gain_own=gain_own,
        runtime_s=time.perf_counter() - started,
        n_windows_scored=int(scored),
        n_windows_demodulated=int(demodulated),
        n_windows_exact_solved=0,
        supports_positive_real=False,
        model_mismatch=PRODUCTION_MISMATCH,
        extra=dict(extra or {}),
    )


# ----------------------------------------------------------------------
# The three existing production baselines
# ----------------------------------------------------------------------
def run_direct_search(y: np.ndarray, x: np.ndarray, seg: Segmentation,
                      windows: Optional[np.ndarray] = None) -> MethodOutput:
    """Existing Direct Correlation Search.

    ``taes_extension.evaluate_one`` computes the unmodulated matched filter over
    every legal window and demodulates the winner with ``direct_slice``::

        mf = int(np.argmax(np.abs(windows.conj().T @ x)**2))
        methods['unmodulated_mf'] = result(mf, direct_slice(y, x, mf), truth)

    Both calls are reproduced here unchanged.  Because the pulse is
    phase-modulated, ``<x, y_k> = g sum_r q_r b_r`` sums the blocks *without*
    compensating their independent QPSK phases and loses about ``10 log10(B)`` dB
    against a modulation-matched filter -- a property of the existing method that
    this baseline exists to measure.
    """
    prod = _load_production()
    started = time.perf_counter()
    if windows is None:
        windows = prod["build_sliding_matrix"](y, seg.M)
    scores = np.abs(windows.conj().T @ x) ** 2
    k = int(np.argmax(scores))
    m_hat = prod["direct_slice"](y, x, k)
    n_windows = num_legal_windows(len(y), seg.M)
    gain = least_squares_gain(y, x, seg, k, per_sample_to_block_symbols(seg, m_hat))
    return _production_output(
        "direct_search", y, x, seg, k, m_hat, gain, started,
        scored=n_windows, demodulated=1,
        extra={"coarse_rule": "argmax_k |<x, y_k>|^2 (unmodulated matched filter)",
               "demodulator": "direct_slice: 4th-power global phase + hard QPSK",
               "gain_source": "least_squares_given_own_symbols",
               "matched_filter_peak": float(scores[k])},
    )


def run_expp_1d(y: np.ndarray, x: np.ndarray, seg: Segmentation,
                windows: Optional[np.ndarray] = None,
                coarse: Optional[int] = None) -> MethodOutput:
    """Existing one-dimensional EXPP window optimiser.

    ``taes_extension.evaluate_one`` runs::

        _, raw = expp_1d(windows, x, m_sign_init(windows[:, coarse], x),
                         coarse, len(x) // 2, 30)

    where ``coarse = stci_coarse(windows, x)``.  ``expp_1d`` maximises
    ``|sum_k u_k <x m, y_k>|^2 + gamma ||u||^2`` over the simplex ``u in
    Delta_L``; the returned argmax is a single legal integer window and *that* is
    used as the delay.  The soft ``u`` itself is a mixture of shifted pulses and
    is never interpreted as a physical window (task section 3).

    The modulation at the selected window comes from ``taes_extension.demodulate``
    (LS-EXPP-I with the legacy ``alpha = 6`` per-sample TV prior), so this row
    isolates the *window search* mechanism: it differs from ``stci_ls_expp`` only
    in how ``k`` was chosen.
    """
    prod = _load_production()
    started = time.perf_counter()
    if windows is None:
        windows = prod["build_sliding_matrix"](y, seg.M)
    if coarse is None:
        coarse = int(prod["stci_coarse"](windows, x))
    gate_half_width = max(1, seg.M // EXPP_1D_GATE_FRACTION)
    distribution, raw_delay = prod["expp_1d"](
        windows, x, prod["m_sign_init"](windows[:, int(coarse)], x),
        int(coarse), gate_half_width, EXPP_1D_ITERATIONS)
    k = int(raw_delay)
    m_hat = prod["demodulate"](y, x, k)
    n_windows = num_legal_windows(len(y), seg.M)
    soft = np.asarray(distribution, dtype=np.float64).ravel()
    gain = least_squares_gain(y, x, seg, k, per_sample_to_block_symbols(seg, m_hat))
    return _production_output(
        "expp_1d", y, x, seg, k, m_hat, gain, started,
        scored=2 * n_windows, demodulated=1,
        extra={"coarse_rule": "stci_coarse seed, then expp_1d argmax over the simplex",
               "demodulator": "ls_expp_i(alpha=6, outer=2, inner=60) + hard QPSK",
               "gain_source": "least_squares_given_own_symbols",
               "stci_seed_delay": int(coarse),
               "gate_half_width": int(gate_half_width),
               "iterations": EXPP_1D_ITERATIONS,
               "soft_mass_at_selected": float(soft[k]),
               "soft_entropy_nats": float(-np.sum(soft[soft > 0] * np.log(soft[soft > 0]))),
               "note": ("the soft distribution is a mixture of shifted pulses and is "
                        "not a physical window; only its argmax is used")},
    )


def run_topk_candidate_search(y: np.ndarray, x: np.ndarray, seg: Segmentation,
                              preset: Optional[dict] = None,
                              profile: bool = True) -> MethodOutput:
    """Existing Top-K Candidate Search: ``solve_joint`` with the frozen preset.

    The production pipeline is ``stci_coarse`` for the seed delay, then
    ``am_iter`` rounds of (``expp_1d`` inside a gate) -> (score the
    ``2*search_half + 1`` neighbours) -> (keep ``top_k``) -> (refine each with
    ``ls_expp_i`` and re-score by ``score_window``).  ``profile=True`` is passed
    so the solver's *own* internal timing breakdown is reported, which is the
    only honest way to attribute its runtime.
    """
    prod = _load_production()
    used_preset = dict(prod["preset"]) if preset is None else dict(preset)
    started = time.perf_counter()
    result = prod["solve_joint"](y, x, profile=profile, **used_preset)
    k = int(result["k_est"])
    m_hat = np.asarray(result["m_est_hard"], dtype=np.complex128).ravel()
    n_windows = num_legal_windows(len(y), seg.M)
    per_round = 2 * int(used_preset["search_half"]) + 1
    gain = least_squares_gain(y, x, seg, k, per_sample_to_block_symbols(seg, m_hat))
    extra = {
        "coarse_rule": "stci_coarse + am_iter rounds of gated expp_1d + top-k refinement",
        "demodulator": "ls_expp_i(alpha=6, outer=2, inner=60) per refined candidate",
        "gain_source": "least_squares_given_own_symbols",
        "preset": used_preset,
        "internal_score": float(result["score"]),
        "n_windows_demodulated": int(used_preset["am_iter"]) * int(used_preset["top_k"]),
    }
    if profile and "timings_seconds" in result:
        extra["timings_seconds"] = {str(key): float(value)
                                    for key, value in result["timings_seconds"].items()}
    out = _production_output(
        "topk_candidate_search", y, x, seg, k, m_hat, gain, started,
        scored=n_windows + int(used_preset["am_iter"]) * per_round,
        demodulated=extra["n_windows_demodulated"] + 1,
        extra=extra,
    )
    return out


def run_stci_direct(y: np.ndarray, x: np.ndarray, seg: Segmentation,
                    windows: Optional[np.ndarray] = None,
                    coarse: Optional[int] = None) -> MethodOutput:
    """Auxiliary: STCI coarse delay + ``direct_slice`` (``stci_only`` in TAES)."""
    prod = _load_production()
    started = time.perf_counter()
    if windows is None:
        windows = prod["build_sliding_matrix"](y, seg.M)
    k = int(prod["stci_coarse"](windows, x)) if coarse is None else int(coarse)
    m_hat = prod["direct_slice"](y, x, k)
    gain = least_squares_gain(y, x, seg, k, per_sample_to_block_symbols(seg, m_hat))
    return _production_output(
        "stci_direct", y, x, seg, k, m_hat, gain, started,
        scored=num_legal_windows(len(y), seg.M), demodulated=1,
        extra={"coarse_rule": "stci_coarse (production short-time coherent integration)",
               "demodulator": "direct_slice", "gain_source": "least_squares_given_own_symbols",
               "role": "auxiliary diagnostic, not one of the four required competitors"},
    )


def run_stci_ls_expp(y: np.ndarray, x: np.ndarray, seg: Segmentation,
                     windows: Optional[np.ndarray] = None,
                     coarse: Optional[int] = None) -> MethodOutput:
    """Auxiliary: STCI coarse delay + LS-EXPP-I demodulation (``stci_ls``).

    Differs from :func:`run_expp_1d` only in the window search, so comparing the
    two attributes exactly what the 1-D EXPP stage contributes.
    """
    prod = _load_production()
    started = time.perf_counter()
    if windows is None:
        windows = prod["build_sliding_matrix"](y, seg.M)
    k = int(prod["stci_coarse"](windows, x)) if coarse is None else int(coarse)
    window = y[k:k + seg.M]
    soft, gain_own = prod["ls_expp_i"](window, x, prod["m_sign_init"](window, x),
                                       LEGACY_ALPHA_TV, LEGACY_LS_OUTER, LEGACY_LS_INNER)
    m_hat = prod["hard_quantize"](soft)
    return _production_output(
        "stci_ls_expp", y, x, seg, k, m_hat, complex(gain_own), started,
        scored=num_legal_windows(len(y), seg.M), demodulated=1,
        extra={"coarse_rule": "stci_coarse", "demodulator": "ls_expp_i + hard QPSK",
               "gain_source": "ls_expp_i own complex gain",
               "role": "auxiliary diagnostic, not one of the four required competitors"},
    )


def run_exact_ml(y: np.ndarray, x: np.ndarray, seg: Segmentation,
                 gain_model: GainModel, *, sigma: float = 1.0,
                 chunk: Optional[int] = None) -> MethodOutput:
    """Reference: exact full-record profile ML over **all** ``L`` windows.

    Uses the accelerated batched scan whose numerical equivalence to the
    tested Stage-1 ``exact_ml_full_window`` path is verified record by record
    inside :func:`fast_scan._exact_ml_from_explained` (it re-solves the winning
    window with ``solve_window`` and raises on disagreement).
    """
    gain_model = GainModel(gain_model)
    started = time.perf_counter()
    kwargs = {} if chunk is None else {"chunk": int(chunk)}
    scan = exact_ml_scan(y, x, seg, gain_model, sigma=sigma, **kwargs)
    n_windows = num_legal_windows(len(y), seg.M)
    # ``WindowSolution.gain`` is documented as the gain paired with
    # ``symbols_raw``; ``gain_gauged`` is the one paired with the gauge-fixed
    # ``symbols``.  This row must carry a *consistent* pair, and the raw one is
    # the right choice because :func:`evaluate_method` applies the gauge itself
    # (and because every production baseline also returns un-gauged estimates).
    # Pairing gauged symbols with the raw gain would inflate the gain NMSE by
    # ``|1 - b_true[0]|^2`` -- a pure convention error, not a property of the
    # algorithm.
    symbols = np.asarray(scan.symbols_raw, dtype=np.complex128).ravel()
    return MethodOutput(
        method="exact_ml_full_window",
        k=int(scan.k),
        block_symbols=symbols,
        per_sample_symbols=expand_symbols(seg, symbols),
        gain_own=complex(scan.gain),
        runtime_s=time.perf_counter() - started,
        n_windows_scored=int(scan.n_windows_scanned),
        n_windows_demodulated=int(scan.n_windows_scanned),
        n_windows_exact_solved=int(scan.n_windows_scanned),
        supports_positive_real=True,
        model_mismatch="",
        extra={"coarse_rule": "none -- every legal window is solved exactly",
               "demodulator": "exact finite-event QPSK phase sweep (complex) / "
                              "separable closed form (positive real)",
               "gain_source": "exact profile gain for the selected (k, b)",
               "gain_gauged": complex(scan.gain_gauged),
               "explained": float(scan.explained),
               "n_tied_windows": int(scan.n_tied_windows),
               "reference": "global optimum of the stated discrete model"},
    )


_REGISTRY: Dict[str, Callable] = {
    "direct_search": run_direct_search,
    "expp_1d": run_expp_1d,
    "topk_candidate_search": run_topk_candidate_search,
    "exact_ml_full_window": run_exact_ml,
    "stci_direct": run_stci_direct,
    "stci_ls_expp": run_stci_ls_expp,
}


def _dispatch(name: str, y: np.ndarray, x: np.ndarray, seg: Segmentation, *,
              gain_model: GainModel, sigma: float,
              windows: Optional[np.ndarray], coarse: Optional[int],
              chunk: Optional[int]) -> MethodOutput:
    """Call one method with exactly the arguments it needs.

    Explicit rather than a uniform signature, so that no runner silently accepts
    (and ignores) a parameter that has no meaning for it.
    """
    if name == "direct_search":
        return run_direct_search(y, x, seg, windows=windows)
    if name == "expp_1d":
        return run_expp_1d(y, x, seg, windows=windows, coarse=coarse)
    if name == "topk_candidate_search":
        return run_topk_candidate_search(y, x, seg)
    if name == "exact_ml_full_window":
        return run_exact_ml(y, x, seg, gain_model, sigma=sigma, chunk=chunk)
    if name in AUXILIARY_METHODS:
        return _REGISTRY[name](y, x, seg, windows=windows, coarse=coarse)
    raise ValueError(f"unknown method {name!r}; available: {sorted(_REGISTRY)}")


def run_all_methods(record: SimulationRecord, methods=ALL_METHODS, *,
                    chunk: Optional[int] = None,
                    share_precompute: bool = False) -> Dict[str, MethodOutput]:
    """Run every requested method on **one identical record**.

    Fairness of *inputs* does not require sharing any intermediate: ``windows``
    and the STCI delay are deterministic functions of ``(y, x, M)``, so every
    method sees bit-identical inputs whether or not the work is reused.

    ``share_precompute=False`` (the default, and what the benchmark uses) makes
    each method build what it needs itself, so ``runtime_s`` is that method's
    honest standalone end-to-end cost.  Setting it to ``True`` computes the
    sliding-window matrix and the STCI delay once and passes them in, which is
    faster but *understates* the baselines -- it is offered only for tests and
    for measuring the reusable-overhead share, never for reported runtimes.
    """
    y, x, seg = record.y, record.x, record.seg
    gain_model = GainModel(record.gain_model)
    requested = tuple(methods)
    unknown = [name for name in requested if name not in _REGISTRY]
    if unknown:
        raise ValueError(f"unknown methods {unknown}; available: {sorted(_REGISTRY)}")
    windows = coarse = None
    if share_precompute:
        prod = _load_production()
        needs_windows = any(name in ("direct_search", "expp_1d",
                                     "stci_direct", "stci_ls_expp")
                            for name in requested)
        if needs_windows:
            windows = prod["build_sliding_matrix"](y, seg.M)
            coarse = int(prod["stci_coarse"](windows, x))

    outputs: Dict[str, MethodOutput] = {}
    for name in requested:
        outputs[name] = _dispatch(name, y, x, seg, gain_model=gain_model,
                                  sigma=record.sigma, windows=windows,
                                  coarse=coarse, chunk=chunk)
    return outputs


def measure_shared_overhead(record: SimulationRecord) -> dict:
    """Cost of the intermediates several baselines reuse, measured separately.

    Reported alongside the standalone runtimes so the reader can see how much of
    a baseline's cost is infrastructure shared with the others (``build_sliding_matrix``
    is ``O(L M)`` memory and time; ``stci_coarse`` is ``O(L M)``).  This is a
    *breakdown*, never subtracted from any reported method runtime.
    """
    prod = _load_production()
    y, x, seg = record.y, record.x, record.seg
    started = time.perf_counter()
    windows = prod["build_sliding_matrix"](y, seg.M)
    matrix_s = time.perf_counter() - started
    started = time.perf_counter()
    coarse = int(prod["stci_coarse"](windows, x))
    stci_s = time.perf_counter() - started
    return {"build_sliding_matrix_s": float(matrix_s),
            "stci_coarse_s": float(stci_s),
            "stci_coarse_delay": coarse,
            "windows_shape": list(windows.shape),
            "windows_bytes": int(windows.nbytes)}


# ----------------------------------------------------------------------
# Metrics -- identical for every method (task section 4.2)
# ----------------------------------------------------------------------
def method_output_from_multihypothesis(res: MultiHypothesisResult,
                                       seg: Segmentation, name: str,
                                       *, role: str = "") -> MethodOutput:
    """Route a Stage 3A-2 multi-hypothesis result through the *same* metric path.

    Task section 4.1 requires one consistent set of evaluation metrics for every
    method.  Rather than duplicating the metric code, a
    :class:`~.multihypothesis.MultiHypothesisResult` is repackaged as a
    :class:`MethodOutput` so :func:`evaluate_method` scores the multi-hypothesis
    strategies and the production baselines with literally the same function.

    The window counters keep the four-way distinction section 7 asks for:
    ``n_windows_scored`` counts cheap scores over all ``L`` windows,
    ``n_windows_exact_solved`` counts windows that received the exact QPSK solve.
    """
    scored = int(res.extra.get("n_windows_scored", res.n_windows_evaluated))
    # Consistent (symbols_raw, gain) pair -- see the note in :func:`run_exact_ml`.
    symbols = np.asarray(res.symbols_raw, dtype=np.complex128).ravel()
    return MethodOutput(
        method=str(name),
        k=int(res.k),
        block_symbols=symbols,
        per_sample_symbols=expand_symbols(seg, symbols),
        gain_own=complex(res.gain),
        runtime_s=float(res.elapsed_s),
        n_windows_scored=scored,
        n_windows_demodulated=int(res.n_windows_exact_solved),
        n_windows_exact_solved=int(res.n_windows_exact_solved),
        supports_positive_real=True,
        model_mismatch="",
        extra={
            "coarse_rule": f"{res.strategy} / {res.coarse_mode}",
            "demodulator": "exact finite-event QPSK phase sweep on retained candidates",
            "gain_source": "exact profile gain for the selected (k, b)",
            "strategy": res.strategy,
            "coarse_mode": res.coarse_mode,
            "K": int(res.K),
            "n_candidates": int(res.n_windows_evaluated),
            "recalled_global_optimum": res.recalled_global_optimum,
            "recalled_true_delay": res.recalled_true_delay,
            "explained": float(res.explained),
            "role": role,
            **{key: value for key, value in res.extra.items()
               if key in MH_EXTRA_KEYS},
        },
    )


def evaluate_method(out: MethodOutput, record: SimulationRecord, *,
                    include_per_sample: bool = True) -> dict:
    """Score one :class:`MethodOutput` against one record.

    Gauge handling follows task section 4.2 exactly: under the complex gain model
    the global QPSK gauge is a genuine non-identifiability and is resolved over
    the four rotations; under the positive-real gain model ``g > 0`` pins the
    phase, so **no rotation is applied** and a rotated answer is simply wrong.
    Both readings are always reported (``ser_raw`` / ``ser_gauge_resolved``) so
    nothing is hidden behind the convention.
    """
    seg, gain_model = record.seg, GainModel(record.gain_model)
    b_hat = np.asarray(out.block_symbols, dtype=np.complex128).ravel()
    b_true = np.asarray(record.b_true, dtype=np.complex128).ravel()
    if b_hat.size != seg.B:
        raise ValueError(f"{out.method}: expected B={seg.B} block symbols, got {b_hat.size}")
    y = np.asarray(record.y, dtype=np.complex128).ravel()
    x = np.asarray(record.x, dtype=np.complex128).ravel()
    e_x = pulse_energy(x)

    ser_raw = _wrong_fraction(b_hat, b_true)
    ser_gauge, q_gauge, gauge_is_identity = _gauge_resolved(b_hat, b_true)
    uses_gauge = gain_model is GainModel.COMPLEX
    ser = ser_gauge if uses_gauge else ser_raw
    frame_correct = bool(ser <= _SYMBOL_TOL)

    # ``model_mismatch`` answers a question about *this record*: does the
    # estimate rest on a gain assumption the record's own model does not
    # license?  Under the complex gain model the production solvers are exactly
    # on-model (they fit a free complex scalar), so flagging them there would be
    # a false alarm.  Under the positive-real model they cannot express
    # ``arg(g) = 0``, and section 4.1 requires that to be stated rather than
    # silently repaired.  The static capability flag is reported either way, and
    # the explanatory text itself is kept verbatim in the method catalogue.
    mismatch = bool(not uses_gauge and not out.supports_positive_real)

    delay_error = int(out.k) - int(record.k_true)
    delay_hit = delay_error == 0

    # ---- gain -----------------------------------------------------------
    g_hat = out.gain_own if out.gain_own is not None else least_squares_gain(
        y, x, seg, out.k, b_hat)
    if uses_gauge:
        b_hat_g, g_hat_g = apply_gauge(b_hat, g_hat)
        b_true_g, g_true_g = apply_gauge(b_true, record.g_true)
    else:
        b_hat_g, g_hat_g = b_hat, complex(g_hat)
        b_true_g, g_true_g = b_true, complex(record.g_true)
    gain_nmse = abs(g_hat_g - g_true_g) ** 2 / abs(g_true_g) ** 2
    # Gauge-invariant product NMSE: meaningful under the complex model, and a
    # diagnostic under the positive-real model (where it can be small even for a
    # gauge-rotated b_hat, which is precisely why gain_nmse above is primary).
    #
    # ``apply_gauge`` co-rotates the gain so that ``g_gauge * m_gauge == g * m``;
    # the truth must therefore be rebuilt from the *gauged* symbols.  Pairing
    # ``g_true_g`` with the raw ``record.m_true`` would leave the truth rotated by
    # ``conj(b_true[0])`` and inflate this metric to about ``E|1 - q|^2 = 2`` for a
    # perfect estimate -- the same class of convention error as mixing
    # ``symbols`` with ``gain``.  Under the positive-real model the gauge is not
    # applied at all, so this reduces to ``record.m_true`` exactly.
    m_hat = expand_symbols(seg, b_hat_g)
    m_true = expand_symbols(seg, b_true_g)
    gain_nmse_product = float(np.sum(np.abs(g_hat_g * m_hat - g_true_g * m_true) ** 2)
                              / (seg.M * abs(g_true_g) ** 2))

    # ---- full-record profile likelihood at this method's own (k, b) -----
    c_k = block_correlations_subset(y, x, seg, [int(out.k)])[0]
    inner = complex(np.vdot(b_hat, c_k))
    if gain_model is GainModel.COMPLEX:
        explained = abs(inner) ** 2 / e_x
    else:
        explained = max(inner.real, 0.0) ** 2 / e_x
    y_norm2 = float(np.vdot(y, y).real)
    residual = y_norm2 - explained
    residual_own_gain = float(np.sum(np.abs(
        y - complex(g_hat) * np.concatenate([
            np.zeros(int(out.k), dtype=np.complex128),
            x * expand_symbols(seg, b_hat),
            np.zeros(len(y) - int(out.k) - seg.M, dtype=np.complex128)])) ** 2))

    row = {
        "method": out.method,
        "k_est": int(out.k),
        "delay_error": delay_error,
        "delay_abs_error": abs(delay_error),
        "delay_hit": delay_hit,
        "ser": ser,
        "ser_raw": ser_raw,
        "ser_gauge_resolved": ser_gauge,
        "gauge_rotation": [g_hat_g.real, g_hat_g.imag] if uses_gauge else None,
        "ser_uses_gauge": uses_gauge,
        "frame_correct": frame_correct,
        "joint_success": bool(delay_hit and frame_correct),
        "gain_nmse": float(gain_nmse),
        "gain_nmse_product": gain_nmse_product,
        "explained": float(explained),
        "profile_likelihood": float(-residual),
        "y_norm2": y_norm2,
        "residual_own_gain": residual_own_gain,
        "runtime_s": float(out.runtime_s),
        "n_windows_scored": int(out.n_windows_scored),
        "n_windows_demodulated": int(out.n_windows_demodulated),
        "n_windows_exact_solved": int(out.n_windows_exact_solved),
        "supports_positive_real": bool(out.supports_positive_real),
        "model_mismatch": out.model_mismatch if mismatch else "",
        "gain_model_capability": out.model_mismatch,
        "gain_source": out.extra.get("gain_source"),
    }
    if include_per_sample and out.per_sample_symbols is not None:
        prod = _load_production()
        accuracy, _ = prod["best_phase_acc"](out.per_sample_symbols, m_true)
        row["per_sample_accuracy_percent_production"] = float(accuracy)
    # Propagate the Stage 3A-2 bookkeeping so that a single metric function
    # serves both the production baselines and the multi-hypothesis strategies.
    for key in ("strategy", "coarse_mode", "K", "n_candidates",
                "recalled_global_optimum", "recalled_true_delay",
                "role", "n_tied_windows", *MH_EXTRA_KEYS):
        if key in out.extra:
            row[key] = out.extra[key]
    return row
