"""Vectorised full-record profile-likelihood scan for realistic geometries.

Stage 1 proved *what* to compute; Stage 2 validated it on tiny geometries.  At
the frozen production dimensions (``M = 320``, ``N = 3200``, ``L = 2881``,
``B = 16``) the per-window Python loop of ``exact_ml.window_explained_energy``
needs about **1.6 s** per record for the complex gain model, which makes a
100-record-per-cell benchmark infeasible.  This module provides the *same*
quantity computed with array operations over all windows at once -- measured
**~21x faster** (84 ms) at production size -- and nothing else changes.

Nothing in ``exact_ml.py``, ``phase_sweep.py`` or ``model.py`` is modified.  The
fast paths are new functions whose numerical equivalence to the tested Stage-1
implementations is asserted in ``tests/joint_w_m_optimization/test_fast_scan.py``
on every configuration of the Stage 3A suite.

What is computed
----------------
For every legal window start ``k`` the block correlations

    c_k = S^H X^H P_k^H y,        c_k[r] = sum_{i in block r} conj(x_i) y_{k+i}

and the exact gain-profiled explained energy of the *full received record*

    COMPLEX         explained(k) = max_{b in Q^B} |b^H c_k|^2 / E_x
    POSITIVE_REAL   explained(k) = max_{b in Q^B} [Re(b^H c_k)]_+^2 / E_x

Because ``E_x`` and ``||y||^2`` are independent of ``k``, ranking windows by
``explained`` **is** the full-record profile-likelihood ranking
(task section 3).  The window-only residual ``||y_k||^2 - explained(k)`` is a
*different* criterion and is deliberately not used for ranking; it is computed
only so that the difference can be reported.

Complex-gain batched sweep: why it is exact
-------------------------------------------
Write ``psi_k(phi) = sum_r max(|Re(e^{-j phi} c_{k,r})|, |Im(e^{-j phi} c_{k,r})|)``.
Each summand switches branch only at ``phi = (angle(c_{k,r}) - pi/4) mod (pi/2)``,
so between consecutive events ``psi_k`` is *exactly* the sinusoid

    psi_k(phi) = A cos(phi) + Bcoef sin(phi),

whose maximum on a closed interval is attained at an endpoint or at the interior
stationary point ``atan2(Bcoef, A)`` when that point lies strictly inside.
Enumerating, for every window, all ``B`` event phases plus the two segment ends
and taking the largest of {endpoint values, admissible stationary amplitudes}
therefore yields ``max_phi psi_k(phi)`` with no grid and no approximation --
this is the same argument as ``phase_sweep._candidates_scan``, transposed so
that the loop runs over windows inside numpy instead of over intervals inside
Python.  Since ``max_b |b^H c| = max_phi psi_c(phi)`` (Stage 1, ``phase_sweep``),
the result equals ``exact_phase_sweep(c_k).value``.

Memory
------
The batched sweep materialises ``O(chunk * B^2)`` temporaries; ``chunk`` caps
the number of windows processed simultaneously so peak memory stays
``O(chunk * B^2 + L * B)`` regardless of ``L``.

Cost
----
``O(L M)`` for the block correlations, ``O(L B^2)`` for the complex sweep,
``O(L B)`` for the positive-real sweep, ``O(N log N)`` for the FFT coarse score,
``O(N)`` for the sliding window energy.
"""
from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Optional, Sequence

import numpy as np

from .exact_ml import solve_window
from .model import GainModel, num_legal_windows, pulse_energy
from .phase_sweep import recover_symbols
from .segmentation import Segmentation

__all__ = [
    "DEFAULT_CHUNK",
    "ScanResult",
    "batched_explained_complex",
    "batched_explained_positive_real",
    "block_correlations_subset",
    "exact_ml_scan",
    "explained_energy",
    "fast_block_correlations",
    "fft_matched_filter",
    "scan_explained_energy",
    "sliding_window_energy",
    "window_residual_criterion",
]

HALF_PI = 0.5 * np.pi

#: Windows processed per vectorised chunk.  Bounds peak memory at
#: ``O(DEFAULT_CHUNK * B^2)`` without measurably slowing the sweep.
DEFAULT_CHUNK = 512


# ----------------------------------------------------------------------
# Block correlations
# ----------------------------------------------------------------------
def fast_block_correlations(y: np.ndarray, x: np.ndarray,
                            seg: Segmentation) -> np.ndarray:
    """All ``c_k = S^H X^H P_k^H y`` as an ``(L, B)`` array, in ``O(L M)``.

    Equivalent to ``model.block_correlations`` but each block is correlated over
    its *exact support* instead of a zero-padded length-``M`` mask, so the total
    work is ``sum_b O(L q_b) = O(L M)`` rather than ``O(L M B)``.  Peak memory
    is ``O(L B)``: no sliding-window matrix is ever copied.
    """
    y = np.ascontiguousarray(y, dtype=np.complex128).ravel()
    x = np.ascontiguousarray(x, dtype=np.complex128).ravel()
    if x.size != seg.M:
        raise ValueError("reference length must equal M")
    L = num_legal_windows(y.size, seg.M)
    bounds = seg.boundaries
    out = np.empty((L, seg.B), dtype=np.complex128)
    for b in range(seg.B):
        lo, hi = bounds[b], bounds[b + 1]
        # np.correlate(a, v, 'valid')[k] = sum_n a[k+n] conj(v[n]), so passing
        # the *un*conjugated reference slice yields sum conj(x_i) y_{k+i}.
        out[:, b] = np.correlate(y[lo:], x[lo:hi], mode="valid")[:L]
    return out


def block_correlations_subset(y: np.ndarray, x: np.ndarray, seg: Segmentation,
                              ks: Sequence[int]) -> np.ndarray:
    """``c_k`` for an arbitrary set of window starts, shape ``(len(ks), B)``.

    Cost ``O(len(ks) * M)``.  Used by every candidate-restricted (multi-
    hypothesis) method, where evaluating all ``L`` windows is exactly what we
    are trying to avoid.
    """
    y = np.asarray(y, dtype=np.complex128).ravel()
    x = np.asarray(x, dtype=np.complex128).ravel()
    L = num_legal_windows(y.size, seg.M)
    ks = np.asarray(list(ks), dtype=np.intp).ravel()
    if ks.size and (ks.min() < 0 or ks.max() > L - 1):
        raise ValueError(f"window starts must lie in [0, {L - 1}]")
    matrix = seg.matrix.astype(np.float64)
    out = np.empty((ks.size, seg.B), dtype=np.complex128)
    for i, k in enumerate(ks):
        k = int(k)
        out[i] = matrix.T @ (np.conj(x) * y[k:k + seg.M])
    return out


# ----------------------------------------------------------------------
# Cheap window scores (candidate generation only -- never a final ranking)
# ----------------------------------------------------------------------
def fft_matched_filter(y: np.ndarray, x: np.ndarray) -> np.ndarray:
    """Unmodulated matched filter ``d_k = <x, y_k> = sum_i conj(x_i) y_{k+i}``.

    Computed by FFT convolution with the reversed conjugated reference, so all
    ``L`` values cost ``O(N log N)`` instead of ``O(L M)``.  Note
    ``d_k = sum_r c_{k,r}``: the block correlations summed *without* any
    modulation compensation, which is why this score is weak for a phase-
    modulated pulse -- it is a candidate generator, not a likelihood.
    """
    y = np.asarray(y, dtype=np.complex128).ravel()
    x = np.asarray(x, dtype=np.complex128).ravel()
    n_len, m_len = y.size, x.size
    if m_len > n_len:
        raise ValueError("reference pulse cannot be longer than the record")
    L = n_len - m_len + 1
    nfft = 1 << int(np.ceil(np.log2(max(2, n_len + m_len - 1))))
    spectrum_y = np.fft.fft(y, nfft)
    spectrum_h = np.fft.fft(np.conj(x[::-1]), nfft)
    full = np.fft.ifft(spectrum_y * spectrum_h, nfft)
    return full[m_len - 1:m_len - 1 + L]


def sliding_window_energy(y: np.ndarray, m_len: int) -> np.ndarray:
    """``||y_k||^2`` for every legal window start, in ``O(N)`` via a prefix sum."""
    y = np.asarray(y, dtype=np.complex128).ravel()
    m_len = int(m_len)
    L = num_legal_windows(y.size, m_len)
    prefix = np.concatenate(([0.0], np.cumsum(np.abs(y) ** 2)))
    idx = np.arange(L)
    return prefix[idx + m_len] - prefix[idx]


def window_residual_criterion(explained: np.ndarray, window_energy: np.ndarray) -> np.ndarray:
    """The *incorrect* window-only residual ``||y_k||^2 - explained(k)``.

    Returned (as a quantity to be **minimised**) purely so that the benchmark can
    report how often ranking by window residual disagrees with ranking by the
    full-record profile likelihood.  ``||y_k||^2`` depends on ``k``, so this is
    not the ML criterion; see ``exact_ml.py`` module docstring.
    """
    return np.asarray(window_energy, dtype=np.float64) - np.asarray(explained, dtype=np.float64)


# ----------------------------------------------------------------------
# Batched exact explained energy
# ----------------------------------------------------------------------
def batched_explained_positive_real(all_c: np.ndarray, e_x: float) -> np.ndarray:
    """``max_b [Re(b^H c_k)]_+^2 / E_x`` for every row of ``all_c``, in ``O(L B)``.

    The positive-real subproblem is separable and its optimum is attained at
    ``phi = 0``, so ``max_b [Re(b^H c)]_+ = sum_r max(|Re c_r|, |Im c_r|)``
    (``phase_sweep.max_positive_real``).  Fully vectorised, no search.
    """
    all_c = np.asarray(all_c, dtype=np.complex128)
    if all_c.ndim != 2:
        raise ValueError("all_c must have shape (n_windows, B)")
    if e_x <= 0:
        raise ValueError("E_x must be positive")
    total = np.maximum(np.abs(all_c.real), np.abs(all_c.imag)).sum(axis=1)
    return np.maximum(total, 0.0) ** 2 / float(e_x)


def batched_explained_complex(all_c: np.ndarray, e_x: float, *,
                              chunk: int = DEFAULT_CHUNK) -> np.ndarray:
    """``max_b |b^H c_k|^2 / E_x`` for every row of ``all_c``, in ``O(L B^2)``.

    Exact: see the module docstring for the piecewise-sinusoid argument.  The
    per-window event phases are sorted with ``np.argsort(kind="stable")`` and the
    sinusoid coefficients are evaluated at every interval midpoint, so the
    maximum returned is ``max_phi psi_{c_k}(phi)`` -- identical to
    ``phase_sweep.exact_phase_sweep(c_k).value`` up to floating-point
    associativity (verified to ``1e-12`` absolute in the test-suite).
    """
    all_c = np.asarray(all_c, dtype=np.complex128)
    if all_c.ndim != 2:
        raise ValueError("all_c must have shape (n_windows, B)")
    if e_x <= 0:
        raise ValueError("E_x must be positive")
    n_rows, n_blocks = all_c.shape
    if n_rows == 0:
        return np.empty(0, dtype=np.float64)
    chunk = int(chunk)
    if chunk < 1:
        raise ValueError("chunk must be positive")

    out = np.empty(n_rows, dtype=np.float64)
    for start in range(0, n_rows, chunk):
        stop = min(start + chunk, n_rows)
        out[start:stop] = _explained_complex_chunk(all_c[start:stop], e_x)
    return out


def _explained_complex_chunk(c_chunk: np.ndarray, e_x: float) -> np.ndarray:
    """Vectorised exact ``max_phi psi`` for a block of windows."""
    n_win, n_blk = c_chunk.shape
    p2 = c_chunk.real                                # [n, B]
    q2 = c_chunk.imag
    p = p2[:, None, :]                               # [n, 1, B] for broadcasting
    q = q2[:, None, :]

    # --- branch-switch events, one per component, ascending per window ---
    # Same definition as phase_sweep.switch_points_with_owners, including its
    # defensive clamp: np.mod can return exactly HALF_PI for a negative operand.
    events = np.mod(np.arctan2(q2, p2) - 0.25 * np.pi, HALF_PI)
    events = np.where(events >= HALF_PI, 0.0, events)
    events.sort(axis=1, kind="stable")               # [n, B]

    lo = np.concatenate([np.zeros((n_win, 1)), events], axis=1)              # [n, B+1]
    hi = np.concatenate([events, np.full((n_win, 1), HALF_PI)], axis=1)
    mid = 0.5 * (lo + hi)

    # --- sinusoid coefficients A, Bcoef of psi on each interval ---
    cos_m = np.cos(mid)[:, :, None]                  # [n, B+1, 1]
    sin_m = np.sin(mid)[:, :, None]
    real_part = p * cos_m + q * sin_m
    imag_part = q * cos_m - p * sin_m
    use_real = np.abs(real_part) >= np.abs(imag_part)
    sign_real = np.where(real_part < 0.0, -1.0, 1.0)
    sign_imag = np.where(imag_part < 0.0, -1.0, 1.0)
    A = np.where(use_real, sign_real * p, sign_imag * q).sum(axis=2)         # [n, B+1]
    Bcoef = np.where(use_real, sign_real * q, -sign_imag * p).sum(axis=2)

    # --- interior stationary points: only n = 0 can fall inside [0, pi/2) ---
    stationary_phase = np.arctan2(Bcoef, A)
    inside = (stationary_phase > lo) & (stationary_phase < hi)
    best_interior = np.where(inside, np.hypot(A, Bcoef), -np.inf).max(axis=1)

    # --- psi at every boundary, from the definition (O(B) each) ---
    boundaries = np.concatenate(
        [np.zeros((n_win, 1)), events, np.full((n_win, 1), HALF_PI)], axis=1)  # [n, B+2]
    cos_b = np.cos(boundaries)[:, :, None]
    sin_b = np.sin(boundaries)[:, :, None]
    real_b = p * cos_b + q * sin_b
    imag_b = q * cos_b - p * sin_b
    best_boundary = np.maximum(np.abs(real_b), np.abs(imag_b)).sum(axis=2).max(axis=1)

    best = np.maximum(best_boundary, best_interior)
    best = np.maximum(best, 0.0)          # psi >= 0 always; guards -inf for B == 0
    return best ** 2 / float(e_x)


def explained_energy(all_c: np.ndarray, e_x: float, gain_model: GainModel, *,
                     chunk: int = DEFAULT_CHUNK) -> np.ndarray:
    """Dispatch to the exact batched explained energy of ``gain_model``."""
    if gain_model is GainModel.COMPLEX:
        return batched_explained_complex(all_c, e_x, chunk=chunk)
    if gain_model is GainModel.POSITIVE_REAL:
        return batched_explained_positive_real(all_c, e_x)
    raise ValueError(f"unknown gain model {gain_model!r}")


def scan_explained_energy(y: np.ndarray, x: np.ndarray, seg: Segmentation,
                          gain_model: GainModel, *,
                          k_candidates: Optional[Sequence[int]] = None,
                          chunk: int = DEFAULT_CHUNK) -> tuple[np.ndarray, np.ndarray]:
    """Exact explained energy over a window set.

    Returns ``(explained, ks)``.  When ``k_candidates`` is ``None`` every legal
    window is scanned through the ``O(L M)`` batched correlation; otherwise only
    the requested starts are correlated, at ``O(len(ks) M)``.
    """
    y = np.asarray(y, dtype=np.complex128).ravel()
    e_x = pulse_energy(x)
    if e_x <= 0:
        raise ValueError("reference pulse has zero energy")
    L = num_legal_windows(y.size, seg.M)

    if k_candidates is None:
        ks = np.arange(L, dtype=np.intp)
        all_c = fast_block_correlations(y, x, seg)
    else:
        ks = np.asarray(list(k_candidates), dtype=np.intp).ravel()
        if ks.size and (ks.min() < 0 or ks.max() > L - 1):
            raise ValueError(f"window starts must lie in [0, {L - 1}]")
        all_c = block_correlations_subset(y, x, seg, ks)

    return explained_energy(all_c, e_x, gain_model, chunk=chunk), ks


# ----------------------------------------------------------------------
# Exact ML over a window set
# ----------------------------------------------------------------------
@dataclass(frozen=True)
class ScanResult:
    """Exact joint ML over ``(k, b, g)`` restricted to a scanned window set."""

    k: int
    symbols: np.ndarray
    symbols_raw: np.ndarray
    gain: complex
    gain_gauged: complex
    gain_model: GainModel
    explained: float
    residual: float
    profile_nll: float
    profile_likelihood: float
    y_norm2: float
    e_x: float
    window_starts: np.ndarray
    window_explained: np.ndarray
    n_windows_scanned: int
    n_tied_windows: int
    elapsed_s: float

    @property
    def explained_all(self) -> np.ndarray:
        """Explained energy of every scanned window, aligned with ``window_starts``."""
        return self.window_explained


def _exact_ml_from_explained(y: np.ndarray, x: np.ndarray, seg: Segmentation,
                             gain_model: GainModel, explained: np.ndarray,
                             ks: np.ndarray, sigma: float,
                             started: float) -> ScanResult:
    """Finish an exact-ML solve from an already computed explained-energy array.

    The winning window's symbols and gain are obtained from the *tested* Stage-1
    ``solve_window``, so every gauge and tie-breaking convention comes from code
    that is already covered by 5000+ assertions; the batched scan above is used
    only to rank windows.
    """
    if explained.size == 0:
        raise ValueError("no window candidate to evaluate")
    e_x = pulse_energy(x)
    y = np.asarray(y, dtype=np.complex128).ravel()
    y_norm2 = float(np.vdot(y, y).real)

    best_index = int(np.argmax(explained))            # first maximum -> smallest k
    k_best = int(ks[best_index])
    c_best = block_correlations_subset(y, x, seg, [k_best])[0]
    sol = solve_window(c_best, e_x, gain_model)

    # Cross-check the batched ranking value against the tested per-window solve.
    if not np.isclose(sol.explained, float(explained[best_index]),
                      rtol=1e-9, atol=1e-9 * max(1.0, abs(sol.explained))):
        raise AssertionError(
            f"batched explained {explained[best_index]!r} disagrees with the "
            f"reference solve_window value {sol.explained!r} at k={k_best}")

    residual = y_norm2 - sol.explained
    return ScanResult(
        k=k_best,
        symbols=sol.symbols,
        symbols_raw=sol.symbols_raw,
        gain=sol.gain,
        gain_gauged=sol.gain_gauged,
        gain_model=GainModel(gain_model),
        explained=float(sol.explained),
        residual=float(residual),
        profile_nll=float(residual) / float(sigma) ** 2,
        profile_likelihood=float(-residual),
        y_norm2=y_norm2,
        e_x=float(e_x),
        window_starts=ks,
        window_explained=explained,
        n_windows_scanned=int(ks.size),
        n_tied_windows=int(np.count_nonzero(explained == explained[best_index])),
        elapsed_s=time.perf_counter() - started,
    )


def exact_ml_scan(y: np.ndarray, x: np.ndarray, seg: Segmentation,
                  gain_model: GainModel, *, sigma: float = 1.0,
                  k_candidates: Optional[Sequence[int]] = None,
                  chunk: int = DEFAULT_CHUNK) -> ScanResult:
    """Exact full-record profile ML over all legal windows (or a candidate set).

    ``k_candidates=None`` gives the **global** optimum of the discrete model and
    is the reference algorithm of Stage 3A.  Passing a candidate set gives the
    exact optimum *within that set*; no global claim is made then, and the caller
    must report the candidate-set size and its recall.
    """
    started = time.perf_counter()
    explained, ks = scan_explained_energy(y, x, seg, gain_model,
                                          k_candidates=k_candidates, chunk=chunk)
    return _exact_ml_from_explained(y, x, seg, gain_model, explained, ks,
                                    sigma, started)


def symbols_from_positive_real(all_c: np.ndarray) -> np.ndarray:
    """Batched ``b* = recover_symbols(c_k, 0)`` for every row (``(L, B)``).

    Only needed when per-window symbols are required for all windows; the
    benchmark asks for them at the winning window, where ``solve_window`` is
    used instead.
    """
    all_c = np.asarray(all_c, dtype=np.complex128)
    return np.stack([recover_symbols(all_c[i], 0.0) for i in range(all_c.shape[0])])
