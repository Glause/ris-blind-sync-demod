"""Numerical primitives for the RIS-modulated LFM inverse problem."""
from __future__ import annotations

from typing import Tuple
import numpy as np
from numpy.lib.stride_tricks import as_strided


def build_sliding_matrix(y: np.ndarray, pulse_length: int) -> np.ndarray:
    """Return the copied [M, N-M+1] sliding-window matrix."""
    y = np.ascontiguousarray(y, dtype=np.complex128)
    if pulse_length <= 0 or pulse_length > len(y):
        raise ValueError("pulse_length must be in [1, len(y)]")
    n_windows = len(y) - pulse_length + 1
    return as_strided(y, shape=(pulse_length, n_windows),
                      strides=(y.strides[0], y.strides[0])).copy()


def proj_simplex(values: np.ndarray) -> np.ndarray:
    """Euclidean projection onto {u >= 0, sum(u) = 1}."""
    values = np.asarray(values, dtype=float)
    if values.ndim != 1 or values.size == 0:
        raise ValueError("simplex projection expects a non-empty vector")
    sorted_values = np.sort(values)[::-1]
    cumulative = np.cumsum(sorted_values)
    indices = np.arange(1, values.size + 1)
    valid = sorted_values > (cumulative - 1.0) / indices
    rho = np.flatnonzero(valid)[-1]
    threshold = (cumulative[rho] - 1.0) / (rho + 1)
    return np.maximum(values - threshold, 0.0)


def hard_quantize(values: np.ndarray) -> np.ndarray:
    """Map complex values to the nearest axis point in {1, j, -1, -j}."""
    values = np.asarray(values)
    output = np.zeros(values.shape, dtype=np.complex128)
    real_axis = np.abs(values.real) >= np.abs(values.imag)
    real_sign = np.sign(values.real[real_axis])
    imag_sign = np.sign(values.imag[~real_axis])
    real_sign[real_sign == 0] = 1
    imag_sign[imag_sign == 0] = 1
    output[real_axis] = real_sign
    output[~real_axis] = 1j * imag_sign
    return output


def best_phase_acc(estimate: np.ndarray, truth: np.ndarray) -> Tuple[float, np.ndarray]:
    """Return symbol accuracy after resolving the four-fold global phase ambiguity."""
    best_accuracy, best_aligned = 0.0, estimate
    for phase in (1, 1j, -1, -1j):
        aligned = estimate * phase
        accuracy = float(np.mean(np.abs(aligned - truth) < 1e-3) * 100.0)
        if accuracy > best_accuracy:
            best_accuracy, best_aligned = accuracy, aligned
    return best_accuracy, best_aligned


def m_sign_init(window: np.ndarray, reference: np.ndarray) -> np.ndarray:
    """Fourth-power phase initialization for a candidate aligned window."""
    dechirped = window * np.conj(reference)
    phase = np.angle(np.sum(dechirped ** 4)) / 4.0
    rotated = dechirped * np.exp(-1j * phase)
    estimate = np.sign(rotated.real) + 1j * np.sign(rotated.imag)
    zero = (estimate.real == 0) & (estimate.imag == 0)
    estimate[zero] = 1 + 1j
    return estimate.astype(np.complex128)


def stci_coarse(windows: np.ndarray, reference: np.ndarray, *, return_statistic=False):
    """Short-time coherent-integration coarse delay estimate."""
    n_windows, pulse_length = windows.shape[1], windows.shape[0]
    integration_length = max(1, int(np.fix(pulse_length / 50)))
    dechirped = (windows * np.conj(reference)[:, None]).T
    cumulative = np.cumsum(dechirped, axis=1)
    if integration_length > 1:
        moving = cumulative[:, integration_length - 1:] - np.concatenate(
            [np.zeros((n_windows, 1), dtype=cumulative.dtype),
             cumulative[:, :-integration_length]], axis=1)
    else:
        moving = cumulative
    statistic = np.sum(np.abs(moving) ** 2, axis=1).real
    delay = int(np.argmax(statistic))
    return (delay, statistic) if return_statistic else delay


def expp_1d(windows: np.ndarray, reference: np.ndarray, modulation: np.ndarray,
            centre: int, gate_half_width: int, iterations: int = 60, *, extreme_point=True):
    """Extreme-point-promoting delay search on a gated probability simplex.

    The objective maximizes |v^H u|^2 + gamma ||u||^2 over the simplex.
    The increasing gamma schedule encourages one-hot delay hypotheses.
    Accelerated projected-gradient iterations are used as a practical heuristic;
    the objective is nonconcave and no global convergence guarantee is implied.
    """
    _, n_windows = windows.shape
    correlation = windows.conj().T @ (reference * modulation)
    correlation = correlation.copy()
    gate = np.abs(np.arange(n_windows) - centre) > gate_half_width
    correlation[gate] = 0
    norm_squared = float(np.linalg.norm(correlation) ** 2)
    if norm_squared < 1e-20:
        distribution = np.zeros(n_windows)
        distribution[centre] = 1.0
        return distribution, centre

    penalty = 1e-4 * norm_squared if extreme_point else 0.0
    lipschitz_scale = 2.0 * norm_squared
    distribution = np.zeros(n_windows)
    distribution[centre] = 1.0
    momentum_point = distribution.copy()
    momentum = 1.0

    for _ in range(iterations):
        inner_product = np.conj(np.vdot(momentum_point, correlation))
        gradient = -2.0 * np.real(correlation * inner_product) - 2.0 * penalty * momentum_point
        next_distribution = proj_simplex(
            momentum_point - gradient / (lipschitz_scale + 2.0 * penalty + 1e-8))
        next_momentum = (1.0 + np.sqrt(1.0 + 4.0 * momentum ** 2)) / 2.0
        momentum_point = next_distribution + (momentum - 1.0) / next_momentum * (
            next_distribution - distribution)
        distribution, momentum = next_distribution, next_momentum
        if extreme_point:
            penalty = min(penalty * 1.2, 2.0 * norm_squared)

    return distribution, int(np.argmax(distribution))


def _difference_gram_product(values: np.ndarray) -> np.ndarray:
    """Apply D^H D for the first-difference operator in O(M) time."""
    if values.size < 2:
        return np.zeros_like(values)
    output = np.empty_like(values)
    output[1:-1] = -values[:-2] + 2.0 * values[1:-1] - values[2:]
    output[0] = values[0] - values[1]
    output[-1] = values[-1] - values[-2]
    return output


def ls_expp_i(window: np.ndarray, reference: np.ndarray, initial: np.ndarray,
              alpha_tv: float, outer_iterations: int, inner_iterations: int, *,
              penalty_mode="homotopy"):
    """Homotopy-penalized alternating least-squares / projected modulation solver."""
    if outer_iterations < 1 or inner_iterations < 1:
        raise ValueError("outer_iterations and inner_iterations must be positive")
    if penalty_mode not in ("homotopy", "none", "fixed_terminal"):
        raise ValueError("Unknown modulation penalty mode")
    abs_reference_squared = np.abs(reference) ** 2
    reference_conjugate_observation = np.conj(reference) * window
    modulation = initial.copy().astype(np.complex128)
    gain = np.vdot(modulation, reference_conjugate_observation) / (
        np.vdot(modulation, abs_reference_squared * modulation) + 1e-8)
    homotopy = np.linspace(-1.0, 5.0, inner_iterations)
    base_curvature = float(np.max(abs_reference_squared))
    bound = np.sqrt(2.0) / 2.0
    rotate = np.exp(1j * np.pi / 4)
    inverse_rotate = np.exp(-1j * np.pi / 4)
    fixed_penalty = 2.5 * (float(np.abs(gain) ** 2) * base_curvature + 4.0 * alpha_tv + 1e-8) - 1.0

    for _ in range(outer_iterations):
        gain_squared = float(np.abs(gain) ** 2)
        curvature = gain_squared * base_curvature + 4.0 * alpha_tv + 1e-8
        for value in homotopy:
            penalty = (value * curvature / 2.0 - 1.0 if penalty_mode == "homotopy"
                       else fixed_penalty if penalty_mode == "fixed_terminal" else 0.0)
            step = 1.0 / (curvature + abs(penalty) + 1e-8)
            gradient = (gain_squared * abs_reference_squared * modulation
                        - np.conj(gain) * reference_conjugate_observation
                        + alpha_tv * _difference_gram_product(modulation)
                        - penalty * modulation)
            modulation -= step * gradient
            rotated = rotate * modulation
            modulation = inverse_rotate * (
                np.clip(rotated.real, -bound, bound)
                + 1j * np.clip(rotated.imag, -bound, bound))
        gain = np.vdot(modulation, reference_conjugate_observation) / (
            np.vdot(modulation, abs_reference_squared * modulation) + 1e-8)
    return modulation, gain


def score_window(window: np.ndarray, reference: np.ndarray, modulation: np.ndarray) -> float:
    """Matched-modulation score used to select among refined candidate windows."""
    return float(np.abs(np.vdot(window, reference * modulation)) ** 2)


def gated_correlation_argmax(windows, reference, modulation, centre, gate_half_width):
    """Exact fixed-modulation delay solution inside the current correlation gate."""
    correlation = windows.conj().T @ (reference * modulation)
    eligible = np.abs(np.arange(windows.shape[1])-centre) <= gate_half_width
    if not eligible.any():
        raise ValueError('Gate contains no legal windows')
    energy = float(np.vdot(correlation[eligible], correlation[eligible]).real)
    delay = int(centre) if energy < 1e-20 else int(np.argmax(np.where(eligible, np.abs(correlation)**2, -np.inf)))
    distribution = np.zeros(windows.shape[1]); distribution[delay] = 1.
    return distribution, delay


def score_candidate(window, reference, modulation, *, mode='raw', alpha_tv=6., record_energy=0.):
    """Candidate ranking; regularized uses the exact zero-stabilizer full-record profile."""
    if mode == 'raw':
        return score_window(window, reference, modulation)
    if mode == 'hard':
        template = reference * hard_quantize(modulation)
        return float(abs(np.vdot(template,window))**2 / np.vdot(template,template).real)
    template = reference * modulation
    numerator = float(abs(np.vdot(template,window))**2)
    denominator = float(np.vdot(template,template).real)
    if mode == 'profile':
        return numerator/(denominator+1e-8)
    if mode == 'regularized':
        improvement = numerator/denominator if denominator > 1e-30 else 0.
        return -.5*(record_energy-improvement)-alpha_tv/2*float(np.sum(abs(np.diff(modulation))**2))
    raise ValueError('Unknown candidate ranking mode')
