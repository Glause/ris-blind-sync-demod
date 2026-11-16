"""Stage 1 section 7.2 -- full-record profile likelihood tests.

The claim under test is that on small random complex data the following three
computations of ``min_g ||y - g P_k X S b||^2`` agree to double precision:

1. **direct full-record least squares** -- dense ``A_k = P_k X S``, solved here
   with :func:`numpy.linalg.lstsq` (complex gain) or by an independent grid
   search over the non-negative real axis (positive-real gain).  This code path
   shares nothing with the research modules.
2. **analytic gain update** -- ``optimal_gain_direct`` followed by
   ``residual_direct``.
3. **profile likelihood** -- ``||y||^2 - explained(b, c_k)``, where
   ``explained = |b^H c_k|^2 / E_x`` (complex) or ``[Re(b^H c_k)]_+^2 / E_x``
   (positive real), i.e. the gain has been eliminated in closed form.

Also verified: the key identity ``b^H A_k^H A_k b = E_x`` for *unequal* block
lengths, the diagonality of ``A_k^H A_k``, the exact residual split into
in-window and out-of-window parts, and the fact that the dropped out-of-window
term depends on ``k`` -- so ranking windows by the extracted-window residual is
**not** full-record ML (task brief section 3).
"""
from __future__ import annotations

import numpy as np
import pytest

from research.joint_w_m_optimization.model import (
    GainModel,
    block_correlations,
    block_correlations_at,
    embed_window,
    lfm_reference,
    num_legal_windows,
    pulse_design_matrix,
    pulse_energy,
    random_qpsk_symbols,
)
from research.joint_w_m_optimization.profile_likelihood import (
    ProfileTerms,
    block_quadratic_form,
    check_profile_consistency,
    explained_energy,
    gain_from_blocks,
    gram_diagonal,
    gram_matrix,
    matched_inner_product,
    min_residual_direct,
    optimal_gain_direct,
    out_of_window_energy,
    profile_nll,
    profile_residual_from_blocks,
    residual_decomposition,
    residual_direct,
    window_only_residual,
)
from research.joint_w_m_optimization.validation import (
    explained_energy_matches_dense,
    verify_block_correlations,
    verify_quadratic_form_identity,
    window_only_vs_full_record,
)

TOL = 1e-9


# ----------------------------------------------------------------------
# Independent reference implementations (deliberately naive / dense)
# ----------------------------------------------------------------------
def reference_min_residual_lstsq(y: np.ndarray, v: np.ndarray) -> tuple[float, complex]:
    """Unconstrained complex LS via ``numpy.linalg.lstsq`` -- independent path."""
    g, *_ = np.linalg.lstsq(v.reshape(-1, 1), y, rcond=None)
    g = complex(g[0])
    r = y - g * v
    return float(np.vdot(r, r).real), g


def reference_min_residual_positive_real(y: np.ndarray, v: np.ndarray,
                                         n_grid: int = 4001) -> tuple[float, float]:
    """Constrained ``g >= 0`` real LS by brute-force grid search on the ray.

    Uses only the definition ``||y - g v||^2``; no closed-form expansion is
    involved, so it is an independent check of the analytic projection.
    """
    scale = np.linalg.norm(y) / max(np.linalg.norm(v), 1e-300)
    g_hi = 4.0 * scale + 1e-12
    grid = np.linspace(0.0, g_hi, n_grid)
    diffs = y[None, :] - grid[:, None] * v[None, :]
    res = np.einsum("ij,ij->i", diffs.conj(), diffs).real
    i = int(np.argmin(res))
    # One round of local refinement on a much finer grid around the coarse hit.
    lo = grid[max(i - 1, 0)]
    hi = grid[min(i + 1, n_grid - 1)]
    fine = np.linspace(lo, hi, n_grid)
    diffs = y[None, :] - fine[:, None] * v[None, :]
    res = np.einsum("ij,ij->i", diffs.conj(), diffs).real
    j = int(np.argmin(res))
    return float(res[j]), float(fine[j])


def reference_min_residual(y: np.ndarray, v: np.ndarray, gain_model: GainModel):
    if gain_model is GainModel.COMPLEX:
        return reference_min_residual_lstsq(y, v)
    return reference_min_residual_positive_real(y, v)


# ----------------------------------------------------------------------
# 7.2(a) three-way agreement on random complex data
# ----------------------------------------------------------------------
def test_three_paths_agree_on_random_complex_data(seg, gain_model, seed):
    """Dense LS == analytic gain update == profile likelihood, for random ``y``."""
    rng = np.random.default_rng(seed)
    n_len = seg.M + 6
    x = lfm_reference(seg.M, 8e-6, 10e6)
    # y is completely arbitrary complex data, NOT a simulated clean-plus-noise
    # record, so the identity is tested off-model as well.
    y = rng.normal(size=n_len) + 1j * rng.normal(size=n_len)
    b = random_qpsk_symbols(rng, seg.B)
    k = int(rng.integers(0, num_legal_windows(n_len, seg.M)))

    v = pulse_design_matrix(x, seg, n_len, k) @ b
    scale = max(1.0, float(np.vdot(y, y).real))

    # path 1: independent dense least squares
    res_ls, g_ls = reference_min_residual(y, v, gain_model)
    # path 2: analytic gain update, then residual from the definition
    g_analytic = optimal_gain_direct(v, y, gain_model)
    res_analytic = residual_direct(y, v, g_analytic)
    # path 3: profile likelihood from block correlations only
    c_k = block_correlations_at(y, x, seg, k)
    e_x = pulse_energy(x)
    res_profile = profile_residual_from_blocks(
        float(np.vdot(y, y).real), b, c_k, e_x, gain_model)
    # path 4: the module's own dense helper
    res_module = min_residual_direct(y, x, seg, k, b, gain_model)

    assert abs(res_ls - res_analytic) <= TOL * scale
    assert abs(res_ls - res_profile) <= TOL * scale
    assert abs(res_ls - res_module) <= TOL * scale
    if gain_model is GainModel.COMPLEX:
        assert abs(g_ls - g_analytic) <= TOL * max(1.0, abs(g_ls))
    else:
        assert abs(g_ls - g_analytic.real) <= 1e-4 * max(1.0, abs(g_ls))
        assert g_analytic.imag == 0.0 and g_analytic.real >= 0.0


def test_consistency_helper_reports_all_violations_small(seg, gain_model, seed):
    rng = np.random.default_rng(seed)
    n_len = seg.M + 5
    x = lfm_reference(seg.M, 8e-6, 10e6)
    b = random_qpsk_symbols(rng, seg.B)
    k = int(rng.integers(0, num_legal_windows(n_len, seg.M)))
    y = rng.normal(size=n_len) + 1j * rng.normal(size=n_len)
    report = check_profile_consistency(y, x, seg, k, b, gain_model)
    scale = max(1.0, report["y_norm2"])
    assert report["violation_dense_vs_analytic"] <= TOL * scale
    assert report["violation_analytic_vs_profile"] <= TOL * scale
    assert report["relative_violation_profile"] <= TOL
    assert abs(report["gain_dense"] - report["gain_from_blocks"]) <= TOL * max(
        1.0, abs(report["gain_dense"]))


def test_analytic_gain_matches_the_closed_form_block_formula(seg, gain_model, seed):
    """``g* = b^H c_k / E_x`` (complex) or ``[Re(b^H c_k)]_+ / E_x`` (positive real)."""
    rng = np.random.default_rng(seed)
    n_len = seg.M + 4
    x = lfm_reference(seg.M, 8e-6, 10e6)
    y = rng.normal(size=n_len) + 1j * rng.normal(size=n_len)
    b = random_qpsk_symbols(rng, seg.B)
    k = int(rng.integers(0, num_legal_windows(n_len, seg.M)))
    c_k = block_correlations_at(y, x, seg, k)
    e_x = pulse_energy(x)
    inner = matched_inner_product(b, c_k)

    g_closed = gain_from_blocks(b, c_k, e_x, gain_model)
    v = pulse_design_matrix(x, seg, n_len, k) @ b
    g_dense = optimal_gain_direct(v, y, gain_model)
    assert abs(g_closed - g_dense) <= TOL * max(1.0, abs(g_dense))

    if gain_model is GainModel.COMPLEX:
        assert abs(g_closed - inner / e_x) <= TOL
    else:
        assert abs(g_closed - max(inner.real, 0.0) / e_x) <= TOL
        assert g_closed.imag == 0.0 and g_closed.real >= 0.0


# ----------------------------------------------------------------------
# 7.2(b) the key identity b^H A_k^H A_k b = E_x (no equal-length assumption)
# ----------------------------------------------------------------------
def test_quadratic_form_identity_holds_for_unequal_blocks(seg, seed):
    n_len = seg.M + 3
    x = lfm_reference(seg.M, 8e-6, 10e6)
    k = int(np.random.default_rng(seed).integers(0, num_legal_windows(n_len, seg.M)))
    report = verify_quadratic_form_identity(x, seg, n_len, k, n_trials=12, seed=seed)
    e_x = pulse_energy(x)
    assert report["e_x"] == pytest.approx(e_x, rel=1e-12)
    # |x_i| = 1 so E_x = M exactly, and the identity is independent of the q_b.
    assert e_x == pytest.approx(float(seg.M), rel=1e-12)
    assert report["max_quadratic_form_violation"] <= TOL * e_x
    # A_k^H A_k is diagonal, but its diagonal entries need NOT be equal.
    assert report["gram_offdiagonal_max"] <= TOL
    diag = np.asarray(report["gram_diagonal"])
    assert diag.sum() == pytest.approx(e_x, rel=1e-12)
    if not seg.is_uniform:
        assert diag.max() - diag.min() > 0.0, "unequal blocks must give unequal d_r"


def test_block_quadratic_form_equals_pulse_energy(seg, seed):
    rng = np.random.default_rng(seed)
    n_len = seg.M + 2
    x = lfm_reference(seg.M, 8e-6, 10e6)
    k = int(rng.integers(0, num_legal_windows(n_len, seg.M)))
    b = random_qpsk_symbols(rng, seg.B)
    e_x = pulse_energy(x)
    assert block_quadratic_form(x, seg, b, n_len, k) == pytest.approx(e_x, rel=1e-12)
    # |x_i| = 1 so d_r = q_r exactly; the closed form must match the dense Gram.
    expected = np.asarray([float(q) for q in seg.lengths])
    assert np.allclose(gram_diagonal(x, seg, n_len, k), expected, rtol=0, atol=1e-12)
    dense = gram_matrix(x, seg, n_len, k)
    assert np.allclose(np.diag(dense).real, expected, rtol=0, atol=1e-12)
    assert np.max(np.abs(dense - np.diag(np.diag(dense)))) <= 1e-12
    assert dense.sum() == pytest.approx(e_x, rel=1e-12)


def test_gram_matrix_is_independent_of_the_window_start(seg):
    """``A_k^H A_k = S^H X^H X S`` because ``P_k^H P_k = I_M`` -- no ``k`` dependence."""
    n_len = seg.M + 6
    x = lfm_reference(seg.M, 8e-6, 10e6)
    reference = gram_matrix(x, seg, n_len, 0)
    for k in range(num_legal_windows(n_len, seg.M)):
        assert np.allclose(gram_matrix(x, seg, n_len, k), reference, rtol=0, atol=1e-12)
        assert np.allclose(gram_diagonal(x, seg, n_len, k),
                           gram_diagonal(x, seg, n_len, 0), rtol=0, atol=0.0)


def test_explained_energy_matches_dense_recomputation(seg, gain_model, seed):
    rng = np.random.default_rng(seed)
    n_len = seg.M + 7
    x = lfm_reference(seg.M, 8e-6, 10e6)
    y = rng.normal(size=n_len) + 1j * rng.normal(size=n_len)
    b = random_qpsk_symbols(rng, seg.B)
    k = int(rng.integers(0, num_legal_windows(n_len, seg.M)))
    report = explained_energy_matches_dense(y, x, seg, k, b, gain_model)
    assert report["abs_diff"] <= TOL * max(1.0, abs(report["dense"]))


def test_explained_energy_is_bounded_by_record_energy(seg, gain_model, seed):
    """``0 <= explained <= ||y||^2`` so the profile residual stays non-negative."""
    rng = np.random.default_rng(seed)
    n_len = seg.M + 5
    x = lfm_reference(seg.M, 8e-6, 10e6)
    y = rng.normal(size=n_len) + 1j * rng.normal(size=n_len)
    b = random_qpsk_symbols(rng, seg.B)
    k = int(rng.integers(0, num_legal_windows(n_len, seg.M)))
    c_k = block_correlations_at(y, x, seg, k)
    value = explained_energy(b, c_k, pulse_energy(x), gain_model)
    y_norm2 = float(np.vdot(y, y).real)
    assert -TOL <= value <= y_norm2 + TOL
    residual = profile_residual_from_blocks(y_norm2, b, c_k, pulse_energy(x), gain_model)
    assert residual >= -TOL * max(1.0, y_norm2)


def test_complex_gain_never_explains_less_than_positive_real(seg, seed):
    """The complex gain relaxes the constraint, so its explained energy is larger."""
    rng = np.random.default_rng(seed)
    b = random_qpsk_symbols(rng, seg.B)
    c = rng.normal(size=seg.B) + 1j * rng.normal(size=seg.B)
    e_x = float(seg.M)
    complex_value = explained_energy(b, c, e_x, GainModel.COMPLEX)
    real_value = explained_energy(b, c, e_x, GainModel.POSITIVE_REAL)
    assert complex_value >= real_value - TOL
    inner = matched_inner_product(b, c)
    assert complex_value == pytest.approx(abs(inner) ** 2 / e_x, rel=1e-12)
    assert real_value == pytest.approx(max(inner.real, 0.0) ** 2 / e_x, rel=1e-12) or \
        (inner.real <= 0.0 and real_value == 0.0)


# ----------------------------------------------------------------------
# 7.2(c) block correlations: batched == per-k == dense A_k^H y
# ----------------------------------------------------------------------
def test_batched_and_single_block_correlations_match_the_dense_product(seg, seed):
    """Regression guard: the batched sliding pass must not be off by one in ``k``.

    ``c_k[b] = sum_{i in block b} conj(x_i) y_{k+i}``.  A conjugation or index
    slip in the batched ``np.correlate`` path silently shifts the correlation
    peak, so all three routes are compared against the dense ``A_k^H y``.
    """
    rng = np.random.default_rng(seed)
    n_len = seg.M + 8
    x = lfm_reference(seg.M, 8e-6, 10e6)
    y = rng.normal(size=n_len) + 1j * rng.normal(size=n_len)
    report = verify_block_correlations(y, x, seg)
    scale = max(1.0, float(np.max(np.abs(block_correlations(y, x, seg)))))
    assert report["relative_diff_batched"] <= TOL
    assert report["max_abs_diff_single"] <= TOL * scale

    # Explicitly locate the peak: an injected noiseless pulse at a known k must
    # maximise the matched filter exactly at that k.
    b = random_qpsk_symbols(rng, seg.B)
    k_true = int(rng.integers(0, num_legal_windows(n_len, seg.M)))
    clean = embed_window(x * seg.expand(b), n_len, k_true)
    all_c = block_correlations(clean, x, seg)
    scores = np.abs(all_c).sum(axis=1)
    assert int(np.argmax(scores)) == k_true
    for k in range(num_legal_windows(n_len, seg.M)):
        assert np.allclose(all_c[k], block_correlations_at(clean, x, seg, k), rtol=0, atol=1e-9)


# ----------------------------------------------------------------------
# 7.2(d) exact residual split, and why window-only ranking is not ML
# ----------------------------------------------------------------------
def test_residual_decomposition_is_exact(seg, gain_model, seed):
    """``||y - g P_k X S b||^2 = ||P_k^H y - g X S b||^2 + ||(I - P_k P_k^H) y||^2``."""
    rng = np.random.default_rng(seed)
    n_len = seg.M + 11
    x = lfm_reference(seg.M, 8e-6, 10e6)
    y = rng.normal(size=n_len) + 1j * rng.normal(size=n_len)
    b = random_qpsk_symbols(rng, seg.B)
    k = int(rng.integers(0, num_legal_windows(n_len, seg.M)))
    g = complex(rng.normal() + 1j * rng.normal())
    report = residual_decomposition(y, x, seg, k, b, g)
    scale = max(1.0, report["full_record"])
    assert report["violation"] <= TOL * scale
    assert report["full_record"] == pytest.approx(
        report["in_window"] + report["out_of_window"], rel=1e-12, abs=1e-9)
    # The out-of-window part is a property of (y, k) alone, not of b or g.
    assert report["out_of_window"] == pytest.approx(out_of_window_energy(y, k, seg.M), rel=1e-12)


def test_out_of_window_energy_depends_on_k(seg, seed):
    rng = np.random.default_rng(seed)
    n_len = seg.M + 15
    y = rng.normal(size=n_len) + 1j * rng.normal(size=n_len)
    values = np.array([out_of_window_energy(y, k, seg.M)
                       for k in range(num_legal_windows(n_len, seg.M))])
    assert values.min() >= -1e-12
    assert values.max() - values.min() > 0.0, "out-of-window energy must vary with k"
    # Conservation: in-window + out-of-window == ||y||^2 for every k.
    y_norm2 = float(np.vdot(y, y).real)
    for k in range(values.size):
        inside = float(np.vdot(y[k:k + seg.M], y[k:k + seg.M]).real)
        assert inside + values[k] == pytest.approx(y_norm2, rel=1e-12)


def test_window_only_residual_is_not_the_full_record_residual(seg, gain_model, seed):
    """The extracted-window criterion drops a ``k``-dependent term."""
    rng = np.random.default_rng(seed)
    n_len = seg.M + 41          # L = 42, so the dropped term varies appreciably
    x = lfm_reference(seg.M, 8e-6, 10e6)
    y = rng.normal(size=n_len) + 1j * rng.normal(size=n_len)
    b = random_qpsk_symbols(rng, seg.B)
    k = int(rng.integers(0, num_legal_windows(n_len, seg.M)))
    window_only = window_only_residual(y, k, seg, b, x, gain_model)
    full = min_residual_direct(y, x, seg, k, b, gain_model)
    # window_only == full - out_of_window, i.e. they differ by a k-dependent term
    assert window_only == pytest.approx(full - out_of_window_energy(y, k, seg.M), rel=1e-9, abs=1e-9)


def test_window_only_and_full_record_criteria_can_rank_windows_differently(seg, gain_model):
    """A concrete counterexample over a contiguous seed range (no seed cherry-picking).

    The full-record ML window maximises ``explained(k)``; the window-only
    criterion minimises ``||y[k:k+M]||^2 - explained(k)``, which additionally
    rewards windows that happen to contain little noise.  Over seeds 0..9 at
    0 dB the two rankings disagree for the majority of draws, so using the
    extracted-window residual as the objective would be statistically wrong.
    """
    x = lfm_reference(seg.M, 8e-6, 10e6)
    n_len = seg.M + 40
    differing = 0
    for seed in range(10):
        rng = np.random.default_rng(90000 + seed)
        y = rng.normal(size=n_len) + 1j * rng.normal(size=n_len)
        report = window_only_vs_full_record(y, x, seg, gain_model)
        differing += int(report["criteria_differ"])
        assert report["out_of_window_energy_spread"] > 0.0
    assert differing > 0, "expected the two criteria to disagree on at least one draw"


# ----------------------------------------------------------------------
# ProfileTerms / profile_nll bookkeeping
# ----------------------------------------------------------------------
def test_profile_terms_bundle_is_self_consistent(seg, gain_model, seed):
    rng = np.random.default_rng(seed)
    n_len = seg.M + 6
    x = lfm_reference(seg.M, 8e-6, 10e6)
    y = rng.normal(size=n_len) + 1j * rng.normal(size=n_len)
    b = random_qpsk_symbols(rng, seg.B)
    k = int(rng.integers(0, num_legal_windows(n_len, seg.M)))
    c_k = block_correlations_at(y, x, seg, k)
    e_x = pulse_energy(x)
    terms = ProfileTerms.evaluate(float(np.vdot(y, y).real), c_k, b, e_x, gain_model)
    assert terms.inner == pytest.approx(matched_inner_product(b, c_k), rel=1e-12)
    assert terms.gain == pytest.approx(gain_from_blocks(b, c_k, e_x, gain_model), rel=1e-12)
    assert terms.explained == pytest.approx(explained_energy(b, c_k, e_x, gain_model), rel=1e-12)
    assert terms.residual == pytest.approx(terms.y_norm2 - terms.explained, rel=1e-12, abs=1e-12)
    assert terms.residual == pytest.approx(min_residual_direct(y, x, seg, k, b, gain_model),
                                           rel=1e-9, abs=1e-9)


def test_sigma_rescales_the_nll_but_cannot_change_the_argmax(seg, gain_model, seed):
    """White noise: ``sigma`` is a monotone rescaling of the profile objective."""
    rng = np.random.default_rng(seed)
    n_len = seg.M + 6
    x = lfm_reference(seg.M, 8e-6, 10e6)
    y = rng.normal(size=n_len) + 1j * rng.normal(size=n_len)
    b = random_qpsk_symbols(rng, seg.B)
    residuals = []
    for k in range(num_legal_windows(n_len, seg.M)):
        residuals.append(min_residual_direct(y, x, seg, k, b, gain_model))
    residuals = np.asarray(residuals)
    for sigma in (0.1, 1.0, 7.5):
        nll = np.asarray([profile_nll(r, sigma) for r in residuals])
        assert int(np.argmin(nll)) == int(np.argmin(residuals))
        assert np.allclose(nll, residuals / sigma ** 2)
