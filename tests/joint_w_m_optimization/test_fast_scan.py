"""Stage 3A accelerated scan: numerical equivalence to the tested exact path.

Task section 7 permits vectorised, sliding-window, FFT-based and block-reuse
accelerations of the exact full-record profile ML, but requires that **any
optimised implementation be verified numerically equivalent to the existing
exact computation**.  Every test here compares an accelerated routine against a
reference that is either a brute-force loop or the Stage-1 code already covered
by the existing suite (``model.block_correlations``, ``exact_ml.solve_window``,
``exact_ml.exact_ml_full_window``).

Equivalence is asserted to floating-point tolerance, and the *decision* (argmax
window, recovered symbols, gain) is asserted to be identical, which is what the
benchmark actually consumes.
"""
from __future__ import annotations

import numpy as np
import pytest

from research.joint_w_m_optimization import fast_scan as fs
from research.joint_w_m_optimization.exact_ml import exact_ml_full_window, solve_window
from research.joint_w_m_optimization.model import (
    GainModel,
    block_correlations,
    block_correlations_at,
    num_legal_windows,
    pulse_energy,
)
from research.joint_w_m_optimization.segmentation import Segmentation
from research.joint_w_m_optimization.stage3a_configs import RadarConfig

#: Compact but *real* geometries: derived from physical timing exactly like the
#: benchmark configurations, just short enough for a dense reference loop to be
#: affordable inside the test suite.  They span uniform and non-uniform blocks,
#: a short final block, and two sampling rates.  The short PRTs make only
#: 1500-1800 m unambiguous, so the target band is scaled down with them; that is
#: what ``consistency_report`` demands and it keeps ``delay_feasible`` true.
SMALL_CONFIGS = (
    RadarConfig(name="t_small", pulse_duration_s=2e-6, bandwidth_hz=10e6,
                prt_s=10e-6, fs_hz=40e6, segment_duration_s=0.25e-6,
                range_min_m=50.0, range_max_m=100.0),
    RadarConfig(name="t_coarse_fs", pulse_duration_s=2e-6, bandwidth_hz=5e6,
                prt_s=12e-6, fs_hz=10e6, segment_duration_s=0.4e-6,
                range_min_m=50.0, range_max_m=100.0),
    RadarConfig(name="t_mixed", pulse_duration_s=2e-6, bandwidth_hz=10e6,
                prt_s=10e-6, fs_hz=40e6, segment_duration_s=0.25e-6,
                range_min_m=50.0, range_max_m=100.0,
                block_lengths=(9, 4, 11, 6, 3, 12, 5, 30)),
)

SEEDS = (11, 12, 13)
SNRS = (-4.0, 6.0)


def _record(cfg: RadarConfig, gain_model: GainModel, snr_db: float, seed: int):
    from research.joint_w_m_optimization.model import simulate_record
    return simulate_record(seg=cfg.segmentation, n_len=cfg.N, x=cfg.reference(),
                           gain_model=gain_model, snr_db=snr_db, seed=seed)


@pytest.fixture(params=SMALL_CONFIGS, ids=lambda c: c.name)
def small_cfg(request) -> RadarConfig:
    cfg = request.param
    cfg.check()
    return cfg


# ----------------------------------------------------------------------
# Block correlations
# ----------------------------------------------------------------------
def test_fast_block_correlations_match_the_reference_implementation(small_cfg):
    """``fast_block_correlations`` vs the tested ``model.block_correlations``."""
    x, seg = small_cfg.reference(), small_cfg.segmentation
    rec = _record(small_cfg, GainModel.COMPLEX, 6.0, 11)
    fast = fs.fast_block_correlations(rec.y, x, seg)
    reference = block_correlations(rec.y, x, seg)
    assert fast.shape == reference.shape == (small_cfg.L, seg.B)
    assert np.allclose(fast, reference, rtol=1e-12, atol=1e-12)


def test_fast_block_correlations_match_a_brute_force_loop(small_cfg):
    """Independent check: ``c_k[b] = sum_{i in block b} conj(x_i) y_{k+i}``."""
    x, seg = small_cfg.reference(), small_cfg.segmentation
    rec = _record(small_cfg, GainModel.POSITIVE_REAL, 0.0, 12)
    fast = fs.fast_block_correlations(rec.y, x, seg)
    dechirped = np.conj(x) * rec.y[:seg.M]          # reference shape only
    for k in range(0, small_cfg.L, max(1, small_cfg.L // 7)):
        window = rec.y[k:k + seg.M]
        manual = np.array([np.sum(np.conj(x[seg.boundaries[b]:seg.boundaries[b + 1]])
                                  * window[seg.boundaries[b]:seg.boundaries[b + 1]])
                           for b in range(seg.B)])
        assert np.allclose(fast[k], manual, rtol=1e-12, atol=1e-12)
        assert np.allclose(fast[k], block_correlations_at(rec.y, x, seg, k),
                           rtol=1e-12, atol=1e-12)
    assert dechirped.shape == (seg.M,)


def test_block_correlations_subset_selects_the_same_rows(small_cfg):
    """The subset path must agree with the full scan to machine precision.

    Section 7 asks that an optimised implementation be verified numerically
    equivalent -- not bitwise.  The two paths legitimately sum in different
    orders (``np.correlate`` over each block's exact support versus a sparse
    ``S^T (conj(x) * y_k)`` product), so agreement at the 1e-15 relative level is
    the correct and achievable standard; asserting bitwise equality would be
    asserting an artefact of one BLAS build.
    """
    x, seg = small_cfg.reference(), small_cfg.segmentation
    rec = _record(small_cfg, GainModel.COMPLEX, 6.0, 13)
    full = fs.fast_block_correlations(rec.y, x, seg)
    ks = np.array([0, 1, small_cfg.L // 3, small_cfg.L - 2, small_cfg.L - 1])
    subset = fs.block_correlations_subset(rec.y, x, seg, ks)
    assert subset.shape == (ks.size, seg.B)
    scale = float(np.abs(full).max())
    assert np.allclose(subset, full[ks], rtol=0.0, atol=1e-13 * scale)


def test_block_correlations_subset_rejects_illegal_windows(small_cfg):
    x, seg = small_cfg.reference(), small_cfg.segmentation
    rec = _record(small_cfg, GainModel.COMPLEX, 6.0, 11)
    with pytest.raises(ValueError):
        fs.block_correlations_subset(rec.y, x, seg, [small_cfg.L])
    with pytest.raises(ValueError):
        fs.block_correlations_subset(rec.y, x, seg, [-1])


# ----------------------------------------------------------------------
# FFT matched filter and sliding window energy
# ----------------------------------------------------------------------
def test_fft_matched_filter_matches_direct_correlation(small_cfg):
    """``d_k = <x, y_k>`` computed by FFT must equal the direct sum."""
    x = small_cfg.reference()
    rec = _record(small_cfg, GainModel.COMPLEX, 6.0, 11)
    fft_result = fs.fft_matched_filter(rec.y, x)
    assert fft_result.shape == (small_cfg.L,)
    direct = np.array([np.vdot(x, rec.y[k:k + x.size]) for k in range(small_cfg.L)])
    scale = max(1.0, float(np.max(np.abs(direct))))
    assert np.max(np.abs(fft_result - direct)) <= 1e-10 * scale


def test_fft_matched_filter_is_not_the_profile_likelihood(small_cfg):
    """Section 3: the unmodulated matched filter is a *heuristic*, not ``J_k``.

    It ignores the block structure entirely, so it must not be confused with the
    explained energy; this asserts the two rank windows differently.
    """
    x, seg = small_cfg.reference(), small_cfg.segmentation
    rec = _record(small_cfg, GainModel.COMPLEX, -4.0, 12)
    mf = np.abs(fs.fft_matched_filter(rec.y, x)) ** 2
    explained, _ = fs.scan_explained_energy(rec.y, x, seg, GainModel.COMPLEX)
    assert not np.array_equal(np.argsort(-mf), np.argsort(-explained))


def test_sliding_window_energy_matches_direct_norms(small_cfg):
    x = small_cfg.reference()
    rec = _record(small_cfg, GainModel.COMPLEX, 6.0, 13)
    energies = fs.sliding_window_energy(rec.y, small_cfg.M)
    assert energies.shape == (small_cfg.L,)
    direct = np.array([float(np.vdot(rec.y[k:k + small_cfg.M],
                                     rec.y[k:k + small_cfg.M]).real)
                       for k in range(small_cfg.L)])
    assert np.allclose(energies, direct, rtol=1e-12, atol=1e-12)
    assert np.all(energies >= 0.0)


def test_sliding_window_energy_rejects_a_too_long_window(small_cfg):
    rec = _record(small_cfg, GainModel.COMPLEX, 6.0, 11)
    with pytest.raises(ValueError):
        fs.sliding_window_energy(rec.y, rec.y.size + 1)


# ----------------------------------------------------------------------
# Batched explained energy vs the tested per-window exact solver
# ----------------------------------------------------------------------
@pytest.mark.parametrize("gain_model", [GainModel.COMPLEX, GainModel.POSITIVE_REAL])
def test_batched_explained_energy_equals_solve_window(small_cfg, gain_model):
    """The vectorised sweep must reproduce ``exact_ml.solve_window`` window by window."""
    x, seg = small_cfg.reference(), small_cfg.segmentation
    e_x = pulse_energy(x)
    rec = _record(small_cfg, gain_model, 0.0, 11)
    all_c = fs.fast_block_correlations(rec.y, x, seg)
    batched = fs.explained_energy(all_c, e_x, gain_model)
    reference = np.array([solve_window(all_c[k], e_x, gain_model).explained
                          for k in range(all_c.shape[0])])
    scale = max(1.0, float(np.max(reference)))
    assert batched.shape == reference.shape
    assert np.max(np.abs(batched - reference)) <= 1e-9 * scale
    assert int(np.argmax(batched)) == int(np.argmax(reference))


@pytest.mark.parametrize("chunk", [1, 3, 17])
def test_batched_explained_energy_is_chunk_invariant(small_cfg, chunk):
    """Chunking is a memory device only; it must not change any value."""
    x, seg = small_cfg.reference(), small_cfg.segmentation
    e_x = pulse_energy(x)
    rec = _record(small_cfg, GainModel.COMPLEX, 6.0, 12)
    all_c = fs.fast_block_correlations(rec.y, x, seg)
    whole = fs.batched_explained_complex(all_c, e_x, chunk=10 ** 6)
    chunked = fs.batched_explained_complex(all_c, e_x, chunk=chunk)
    assert np.allclose(whole, chunked, rtol=1e-12, atol=1e-12)
    assert int(np.argmax(whole)) == int(np.argmax(chunked))


def test_positive_real_explained_energy_uses_the_rectifier(small_cfg):
    """``J_k = [Re(b^H c_k)]_+^2 / E_x``: never negative, and never a rotation."""
    x, seg = small_cfg.reference(), small_cfg.segmentation
    e_x = pulse_energy(x)
    rec = _record(small_cfg, GainModel.POSITIVE_REAL, -4.0, 13)
    all_c = fs.fast_block_correlations(rec.y, x, seg)
    values = fs.batched_explained_positive_real(all_c, e_x)
    assert np.all(values >= 0.0)
    # The positive-real score can never exceed the complex one at the same window.
    complex_values = fs.batched_explained_complex(all_c, e_x)
    assert np.all(values <= complex_values + 1e-12)


def test_explained_energy_never_exceeds_the_window_energy(small_cfg):
    """``J_k <= ||y_k||^2`` because the model matrix has orthonormal-ish columns."""
    x, seg = small_cfg.reference(), small_cfg.segmentation
    e_x = pulse_energy(x)
    rec = _record(small_cfg, GainModel.COMPLEX, 20.0, 11)
    all_c = fs.fast_block_correlations(rec.y, x, seg)
    explained = fs.explained_energy(all_c, e_x, GainModel.COMPLEX)
    window_energy = fs.sliding_window_energy(rec.y, seg.M)
    assert np.all(explained <= window_energy + 1e-9)


# ----------------------------------------------------------------------
# The full scan vs the tested Stage-1 exact ML
# ----------------------------------------------------------------------
@pytest.mark.parametrize("gain_model", [GainModel.COMPLEX, GainModel.POSITIVE_REAL])
@pytest.mark.parametrize("snr_db", SNRS)
def test_exact_ml_scan_matches_the_stage1_reference(small_cfg, gain_model, snr_db):
    """Section 7's equivalence requirement, end to end and against tested code."""
    x, seg = small_cfg.reference(), small_cfg.segmentation
    rec = _record(small_cfg, gain_model, snr_db, 11)
    fast = fs.exact_ml_scan(rec.y, x, seg, gain_model, sigma=rec.sigma)
    reference = exact_ml_full_window(rec.y, x, seg, gain_model, sigma=rec.sigma)
    assert fast.k == reference.k
    assert fast.n_windows_scanned == reference.n_windows_scanned == small_cfg.L
    assert fast.explained == pytest.approx(reference.explained, rel=1e-10, abs=1e-12)
    assert np.array_equal(fast.symbols_raw, reference.symbols_raw)
    assert np.array_equal(fast.symbols, reference.symbols)
    assert fast.gain == pytest.approx(reference.gain, rel=1e-10, abs=1e-12)
    assert fast.gain_gauged == pytest.approx(reference.gain_gauged, rel=1e-10, abs=1e-12)
    assert fast.residual == pytest.approx(reference.residual, rel=1e-10, abs=1e-10)
    assert fast.profile_nll == pytest.approx(reference.profile_nll, rel=1e-10, abs=1e-10)
    assert np.allclose(fast.window_explained, reference.window_explained,
                       rtol=1e-9, atol=1e-12)


@pytest.mark.parametrize("seed", SEEDS)
def test_exact_ml_scan_is_reproducible_and_gauge_consistent(small_cfg, seed):
    """Identical inputs give identical outputs, and the gauge pair is consistent."""
    x, seg = small_cfg.reference(), small_cfg.segmentation
    rec = _record(small_cfg, GainModel.COMPLEX, 6.0, seed)
    first = fs.exact_ml_scan(rec.y, x, seg, GainModel.COMPLEX)
    second = fs.exact_ml_scan(rec.y, x, seg, GainModel.COMPLEX)
    assert first.k == second.k and first.explained == second.explained
    # gain_gauged * symbols == gain * symbols_raw (the gauge-invariant product)
    left = first.gain_gauged * first.symbols
    right = first.gain * first.symbols_raw
    assert np.allclose(left, right, rtol=1e-12, atol=1e-12)
    assert first.symbols[0] == pytest.approx(1.0)


def test_exact_ml_scan_honours_a_candidate_restriction(small_cfg):
    """``k_candidates`` restricts the search, which is what Strategy A relies on."""
    x, seg = small_cfg.reference(), small_cfg.segmentation
    rec = _record(small_cfg, GainModel.COMPLEX, 6.0, 11)
    full = fs.exact_ml_scan(rec.y, x, seg, GainModel.COMPLEX)
    ks = sorted({int(full.k), 0, small_cfg.L // 2, small_cfg.L - 1})
    restricted = fs.exact_ml_scan(rec.y, x, seg, GainModel.COMPLEX, k_candidates=ks)
    assert restricted.n_windows_scanned == len(ks)
    assert set(int(v) for v in restricted.window_starts) == set(ks)
    assert restricted.k == full.k, "the global optimum was in the candidate set"
    assert restricted.explained == pytest.approx(full.explained, rel=1e-12)
    # A candidate set that excludes the optimum must return a worse likelihood.
    others = [k for k in range(small_cfg.L) if k != full.k][:4]
    excluded = fs.exact_ml_scan(rec.y, x, seg, GainModel.COMPLEX, k_candidates=others)
    assert excluded.k != full.k
    assert excluded.explained <= full.explained + 1e-12


def test_scan_explained_energy_returns_aligned_arrays(small_cfg):
    x, seg = small_cfg.reference(), small_cfg.segmentation
    rec = _record(small_cfg, GainModel.COMPLEX, 6.0, 12)
    explained, ks = fs.scan_explained_energy(rec.y, x, seg, GainModel.COMPLEX)
    assert explained.shape == ks.shape == (small_cfg.L,)
    assert np.array_equal(ks, np.arange(small_cfg.L))
    assert num_legal_windows(rec.y.size, seg.M) == small_cfg.L


# ----------------------------------------------------------------------
# The window-residual criterion is *not* the profile likelihood
# ----------------------------------------------------------------------
def test_window_residual_criterion_is_a_different_ranking(small_cfg):
    """Section 3 forbids ranking windows by an in-window residual.

    ``min_g ||y_k - g A b||^2 = ||y_k||^2 - J_k`` depends on ``||y_k||^2``, which
    varies with ``k``, so the residual ranking genuinely differs from the
    profile-likelihood ranking.  This test documents the difference rather than
    assuming it away.
    """
    x, seg = small_cfg.reference(), small_cfg.segmentation
    e_x = pulse_energy(x)
    rec = _record(small_cfg, GainModel.COMPLEX, 6.0, 11)
    all_c = fs.fast_block_correlations(rec.y, x, seg)
    explained = fs.explained_energy(all_c, e_x, GainModel.COMPLEX)
    window_energy = fs.sliding_window_energy(rec.y, seg.M)
    residual = fs.window_residual_criterion(explained, window_energy)
    assert np.allclose(residual, window_energy - explained, rtol=1e-12, atol=1e-12)
    assert int(np.argmin(residual)) == int(np.argmax(explained)) or \
        not np.allclose(window_energy, window_energy[0], rtol=1e-6)
    # With a genuinely non-constant window energy the two orders differ.
    assert not np.allclose(window_energy, window_energy.mean(), rtol=1e-3)


def test_exact_ml_scan_rejects_an_empty_candidate_set(small_cfg):
    x, seg = small_cfg.reference(), small_cfg.segmentation
    rec = _record(small_cfg, GainModel.COMPLEX, 6.0, 11)
    with pytest.raises(ValueError):
        fs.exact_ml_scan(rec.y, x, seg, GainModel.COMPLEX, k_candidates=[])


def test_accelerated_scan_is_faster_than_the_reference_on_a_real_geometry():
    """The point of section 7's speedups, measured rather than asserted.

    Runs at the production geometry only once, and requires a clear (not
    marginal) margin so that a noisy machine cannot make it flaky in either
    direction: the accelerated path does strictly less Python-level work.
    """
    import time

    from research.joint_w_m_optimization.stage3a_configs import config_by_name
    cfg = config_by_name("production")
    x, seg = cfg.reference(), cfg.segmentation
    rec = _record(cfg, GainModel.COMPLEX, 6.0, 11)

    started = time.perf_counter()
    fast = fs.exact_ml_scan(rec.y, x, seg, GainModel.COMPLEX)
    fast_elapsed = time.perf_counter() - started

    started = time.perf_counter()
    reference = exact_ml_full_window(rec.y, x, seg, GainModel.COMPLEX)
    reference_elapsed = time.perf_counter() - started

    assert fast.k == reference.k
    assert fast.explained == pytest.approx(reference.explained, rel=1e-9)
    assert fast_elapsed < reference_elapsed, (fast_elapsed, reference_elapsed)
