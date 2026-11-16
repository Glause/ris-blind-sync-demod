"""Stage 1 section 7.4 -- full-window exact ML tests against exhaustive search.

On small ``(N, M, B)`` configurations the reference
:func:`exhaustive_full_record_ml` enumerates **every** legal window start ``k``
and **every** QPSK sequence ``b in Q^B``, builds the dense ``A_k = P_k X S``,
solves the gain-constrained least squares directly and keeps the best.  The fast
solver :func:`exact_ml_full_window` must reproduce it:

* the same optimal objective (``explained`` / ``residual``);
* the same window start ``k``;
* under a non-degenerate unique optimum, the same modulation sequence up to the
  global QPSK gauge ``b -> q b``.

Both gain models are exercised separately and never mixed into one comparison.
Noiseless, multiple SNR, multiple seeds and multiple block configurations are
all covered, as required by the task brief.
"""
from __future__ import annotations

import itertools

import numpy as np
import pytest

from research.joint_w_m_optimization.exact_ml import (
    exhaustive_full_record_ml,
    exact_ml_full_window,
    solve_window,
    window_explained_energy,
)
from research.joint_w_m_optimization.model import (
    GainModel,
    QPSK_ALPHABET,
    block_correlations,
    block_correlations_at,
    embed_window,
    lfm_reference,
    num_legal_windows,
    pulse_design_matrix,
    pulse_energy,
    random_qpsk_symbols,
)
from research.joint_w_m_optimization.phase_sweep import brute_force_optimal_set
from research.joint_w_m_optimization.segmentation import Segmentation

TOL = 1e-9
SNR_LEVELS = (-5.0, 0.0, 5.0, 12.0, 25.0)

# ``exhaustive_full_record_ml`` costs O(L * 4^B * N), so it is only affordable
# for small B.  Larger B is covered by test_phase_sweep.py, whose 4^B reference
# is applied per window rather than per (window, sequence) pair.
SMALL_CONFIGS: tuple[tuple[int, ...], ...] = (
    (7,),                   # B = 1
    (4, 5),                 # B = 2
    (3, 3, 3),              # B = 3
    (5, 2, 6, 3),           # B = 4
    (2, 2, 2, 2, 2),        # B = 5
)
SMALL_SEEDS: tuple[int, ...] = (20251114, 20251117, 20251120)


@pytest.fixture(params=SMALL_CONFIGS,
                ids=lambda c: f"B{len(c)}_M{sum(c)}_{'eq' if len(set(c)) == 1 else 'uneq'}")
def small_seg(request) -> Segmentation:
    """Block configurations small enough for the exhaustive ``(k, b)`` reference."""
    return Segmentation.from_lengths(request.param)


@pytest.fixture(params=SMALL_SEEDS, ids=lambda s: f"seed{s}")
def small_seed(request) -> int:
    return int(request.param)


def gauge_class_matches(b1: np.ndarray, b2: np.ndarray) -> bool:
    """True iff ``b1 = q * b2`` for some ``q in Q`` (global QPSK gauge)."""
    return any(np.allclose(b1, q * b2, rtol=0, atol=1e-12) for q in QPSK_ALPHABET)


def is_unique_optimum(c: np.ndarray, gain_model: GainModel = GainModel.COMPLEX) -> bool:
    """A non-degenerate optimum: all maximisers form a single gauge orbit.

    For the positive-real gain there is no gauge freedom, so non-degeneracy
    means a single maximiser outright.
    """
    if gain_model is GainModel.COMPLEX:
        optima = brute_force_optimal_set(c, tol=1e-9 * max(1.0, float(np.abs(c).sum())))
        return all(gauge_class_matches(b, optima[0]) for b in optima)
    return len(positive_real_optimal_set(c)) == 1


def positive_real_optimal_set(c: np.ndarray, tol: float = 1e-9) -> list[np.ndarray]:
    """All ``b`` maximising ``[Re(b^H c)]_+`` (exhaustive, positive-real gain)."""
    c = np.asarray(c, dtype=np.complex128).ravel()
    scale = max(1.0, float(np.abs(c).sum())) * tol
    best = -np.inf
    optima: list[np.ndarray] = []
    for indices in itertools.product(range(QPSK_ALPHABET.size), repeat=c.size):
        b = QPSK_ALPHABET[list(indices)]
        value = max(float(np.real(np.vdot(b, c))), 0.0)
        if value > best + scale:
            best, optima = value, [b]
        elif abs(value - best) <= scale:
            optima.append(b)
    return optima


def noiseless_record(seg, n_extra, k_true, b_true, g_true):
    """Build ``y = g * P_k X S b`` exactly, with no noise term at all."""
    x = lfm_reference(seg.M, 8e-6, 10e6)
    n_len = seg.M + n_extra
    y = g_true * embed_window(x * seg.expand(b_true), n_len, k_true)
    return y, x, n_len


# ----------------------------------------------------------------------
# A. Fast solver == exhaustive (k, b, g) search
# ----------------------------------------------------------------------
def test_exact_ml_matches_exhaustive_full_record_search(small_seg, gain_model, small_seed):
    """Objective, window start and (gauge class of the) sequence all agree."""
    seg, seed = small_seg, small_seed
    rng = np.random.default_rng(seed)
    n_extra = 5
    x = lfm_reference(seg.M, 8e-6, 10e6)
    n_len = seg.M + n_extra
    k_true = int(rng.integers(0, num_legal_windows(n_len, seg.M)))
    b_true = random_qpsk_symbols(rng, seg.B)
    g_true = complex(rng.normal() + 1j * rng.normal())
    if gain_model is GainModel.POSITIVE_REAL:
        g_true = abs(g_true)
    # Fully arbitrary complex noise plus the clean pulse: not necessarily the
    # generator's own record, so the algebra is tested off-distribution too.
    noise = rng.normal(size=n_len) + 1j * rng.normal(size=n_len)
    y = g_true * embed_window(x * seg.expand(b_true), n_len, k_true) + noise

    fast = exact_ml_full_window(y, x, seg, gain_model, sigma=1.0)
    ref = exhaustive_full_record_ml(y, x, seg, gain_model)
    scale = max(1.0, ref["y_norm2"])

    assert fast.k == ref["k"]
    assert abs(fast.residual - ref["residual"]) <= TOL * scale
    assert abs(fast.explained - ref["explained"]) <= TOL * scale
    assert fast.y_norm2 == pytest.approx(ref["y_norm2"], rel=1e-12)
    assert fast.n_windows_scanned == ref["n_windows"] == num_legal_windows(n_len, seg.M)
    # The reference really did enumerate every (k, b) pair.
    assert ref["n_pairs_evaluated"] == ref["n_windows"] * QPSK_ALPHABET.size ** seg.B
    # Sequences agree up to the global QPSK gauge.
    assert gauge_class_matches(fast.symbols_raw, ref["b"])
    assert fast.symbols[0] == 1 + 0j or gain_model is GainModel.POSITIVE_REAL
    assert fast.profile_likelihood == -fast.residual


def test_exact_ml_recovers_truth_exactly_without_noise(small_seg, gain_model, small_seed):
    """Noiseless: ``k``, the gauge class of ``b`` and ``g * b`` are exact."""
    seg, seed = small_seg, small_seed
    rng = np.random.default_rng(seed)
    n_extra = 6
    n_len = seg.M + n_extra
    k_true = int(rng.integers(0, n_extra + 1))
    b_true = random_qpsk_symbols(rng, seg.B)
    g_true = complex(rng.normal() + 1j * rng.normal())
    if gain_model is GainModel.POSITIVE_REAL:
        g_true = abs(g_true) + 0.1
    y, x, n_len = noiseless_record(seg, n_extra, k_true, b_true, g_true)

    result = exact_ml_full_window(y, x, seg, gain_model, sigma=1.0)
    assert result.k == k_true
    assert result.n_tied_windows == 1
    assert gauge_class_matches(result.symbols_raw, b_true)
    # The reconstructed gain-times-symbol product is gauge invariant.
    assert np.allclose(result.gain * result.symbols_raw, g_true * b_true, rtol=0, atol=1e-8)
    assert abs(result.gain) == pytest.approx(abs(g_true), rel=1e-9)
    # Noiseless residual is zero and the explained energy is |g|^2 * M.
    assert result.residual == pytest.approx(0.0, abs=1e-8)
    assert result.explained == pytest.approx(abs(g_true) ** 2 * seg.M, rel=1e-9)


@pytest.mark.parametrize("snr_db", SNR_LEVELS)
def test_exact_ml_is_consistent_across_snr_levels(small_seg, gain_model, snr_db, record_factory):
    """Every SNR is checked against the exhaustive reference, not just easy ones."""
    seg = small_seg
    record = record_factory(seg, n_extra=5, gain_model=gain_model, snr_db=snr_db, seed=4242)
    fast = exact_ml_full_window(record.y, record.x, record.seg, gain_model, sigma=record.sigma)
    ref = exhaustive_full_record_ml(record.y, record.x, record.seg, gain_model)
    scale = max(1.0, ref["y_norm2"])
    assert fast.k == ref["k"]
    assert abs(fast.residual - ref["residual"]) <= TOL * scale
    assert gauge_class_matches(fast.symbols_raw, ref["b"])
    assert fast.residual >= -TOL * scale
    assert fast.explained <= fast.y_norm2 + TOL * scale


def test_exhaustive_agreement_extends_to_six_blocks():
    """One B = 6 draw (4096 sequences x L windows) to show the agreement scales.

    Kept to a single fixed seed because the dense reference is exponential in B;
    the seed is the first entry of the registered seed list, not a chosen one.
    """
    seg = Segmentation.from_lengths((6, 1, 4, 2, 5, 3))     # B = 6, unequal
    rng = np.random.default_rng(SMALL_SEEDS[0])
    n_len = seg.M + 4
    x = lfm_reference(seg.M, 8e-6, 10e6)
    y = rng.normal(size=n_len) + 1j * rng.normal(size=n_len)
    for gain_model in (GainModel.COMPLEX, GainModel.POSITIVE_REAL):
        fast = exact_ml_full_window(y, x, seg, gain_model)
        ref = exhaustive_full_record_ml(y, x, seg, gain_model)
        assert fast.k == ref["k"]
        assert abs(fast.residual - ref["residual"]) <= TOL * max(1.0, ref["y_norm2"])
        assert ref["n_pairs_evaluated"] == ref["n_windows"] * QPSK_ALPHABET.size ** seg.B
        c_best = block_correlations_at(y, x, seg, ref["k"])
        if gain_model is GainModel.COMPLEX:
            assert gauge_class_matches(fast.symbols_raw, ref["b"])
        else:
            # No gauge freedom: both must attain the same real projection.
            assert abs(np.real(np.vdot(fast.symbols_raw, c_best))
                       - np.real(np.vdot(ref["b"], c_best))) <= TOL * max(1.0, ref["explained"])


def test_simulated_records_recover_the_true_delay_at_high_snr(seg, gain_model, record_factory):
    """End-to-end on generator records: delay and block sequence are recovered.

    The gain is *not* recovered exactly: with ``c_r = g q_r b_r + n_r`` the
    estimator is ``g_hat = b^H c / E_x = g + (b^H n) / M``, and since the
    ``n_r`` have disjoint supports, ``E|b^H n|^2 = sum_r q_r sigma^2 = M sigma^2``.
    Hence ``E|g_hat - g|^2 = sigma^2 / M`` -- an rms error of ``sigma / sqrt(M)``,
    i.e. ~3.8% at 20 dB with ``M = 7``.  A tolerance of ``1e-6`` would therefore
    be meaningless; ``6`` rms scales is used instead (per-draw failure
    probability ``exp(-36)``).  The estimator's accuracy is *measured* against
    the prediction in :func:`test_gain_estimator_error_matches_the_predicted_scale`.
    """
    recovered_k = 0
    trials = 0
    for seed in range(20251114, 20251122):
        record = record_factory(seg, n_extra=7, gain_model=gain_model, snr_db=20.0, seed=seed)
        result = exact_ml_full_window(record.y, record.x, record.seg, gain_model,
                                      sigma=record.sigma)
        trials += 1
        recovered_k += int(result.k == record.k_true)
        assert gauge_class_matches(result.symbols_raw, record.b_true)
        # ``gain * symbols_raw`` is invariant under the global QPSK gauge, so
        # each entry differs from ``g_true * b_true`` by exactly ``g_hat - g``.
        gain_tol = 6.0 * record.sigma / np.sqrt(record.seg.M)
        assert np.allclose(result.gain * result.symbols_raw,
                           record.g_true * record.b_true, rtol=0, atol=gain_tol)
    assert recovered_k == trials, "20 dB must recover the delay on every draw"


def test_gain_estimator_error_matches_the_predicted_scale(seg, gain_model, record_factory):
    """Monte-Carlo check of the gain-error law, reported per gain model.

    Complex gain:   ``g_hat - g = (b^H n) / M``, ``E|g_hat - g|^2 = sigma^2 / M``.
    Positive-real:  ``g_hat = [Re(b^H c)]_+ / E_x`` and the true ``g`` is real
                    positive, so only ``Re(b^H n)`` survives; a circular
                    ``b^H n`` puts half its power in the real part, giving
                    ``E|g_hat - g|^2 = sigma^2 / (2 M)``.

    The factor-two difference is a genuine property of the two models and is
    asserted separately -- the models are never pooled into one number.
    Draws whose delay or block sequence was not recovered are excluded (they
    would contaminate the second moment) and their count is bounded.
    """
    n_trials = 300
    sigma = 1.0
    squared: list[float] = []
    missed = 0
    for seed in range(20251114, 20251114 + n_trials):
        record = record_factory(seg, n_extra=5, gain_model=gain_model,
                                snr_db=25.0, seed=seed, sigma=sigma)
        result = exact_ml_full_window(record.y, record.x, record.seg, gain_model,
                                      sigma=record.sigma)
        if result.k != record.k_true or not gauge_class_matches(
                result.symbols_raw, record.b_true):
            missed += 1
            continue
        err = result.gain * result.symbols_raw - record.g_true * record.b_true
        squared.append(float(np.mean(np.abs(err) ** 2)))
    assert missed <= max(2, n_trials // 50), f"too many delay/symbol errors: {missed}"
    predicted = sigma ** 2 / seg.M
    if gain_model is GainModel.POSITIVE_REAL:
        predicted *= 0.5
    empirical = float(np.mean(squared))
    # 300 independent exponential draws => std of the mean ~5.8%; 30% is ~5 std.
    assert empirical == pytest.approx(predicted, rel=0.30), \
        f"gain error scale {empirical:.4g} vs predicted {predicted:.4g}"


# ----------------------------------------------------------------------
# B. Candidate restriction, batching and bookkeeping
# ----------------------------------------------------------------------
def test_restricting_the_candidate_set_agrees_with_the_restricted_reference(
        small_seg, gain_model, small_seed):
    seg, seed = small_seg, small_seed
    rng = np.random.default_rng(seed)
    n_len = seg.M + 8
    x = lfm_reference(seg.M, 8e-6, 10e6)
    y = rng.normal(size=n_len) + 1j * rng.normal(size=n_len)
    ks = sorted(rng.choice(num_legal_windows(n_len, seg.M),
                           size=min(3, num_legal_windows(n_len, seg.M)), replace=False).tolist())
    fast = exact_ml_full_window(y, x, seg, gain_model, k_candidates=ks)
    ref = exhaustive_full_record_ml(y, x, seg, gain_model, k_candidates=ks)
    assert fast.k == ref["k"]
    assert fast.n_windows_scanned == len(ks)
    assert fast.window_starts.tolist() == ks
    assert abs(fast.residual - ref["residual"]) <= TOL * max(1.0, ref["y_norm2"])


def test_full_scan_explained_energy_matches_the_per_window_path(seg, gain_model, seed):
    """Regression guard: the batched ``O(L M)`` pass must equal the per-``k`` path."""
    rng = np.random.default_rng(seed)
    n_len = seg.M + 6
    x = lfm_reference(seg.M, 8e-6, 10e6)
    y = rng.normal(size=n_len) + 1j * rng.normal(size=n_len)
    batched, ks, _ = window_explained_energy(y, x, seg, gain_model)
    assert ks.tolist() == list(range(num_legal_windows(n_len, seg.M)))
    for i, k in enumerate(ks):
        single, _, _ = window_explained_energy(y, x, seg, gain_model, k_candidates=[int(k)])
        assert abs(batched[i] - single[0]) <= TOL * max(1.0, float(np.abs(y).sum()) ** 2)
    # And both agree with a dense per-window recomputation.
    e_x = pulse_energy(x)
    for i, k in enumerate(ks):
        c_k = block_correlations_at(y, x, seg, int(k))
        sol = solve_window(c_k, e_x, gain_model)
        assert abs(sol.explained - batched[i]) <= TOL * max(1.0, batched[i])


def test_batched_block_correlations_are_indexed_consistently(seg, seed):
    """``block_correlations(y)[k] == block_correlations_at(y, k)`` for every k."""
    rng = np.random.default_rng(seed)
    n_len = seg.M + 9
    x = lfm_reference(seg.M, 8e-6, 10e6)
    y = rng.normal(size=n_len) + 1j * rng.normal(size=n_len)
    all_c = block_correlations(y, x, seg)
    assert all_c.shape == (num_legal_windows(n_len, seg.M), seg.B)
    for k in range(all_c.shape[0]):
        a_k = pulse_design_matrix(x, seg, n_len, k)
        dense = a_k.conj().T @ y
        assert np.allclose(all_c[k], dense, rtol=0, atol=1e-9)
        assert np.allclose(block_correlations_at(y, x, seg, k), dense, rtol=0, atol=1e-9)


def test_tied_windows_are_counted(seg, gain_model, seed):
    """A duplicated record forces an exact tie; the count must reflect it.

    The two copies are placed ``M`` samples apart, so they do **not** overlap:
    windows ``k = 0`` and ``k = M`` then see bit-identical data and must yield
    bit-identical explained energy.  (A shift smaller than ``M`` superposes the
    pulses and produces a single, different optimum instead.)
    """
    rng = np.random.default_rng(seed)
    x = lfm_reference(seg.M, 8e-6, 10e6)
    b = random_qpsk_symbols(rng, seg.B)
    pulse = x * seg.expand(b)
    shift = seg.M
    n_len = 3 * seg.M
    y = embed_window(pulse, n_len, 0) + embed_window(pulse, n_len, shift)
    assert num_legal_windows(n_len, seg.M) == 2 * seg.M + 1

    result = exact_ml_full_window(y, x, seg, gain_model, sigma=1.0)
    top = result.window_explained.max()
    # The two non-overlapping copies are exact ties, to the bit.
    assert result.window_explained[0] == result.window_explained[shift] == top
    assert result.k in (0, shift), "argmax must pick the first of the tied windows"
    assert result.n_tied_windows >= 2
    assert result.n_tied_windows == int(np.count_nonzero(result.window_explained == top))
    # Window [0, M) holds exactly one clean pulse, so c_r = q_r b_r, b^H c = M
    # and explained = |b^H c|^2 / E_x = M for both gain models.  Any gauge q
    # gives g_hat = conj(q) and b_hat = q b, so the product g_hat * b_hat is b.
    assert result.explained == pytest.approx(float(seg.M), rel=1e-12)
    assert abs(result.gain) == pytest.approx(1.0, rel=1e-12)
    assert np.allclose(result.gain * result.symbols_raw, b, rtol=0, atol=1e-12)
    assert gauge_class_matches(result.symbols_raw, b)


def test_invalid_candidate_windows_are_rejected(seg, gain_model):
    n_len = seg.M + 4
    x = lfm_reference(seg.M, 8e-6, 10e6)
    y = np.zeros(n_len, dtype=np.complex128)
    with pytest.raises(ValueError):
        exact_ml_full_window(y, x, seg, gain_model, k_candidates=[-1])
    with pytest.raises(ValueError):
        exact_ml_full_window(y, x, seg, gain_model, k_candidates=[num_legal_windows(n_len, seg.M)])


# ----------------------------------------------------------------------
# C. The two gain models stay separate
# ----------------------------------------------------------------------
def test_complex_gain_explains_at_least_as_much_as_positive_real(seg, seed):
    """The complex gain relaxes the constraint; results are never pooled."""
    rng = np.random.default_rng(seed)
    n_len = seg.M + 6
    x = lfm_reference(seg.M, 8e-6, 10e6)
    y = rng.normal(size=n_len) + 1j * rng.normal(size=n_len)
    complex_result = exact_ml_full_window(y, x, seg, GainModel.COMPLEX)
    real_result = exact_ml_full_window(y, x, seg, GainModel.POSITIVE_REAL)
    assert complex_result.explained >= real_result.explained - TOL * max(1.0, complex_result.y_norm2)
    assert complex_result.residual <= real_result.residual + TOL * max(1.0, complex_result.y_norm2)
    assert complex_result.gain_model is GainModel.COMPLEX
    assert real_result.gain_model is GainModel.POSITIVE_REAL
    assert real_result.gain.imag == 0.0 and real_result.gain.real >= 0.0
    # The complex result carries a gauge rotation; the positive-real one does not.
    assert complex_result.phi is not None
    assert real_result.phi is None
    assert real_result.symbols_raw is real_result.symbols or \
        np.array_equal(real_result.symbols_raw, real_result.symbols)


def test_positive_real_gain_never_uses_the_complex_gauge(seg, seed):
    rng = np.random.default_rng(seed)
    n_len = seg.M + 5
    x = lfm_reference(seg.M, 8e-6, 10e6)
    y = rng.normal(size=n_len) + 1j * rng.normal(size=n_len)
    result = exact_ml_full_window(y, x, seg, GainModel.POSITIVE_REAL)
    assert result.gauge_rotation == 1 + 0j
    assert np.array_equal(result.symbols, result.symbols_raw)
    assert result.gain_gauged == result.gain
    assert np.real(np.vdot(result.symbols, block_correlations_at(y, x, seg, result.k))) >= -1e-9


def test_solve_window_dispatches_on_the_gain_model(seg, seed):
    rng = np.random.default_rng(seed)
    n_len = seg.M + 5
    x = lfm_reference(seg.M, 8e-6, 10e6)
    y = rng.normal(size=n_len) + 1j * rng.normal(size=n_len)
    e_x = pulse_energy(x)
    c_k = block_correlations_at(y, x, seg, 0)
    complex_sol = solve_window(c_k, e_x, GainModel.COMPLEX)
    real_sol = solve_window(c_k, e_x, GainModel.POSITIVE_REAL)
    assert complex_sol.explained >= real_sol.explained - TOL * max(1.0, e_x)
    assert abs(np.vdot(complex_sol.symbols_raw, c_k)) == pytest.approx(
        np.sqrt(complex_sol.explained * e_x), rel=1e-9)
    assert np.real(np.vdot(real_sol.symbols_raw, c_k)) == pytest.approx(
        np.sqrt(max(real_sol.explained * e_x, 0.0)), rel=1e-9, abs=1e-9)
    assert complex_sol.gain == pytest.approx(complex_sol.inner / e_x, rel=1e-12)


def test_unique_optimum_is_recovered_modulo_gauge(small_seg, gain_model, small_seed):
    """When the optimum is non-degenerate the sequence matches up to ``q in Q``."""
    seg, seed = small_seg, small_seed
    rng = np.random.default_rng(seed)
    n_len = seg.M + 5
    x = lfm_reference(seg.M, 8e-6, 10e6)
    y = rng.normal(size=n_len) + 1j * rng.normal(size=n_len)
    result = exact_ml_full_window(y, x, seg, gain_model)
    ref = exhaustive_full_record_ml(y, x, seg, gain_model)
    c_k = block_correlations_at(y, x, seg, result.k)
    if is_unique_optimum(c_k, gain_model):
        assert gauge_class_matches(result.symbols_raw, ref["b"])
        if gain_model is GainModel.COMPLEX:
            assert np.allclose(result.symbols, result.gauge_rotation * result.symbols_raw,
                               rtol=0, atol=1e-12)
            assert result.symbols[0] == 1 + 0j
    else:  # degenerate: only the objective is identifiable
        assert abs(result.explained - ref["explained"]) <= TOL * max(1.0, ref["y_norm2"])


def test_profile_nll_uses_sigma_and_residual_is_consistent(seg, gain_model, seed):
    rng = np.random.default_rng(seed)
    n_len = seg.M + 5
    x = lfm_reference(seg.M, 8e-6, 10e6)
    y = rng.normal(size=n_len) + 1j * rng.normal(size=n_len)
    for sigma in (0.5, 1.0, 2.0):
        result = exact_ml_full_window(y, x, seg, gain_model, sigma=sigma)
        assert result.profile_nll == pytest.approx(result.residual / sigma ** 2, rel=1e-12)
        assert result.e_x == pytest.approx(pulse_energy(x), rel=1e-12)
        assert result.n_blocks == seg.B
        assert result.elapsed_s >= 0.0
        # residual == ||y||^2 - explained, the profile likelihood identity
        assert result.residual == pytest.approx(result.y_norm2 - result.explained, rel=1e-12)
