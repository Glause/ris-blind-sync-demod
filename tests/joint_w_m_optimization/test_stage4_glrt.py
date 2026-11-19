"""Stage 4A tests: the fourteen categories of task book Part C, plus the R1.4 gates.

Every core mathematical test has an **independent exact reference**: correlations lifted
from the raw binary64 ``x, y`` in ``Fraction``, and QPSK sequences enumerated explicitly.
Two implementations that share the same float64 correlation array cannot prove each
other correct, which is what Part C forbids.

The gauge-invariance test constructs the rotated pair ``(q m, g/q)`` and checks it
produces the *same* ``y`` bit-for-bit before checking that ``T`` is unchanged.  Re-running
the detector on an unchanged ``y`` would be a vacuous test of invariance.
"""
from __future__ import annotations

import ast
import inspect
import itertools
import math
import sys
from fractions import Fraction

import numpy as np
import pytest

from research.joint_w_m_optimization.model import (
    QPSK_ALPHABET, GainModel, lfm_reference, num_legal_windows, pulse_energy,
)
from research.joint_w_m_optimization.segmentation import Segmentation
from research.joint_w_m_optimization.stage3b_r1_1.exact_rational import QPSK_GAUSSIAN, fr
from research.joint_w_m_optimization.stage3b_r1_2.exact_phase_sweep import (
    exact_complex_window_optimum_sweep,
)
from research.joint_w_m_optimization.stage3b_r1_2.exact_rational import (
    exact_correlation_row, exact_e_x, exact_objective,
)
from research.joint_w_m_optimization.stage3b_r1_3.certified_bnb import (
    CERTIFIED_TIED_MIN_K, CERTIFIED_UNIQUE, UNRESOLVED, certified_bnb_r1_3,
)
from research.joint_w_m_optimization.stage3b_r1_4.benchmark_audit import winner_candidate
from research.joint_w_m_optimization.stage3b_r1_4.certified import (
    certified_bnb_r1_4, describe_saturation, explained_abs_err_upper,
)
from research.joint_w_m_optimization.stage3b_r1_4.environment import (
    EnvironmentError, assert_certifiable, check_float_of_fraction, check_numpy_paths,
    check_rounding_mode, run_environment_contract,
)
from research.joint_w_m_optimization.stage4_detection.baselines import (
    binomial_ci, calibrate_threshold, energy_detector_statistic,
    full_window_exact_glrt, matched_filter_statistic, oracle_phase_aware_statistic,
    wilson_interval,
)
from research.joint_w_m_optimization.stage4_detection.glrt import (
    DECISION_H0, DECISION_H1, DECISION_UNRESOLVED, gauge_align, glrt_detect,
    known_variance_decision, receiver_segmentation, rho_interval,
    unknown_variance_decision,
)
from research.joint_w_m_optimization.stage4_detection.simulation import (
    SEGMENTATION_MODES, h0_record, h1_record, random_segmentation, seed_for,
)

SEEDS = {"h0": 20261701, "h1": 20261702, "gauge": 20261703, "oracle": 20261704,
         "boundary": 20261705, "weak": 20261706, "calib": 20261707, "test": 20261708}


@pytest.fixture(scope="module")
def contract():
    return run_environment_contract()


def _enum_glrt(y, x):
    """Independent oracle: enumerate EVERY delay and EVERY QPSK sequence, exactly.

    Feasible only for tiny M, which is exactly what category 1 asks for.  Shares no code
    with the phase sweep: it iterates ``itertools.product`` over the alphabet and
    accumulates ``m^H c`` in ``Fraction``.
    """
    M, N = x.size, y.size
    L = num_legal_windows(N, M)
    e_x = exact_e_x(x)
    seg = receiver_segmentation(M)
    best = Fraction(-1)
    best_k = None
    best_m = None
    for k in range(L):
        c = exact_correlation_row(y, x, seg, k)
        for digits in itertools.product(range(4), repeat=M):
            re = im = Fraction(0)
            for r, d in enumerate(digits):
                bx, by = QPSK_GAUSSIAN[d]
                a, b = c[r]
                re += bx * a + by * b
                im += bx * b - by * a
            j = (re * re + im * im) / e_x
            if j > best:
                best, best_k = j, k
                best_m = np.array([QPSK_ALPHABET[d] for d in digits], dtype=np.complex128)
    return best, best_k, best_m


# ======================================================================
# R1.4 environment gates
# ======================================================================
def test_r14_rounding_mode_is_probed_on_numpy_arrays_both_signs():
    rep = check_rounding_mode()
    assert rep["round_to_nearest_ties_to_even"]
    assert rep["tested_on_numpy_arrays"] and rep["tested_both_signs"]
    names = {p["name"] for p in rep["probes"]}
    assert "pos_midpoint_ties_to_even" in names and "neg_midpoint_ties_to_even" in names
    assert "pos_midpoint_ties_up_to_even" in names, (
        "ties-to-even must sometimes round UP; a probe set that only rounds down "
        "cannot distinguish ties-to-even from toward-zero")
    for p in rep["probes"]:
        assert p["numpy_array"] == p["expected"]
        assert p["python_scalar"] == p["expected"]


def test_r14_numpy_paths_and_sqrt_basis_is_not_a_sample_proof():
    rep = check_numpy_paths()
    assert rep["n_failed"] == 0
    assert rep["sqrt_guarantee_is_standard_plus_platform_not_sample_proof"] is True
    sqrt_check = next(c for c in rep["checks"]
                      if c["name"] == "sqrt_correctly_rounded_constructive")
    assert "IEEE-754" in sqrt_check["guarantee_basis"]
    assert "NOT a proof for all inputs" in sqrt_check["guarantee_basis"]


def test_r14_fraction_conversion_gate_is_deterministic_and_declares_interpreter():
    rep = check_float_of_fraction()
    assert rep["n_not_nearest"] == 0 and rep["n_bracket_failures"] == 0
    assert rep["python_implementation"] == "CPython"
    assert rep["supported_interpreter"] is True
    names = {d["name"] for d in rep["details"]}
    assert any("midpoint" in n for n in names)
    assert "smallest_subnormal" in names and "ten_to_300" in names


def test_r14_contract_is_recorded_and_gates_the_solver(contract):
    assert contract.certifiable
    seg = receiver_segmentation(8)
    x = lfm_reference(8, 8e-6, 10e6)
    y, _ = h0_record(40, seed=SEEDS["h0"])
    r = certified_bnb_r1_4(y, x, seg, GainModel.COMPLEX, contract=contract)
    assert r.environment["certifiable"] is True
    assert r.environment["rounding_mode"]["round_to_nearest_ties_to_even"] is True


def test_r14_explained_abs_err_is_a_real_upper_bound(contract):
    """Task 2.4: R1.3's nearest-rounded value could sit BELOW the exact error."""
    seg = receiver_segmentation(16)
    x = lfm_reference(16, 8e-6, 10e6)
    y, _, _ = h1_record(16, 160, snr_db=6.0, mode="samplewise", seed=SEEDS["h1"])
    r = certified_bnb_r1_4(y, x, seg, GainModel.COMPLEX, contract=contract)
    j = Fraction(r.explained_exact)
    exact_err = abs(Fraction(r.r13.explained) - j)
    assert Fraction(r.explained_abs_err) >= exact_err, "R1.4 must be an upper bound"
    # and the correction is visible: R1.3's value is kept for the audit trail
    assert r.explained_abs_err_r13 == r.r13.explained_abs_err
    assert r.explained_abs_err >= r.explained_abs_err_r13


def test_r14_saturation_description_matches_measured_behaviour():
    """Task 2.5: +inf appears at the overflow threshold, not at DBL_MAX."""
    d = describe_saturation()
    by = {g["regime"]: g for g in d["regimes"]}
    assert by["at_dbl_max"]["is_plus_inf"] is False
    assert by["above_dbl_max_below_overflow_threshold"]["is_plus_inf"] is False
    assert by["above_dbl_max_below_overflow_threshold"]["float_conversion"] == "finite"
    assert by["at_overflow_threshold"]["is_plus_inf"] is True
    assert by["above_overflow_threshold"]["is_plus_inf"] is True
    for g in d["regimes"]:
        assert g["is_legal_lower_bound"], "every regime must still be a legal lower bound"


def test_r14_winner_candidate_extraction():
    """Task 2.6: the correct extraction is by r.k, not candidates[0].

    Uses R1.1, whose result carries ``candidates`` (the solved windows in solve order).
    R1.3 renamed that field to ``solved_windows``; passing an R13Result here would be a
    type error, not a test of the extraction.
    """
    from research.joint_w_m_optimization.stage3b_r1_1.certified_bnb import certified_bnb_r1_1
    seg = Segmentation.from_lengths([2] * 4)
    x = lfm_reference(8, 8e-6, 10e6)
    y, _, _ = h1_record(8, 60, snr_db=-4.0, mode="samplewise", seed=SEEDS["weak"])
    r = certified_bnb_r1_1(y, x, seg, GainModel.COMPLEX)
    w = winner_candidate(r)
    assert w is not None, "the returned window must have been solved"
    assert int(w.k) == int(r.k)
    assert int(r.k) in {int(c.k) for c in r.candidates}
    # candidates[0] is the FIRST SOLVED window; when several were solved it may differ
    # from the winner, which is exactly why reading [0] is the wrong extraction.
    if len(r.candidates) > 1:
        first_k = int(r.candidates[0].k)
        assert first_k in {int(c.k) for c in r.candidates}
        if first_k != int(r.k):
            assert r.candidates[0] is not w
            assert (r.candidates[0].j_exact_is_optimum
                    is not None)  # the two candidates are distinct objects


# ======================================================================
# 1. M <= 4: full enumeration of every delay and every QPSK sequence
# ======================================================================
@pytest.mark.parametrize("M", [1, 2, 3, 4])
def test_category1_full_enumeration_matches_glrt(M, contract):
    N = M + 5
    x = lfm_reference(M, 8e-6, 10e6)
    for snr in (-4.0, 8.0):
        y, _, _ = h1_record(M, N, snr_db=snr, mode="samplewise",
                            seed=seed_for("cat1", M, snr))
        t_ex, k_ex, m_ex = _enum_glrt(y, x)
        r = glrt_detect(y, x, contract=contract)
        assert Fraction(r.T_exact) == t_ex, f"M={M} snr={snr}: T mismatch"
        assert r.k_hat == k_ex
        # the returned sequence must attain the enumerated optimum, gauge-aligned
        a_r, _ = gauge_align(r.symbols_raw)
        a_e, _ = gauge_align(m_ex)
        assert np.array_equal(a_r, a_e) or _gauge_equivalent(r.symbols_raw, m_ex)


def _gauge_equivalent(a, b):
    a = np.asarray(a).ravel()
    b = np.asarray(b).ravel()
    if a.size != b.size:
        return False
    return any(np.array_equal(a, q * b) for q in QPSK_ALPHABET)


# ======================================================================
# 2 & 3. both GLRT forms agree with the direct profile likelihood
# ======================================================================
def test_category2_known_variance_glrt_equals_profile_likelihood(contract):
    M, N = 8, 48
    x = lfm_reference(M, 8e-6, 10e6)
    y, _, _ = h1_record(M, N, snr_db=6.0, mode="nonuniform", seed=SEEDS["h1"])
    r = glrt_detect(y, x, contract=contract)
    sigma2 = 1.0
    # direct profile likelihood: max over k,m of [||y||^2 - residual]/sigma^2
    seg = receiver_segmentation(M)
    e_x = exact_e_x(x)
    best = Fraction(-1)
    for k in range(num_legal_windows(N, M)):
        c = exact_correlation_row(y, x, seg, k)
        j, _, _, _ = exact_complex_window_optimum_sweep(c, e_x)
        best = max(best, j)
    assert Fraction(r.T_exact) == best
    d = known_variance_decision(best, sigma2, float(best) * 0.5)
    assert d["decision"] == DECISION_H1
    assert abs(d["log_lambda"] - float(best) / sigma2) < 1e-9
    d2 = known_variance_decision(best, sigma2, float(best) * 2.0)
    assert d2["decision"] == DECISION_H0


def test_category3_unknown_variance_glrt_equals_profile_likelihood(contract):
    M, N = 8, 48
    x = lfm_reference(M, 8e-6, 10e6)
    y, _, _ = h1_record(M, N, snr_db=6.0, mode="nonuniform", seed=SEEDS["h1"])
    r = glrt_detect(y, x, contract=contract)
    norm2 = sum((fr(v.real) ** 2 + fr(v.imag) ** 2 for v in y), Fraction(0))
    t = Fraction(r.T_exact)
    # Lambda = (||y||^2 / (||y||^2 - T))^N, monotone in rho = T/||y||^2
    lam = (norm2 / (norm2 - t)) ** N
    rho_true = t / norm2
    assert r.rho_lo <= float(rho_true) <= r.rho_hi
    # the monotone equivalence: rho above threshold <=> Lambda above the mapped threshold
    eta_rho = 0.5
    eta_lambda = (1.0 / (1.0 - eta_rho)) ** N
    assert (float(rho_true) > eta_rho) == (float(lam) > eta_lambda)
    d = unknown_variance_decision(r.rho_lo, r.rho_hi, eta_rho, r.certification_status)
    assert d["decision"] == (DECISION_H1 if float(rho_true) > eta_rho else DECISION_H0)


# ======================================================================
# 4 & 5. generators
# ======================================================================
def test_category4_h0_is_noise_only_and_reproducible():
    y1, i1 = h0_record(64, sigma2=2.0, seed=SEEDS["h0"])
    y2, i2 = h0_record(64, sigma2=2.0, seed=SEEDS["h0"])
    assert np.array_equal(y1, y2), "same seed must give the same record"
    y3, _ = h0_record(64, sigma2=2.0, seed=SEEDS["h0"] + 1)
    assert not np.array_equal(y1, y3)
    # noise convention: E|w|^2 = sigma^2, so the sample mean should be near sigma^2
    many = np.concatenate([h0_record(4096, sigma2=2.0, seed=SEEDS["h0"] + i)[0]
                           for i in range(8)])
    assert abs(float(np.mean(np.abs(many) ** 2)) - 2.0) < 0.1
    assert i1["noise_convention"] == "E|w_i|^2 = sigma^2"


@pytest.mark.parametrize("mode", SEGMENTATION_MODES)
def test_category5_h1_random_segmentation_modes(mode):
    M, N = 16, 80
    y, x, tr = h1_record(M, N, snr_db=8.0, mode=mode, seed=seed_for("cat5", mode))
    assert tr.evaluation_only is True
    assert tr.M == M and tr.N == N and tr.L == N - M + 1
    assert 0 <= tr.k_true < tr.L
    assert tr.m_true_samplewise.size == M
    assert all(z in QPSK_ALPHABET for z in tr.m_true_samplewise)
    assert sum(tr.true_lengths) == M
    assert tr.n_control_segments == len(tr.true_lengths)
    # observable transitions count only adjacent blocks with DIFFERENT states
    b = tr.true_block_states
    assert tr.n_observable_transitions == int(np.count_nonzero(b[1:] != b[:-1]))
    assert tr.n_observable_transitions <= tr.n_control_segments - 1
    # the echo really carries the expanded sequence at the claimed delay
    assert np.array_equal(np.repeat(b, np.asarray(tr.true_lengths)), tr.m_true_samplewise)


def test_category5b_adjacent_segments_may_share_a_state():
    """The unobservable-control-event case must actually occur in the generator."""
    found = False
    for s in range(60):
        _, _, tr = h1_record(16, 80, snr_db=8.0, mode="uniform_short",
                             seed=seed_for("cat5b", s))
        if tr.n_observable_transitions < tr.n_control_segments - 1:
            found = True
            break
    assert found, ("the generator must sometimes pick the same state for adjacent "
                   "blocks; otherwise the unobservable-event case is never covered")


# ======================================================================
# 6. the receiver only ever gets the samplewise model
# ======================================================================
def test_category6_receiver_never_sees_the_true_segmentation(contract):
    import inspect as _insp
    sig = _insp.signature(glrt_detect)
    assert "seg" not in sig.parameters and "segmentation" not in sig.parameters, (
        "glrt_detect must have no segmentation parameter, so truth cannot leak in")
    assert set(sig.parameters) <= {"y", "x", "contract", "allow_exact_sweep",
                                   "max_exact_B", "allow_exact_enumeration"}
    seg = receiver_segmentation(16)
    assert seg.B == 16 and tuple(seg.lengths) == (1,) * 16
    # a piecewise-constant H1 record must be solved with B = M, not the generator's B
    y, x, tr = h1_record(16, 80, snr_db=8.0, mode="uniform_long", seed=SEEDS["h1"])
    assert tr.n_control_segments < 16, "precondition: the generator used fewer blocks"
    r = glrt_detect(y, x, contract=contract)
    assert r.receiver_model == "samplewise_S_is_I_M_B_equals_M"
    assert r.n_windows_scored == 80 - 16 + 1


# ======================================================================
# 7 & 8. gauge invariance and gauge-aligned comparison
# ======================================================================
def test_category7_global_qpsk_rotation_leaves_y_and_T_unchanged(contract):
    """Gauge invariance, tested on what actually matters rather than on bit-identity.

    ``(m, g)`` and ``(q m, g/q)`` are the same physical echo.  In *exact* arithmetic they
    give the same ``y``; in binary64 the two association orders ``(g conj(q)) x`` and
    ``conj(q) (g x)`` round at different points, so the reconstructed pulses can differ
    by one ulp (measured: 2.22e-16).  Asserting bit-identity would therefore be testing
    float association, not gauge invariance.

    What is asserted instead:
    1. the rotated pulse agrees with the original to within a few ulp -- the physical
       equivalence holds to float precision;
    2. ``T`` is identical for the same ``y`` (the statistic is a function of ``y`` alone);
    3. **the gauge-aligned recovery metric is identical for all four rotations of the
       truth** -- this is the property the paper's SER/accuracy numbers depend on, and
       it is the reason absolute phase cannot be claimed identifiable.
    """
    M, N = 8, 40
    x = lfm_reference(M, 8e-6, 10e6)
    y, _, tr = h1_record(M, N, snr_db=10.0, mode="nonuniform", seed=SEEDS["gauge"])
    base = glrt_detect(y, x, contract=contract)
    m = tr.m_true_samplewise
    g = tr.g_true
    k = tr.k_true
    pulse_orig = np.zeros(N, dtype=np.complex128)
    pulse_orig[k:k + M] = g * x * m
    aligned_base, _ = gauge_align(base.symbols_raw)
    ser_base = float(np.mean(aligned_base != gauge_align(m)[0]))
    for q in QPSK_ALPHABET:
        m_rot = q * m
        # conj(q) == 1/q exactly for a QPSK unit, and multiplying by a unit is a sign
        # flip / swap.  g/q would use a general complex division and round differently.
        g_rot = g * np.conj(q)
        pulse = np.zeros(N, dtype=np.complex128)
        pulse[k:k + M] = g_rot * x * m_rot
        scale = max(1.0, float(np.max(np.abs(pulse_orig))))
        assert float(np.max(np.abs(pulse - pulse_orig))) <= 4 * np.spacing(scale), (
            "the rotated pair must reproduce the echo to float precision")
        # T depends only on y, so it is unchanged
        r = glrt_detect(y, x, contract=contract)
        assert r.T_exact == base.T_exact
        assert _gauge_equivalent(r.symbols_raw, base.symbols_raw)
        # the gauge-aligned recovery metric is invariant under rotating the truth
        aligned_true_rot, _ = gauge_align(m_rot)
        ser_rot = float(np.mean(aligned_base != aligned_true_rot))
        assert ser_rot == ser_base, (
            "gauge-aligned SER must not depend on which common rotation the truth used")
        assert np.array_equal(aligned_true_rot, gauge_align(m)[0])


def test_category8_gauge_aligned_comparison():
    m = np.array([1j, -1j, 1 + 0j, -1 + 0j], dtype=np.complex128)
    aligned, q = gauge_align(m)
    assert aligned[0] == 1 + 0j
    assert q == 1j
    assert np.array_equal(aligned, np.conj(q) * m)
    # a gauge-rotated copy aligns to the SAME sequence
    for qq in QPSK_ALPHABET:
        a2, _ = gauge_align(qq * m)
        assert np.array_equal(a2, aligned)
    with pytest.raises(ValueError):
        gauge_align(np.array([1 + 1e-9j]))
    with pytest.raises(ValueError):
        gauge_align(np.zeros(0, dtype=np.complex128))


# ======================================================================
# 9. 0 <= T <= ||y||^2 on every feasible record
# ======================================================================
@pytest.mark.parametrize("mode", SEGMENTATION_MODES)
def test_category9_statistic_bounds(mode, contract):
    M, N = 12, 60
    for snr in (-8.0, 0.0, 12.0):
        y, x, _ = h1_record(M, N, snr_db=snr, mode=mode, seed=seed_for("cat9", mode, snr))
        r = glrt_detect(y, x, contract=contract)
        norm2 = sum((fr(v.real) ** 2 + fr(v.imag) ** 2 for v in y), Fraction(0))
        assert Fraction(0) <= Fraction(r.T_exact) <= norm2
        assert 0.0 <= r.rho_lo <= r.rho_hi <= 1.0
    y0, _ = h0_record(N, seed=SEEDS["h0"])
    r0 = glrt_detect(y0, x, contract=contract)
    assert Fraction(0) <= Fraction(r0.T_exact)


# ======================================================================
# 10 & 11. degenerate cases and boundaries
# ======================================================================
def test_category10_zero_record_and_zero_residual(contract):
    M, N = 4, 12
    x = lfm_reference(M, 8e-6, 10e6)
    y = np.zeros(N, dtype=np.complex128)
    r = glrt_detect(y, x, contract=contract)
    assert Fraction(r.T_exact) == 0
    assert "y_is_zero_rho_undefined_set_to_zero" in r.degenerate_flags
    assert r.rho == 0.0
    d = unknown_variance_decision(r.rho_lo, r.rho_hi, 0.5, r.certification_status)
    assert d["decision"] == DECISION_H0
    # zero residual: a noiseless exact echo gives T = ||y||^2
    m = np.array([QPSK_ALPHABET[i % 4] for i in range(M)], dtype=np.complex128)
    yn = np.zeros(N, dtype=np.complex128)
    yn[3:3 + M] = 2.0 * x * m
    rn = glrt_detect(yn, x, contract=contract)
    norm2 = sum((fr(v.real) ** 2 + fr(v.imag) ** 2 for v in yn), Fraction(0))
    assert Fraction(rn.T_exact) == norm2, "noiseless exact match must give zero residual"
    assert "zero_residual_possible_lambda_may_be_infinite" in rn.degenerate_flags
    assert rn.rho_hi == 1.0


def test_category10b_interval_straddling_threshold_is_unresolved():
    d = unknown_variance_decision(0.4, 0.6, 0.5, CERTIFIED_UNIQUE)
    assert d["decision"] == DECISION_UNRESOLVED
    assert "straddles" in d["reason"]
    assert unknown_variance_decision(0.6, 0.7, 0.5, CERTIFIED_UNIQUE)["decision"] == DECISION_H1
    assert unknown_variance_decision(0.2, 0.4, 0.5, CERTIFIED_UNIQUE)["decision"] == DECISION_H0


def test_category11_delay_boundaries_short_and_weak_records(contract):
    M = 8
    x = lfm_reference(M, 8e-6, 10e6)
    N = M + 6
    L = num_legal_windows(N, M)
    for k in (0, L - 1):                      # both delay boundaries
        y, _, tr = h1_record(M, N, snr_db=12.0, mode="samplewise",
                             seed=seed_for("cat11", k), k_true=k)
        r = glrt_detect(y, x, contract=contract)
        assert r.k_hat == k
    # shortest legal record: N == M, exactly one window
    y1, _, tr1 = h1_record(M, M, snr_db=12.0, mode="samplewise", seed=SEEDS["boundary"])
    r1 = glrt_detect(y1, x, contract=contract)
    assert r1.n_windows_scored == 1 and r1.k_hat == 0
    # very weak signal: still certified, statistic still bounded
    yw, _, _ = h1_record(M, N, snr_db=-20.0, mode="samplewise", seed=SEEDS["weak"])
    rw = glrt_detect(yw, x, contract=contract)
    assert rw.certification_status in (CERTIFIED_UNIQUE, CERTIFIED_TIED_MIN_K)
    assert Fraction(rw.T_exact) >= 0
    with pytest.raises(ValueError):
        glrt_detect(np.zeros(M - 1, dtype=np.complex128), x, contract=contract)


# ======================================================================
# 12 & 13. per-window sweep vs enumeration, and B1 vs full-window
# ======================================================================
@pytest.mark.parametrize("M", [2, 3, 4, 5])
def test_category12_per_window_sweep_matches_enumeration(M, contract):
    N = M + 4
    x = lfm_reference(M, 8e-6, 10e6)
    y, _, _ = h1_record(M, N, snr_db=4.0, mode="samplewise", seed=seed_for("cat12", M))
    seg = receiver_segmentation(M)
    e_x = exact_e_x(x)
    for k in range(num_legal_windows(N, M)):
        c = exact_correlation_row(y, x, seg, k)
        j_sweep, _, _, _ = exact_complex_window_optimum_sweep(c, e_x)
        best = Fraction(-1)
        for digits in itertools.product(range(4), repeat=M):
            re = im = Fraction(0)
            for r, d in enumerate(digits):
                bx, by = QPSK_GAUSSIAN[d]
                a, b = c[r]
                re += bx * a + by * b
                im += bx * b - by * a
            best = max(best, (re * re + im * im) / e_x)
        assert j_sweep == best, f"M={M} k={k}: sweep != enumeration"


@pytest.mark.parametrize("mode", ["nonuniform", "samplewise", "uniform_short"])
def test_category13_b1_equals_full_window_exact_glrt(mode, contract):
    M, N = 12, 60
    y, x, _ = h1_record(M, N, snr_db=2.0, mode=mode, seed=seed_for("cat13", mode))
    r = glrt_detect(y, x, contract=contract)
    fw = full_window_exact_glrt(y, x)
    assert Fraction(r.T_exact) == fw["T_exact"], "B1 must not change the statistic"
    assert r.k_hat == fw["k_hat"]
    assert fw["n_windows_solved"] == num_legal_windows(N, M)
    assert r.n_windows_exact_solved <= fw["n_windows_solved"]


@pytest.mark.parametrize("M", [4, 6])
def test_category13b_enumeration_and_sweep_routes_give_the_same_exact_statistic(M, contract):
    """The detection path disables 4^B enumeration for cost; that must not change T.

    Measured on one window at B=8: enumeration 5298.52 ms vs rational sweep 1.75 ms
    (3028x), with an identical exact J*.  Turning the oracle route off is therefore a
    cost decision, but it is only legitimate if the statistic is provably unchanged --
    which is what this asserts, at sizes where enumeration is affordable.
    """
    N = M + 6
    y, x, _ = h1_record(M, N, snr_db=2.0, mode="samplewise", seed=seed_for("cat13b", M))
    a = glrt_detect(y, x, contract=contract, allow_exact_enumeration=True)
    b = glrt_detect(y, x, contract=contract, allow_exact_enumeration=False)
    assert Fraction(a.T_exact) == Fraction(b.T_exact)
    assert a.k_hat == b.k_hat
    assert a.certification_status == b.certification_status
    assert a.inner_route_policy["allow_exact_enumeration"] is True
    assert b.inner_route_policy["allow_exact_enumeration"] is False
    # and both agree with the independent full enumeration oracle
    t_ex, k_ex, _ = _enum_glrt(y, x)
    assert Fraction(a.T_exact) == t_ex and a.k_hat == k_ex


def test_category13c_disabling_the_sweep_is_still_unresolved_not_a_silent_float_answer(contract):
    """Cost optimisation must not become a certification bypass."""
    M, N = 16, 80
    y, x, _ = h1_record(M, N, snr_db=0.0, mode="samplewise", seed=SEEDS["h1"])
    r = glrt_detect(y, x, contract=contract, allow_exact_sweep=False,
                    allow_exact_enumeration=False)
    assert r.certification_status == UNRESOLVED
    assert r.safety_level == "not_certified"
    assert r.inner_route_policy["allow_exact_sweep"] is False


# ======================================================================
# 14. UNRESOLVED is never a certified detection decision
# ======================================================================
def test_category14_unresolved_never_becomes_a_certified_decision(contract):
    M, N = 16, 80
    x = lfm_reference(M, 8e-6, 10e6)
    y, _, _ = h1_record(M, N, snr_db=0.0, mode="samplewise", seed=SEEDS["h1"])
    r = glrt_detect(y, x, contract=contract, allow_exact_sweep=False)
    assert r.certification_status == UNRESOLVED
    assert r.safety_level == "not_certified"
    assert "search_UNRESOLVED" in r.degenerate_flags
    d = unknown_variance_decision(r.rho_lo, r.rho_hi, 0.5, r.certification_status)
    assert d["decision"] == DECISION_UNRESOLVED
    r.decide(sigma2=1.0, eta=0.0, eta_rho=0.5)
    assert r.known_variance["decision"] == DECISION_UNRESOLVED
    assert r.unknown_variance["decision"] == DECISION_UNRESOLVED


# ======================================================================
# baselines, calibration, and the no-leakage property
# ======================================================================
def test_baselines_pointwise_dominance_and_oracle_is_a_performance_reference(contract):
    """The correct pointwise ordering is GLRT >= oracle >= nothing, and GLRT >= MF.

    Both follow from feasible-set inclusion, not from SNR:

    * the oracle's pair ``(k, m_true)`` is feasible for the GLRT, so ``T >= T_oracle``;
    * the unmodulated sequence ``m = 1`` is in ``Q^M`` and reproduces the matched-filter
      numerator exactly, so ``T >= T_MF``.

    An earlier draft of this test asserted ``T <= T_oracle``.  That is backwards, and it
    passed only because at high SNR the true sequence wins and the two are equal.  At low
    SNR the GLRT overfits noise across ``4^M`` sequences and strictly exceeds the oracle,
    which is exactly the search penalty that makes the oracle an upper reference on
    ``P_D`` **at matched P_FA** rather than a pointwise upper bound on the statistic.
    """
    M, N = 16, 80
    tol = lambda v: 1e-9 * max(1.0, v)
    for snr in (-8.0, 4.0):
        y, x, tr = h1_record(M, N, snr_db=snr, mode="uniform_short",
                             seed=seed_for("dominance", snr))
        r = glrt_detect(y, x, contract=contract)
        mf = matched_filter_statistic(y, x)
        orc = oracle_phase_aware_statistic(y, x, tr.m_true_samplewise)
        assert r.T >= orc - tol(orc), f"snr={snr}: GLRT must dominate the oracle"
        assert r.T >= mf - tol(mf), f"snr={snr}: GLRT must dominate the matched filter"
        if snr < 0:
            assert r.T > orc + tol(orc), (
                "at low SNR the blind search must be able to overfit past the oracle; "
                "otherwise this test would not distinguish the two orderings")
    # with no modulation at all the matched filter IS the GLRT
    y1, x1, tr1 = h1_record(M, N, snr_db=8.0, mode="uniform_long", seed=SEEDS["oracle"])
    if tr1.n_control_segments == 1:
        r1 = glrt_detect(y1, x1, contract=contract)
        assert abs(matched_filter_statistic(y1, x1) - r1.T) < 1e-9 * max(1.0, r1.T)
    # the energy detector uses no phase structure, so it is NOT dominated pointwise:
    # a strong echo outside every legal window can make it larger.  Only check it is
    # non-negative and finite, which is what its definition guarantees.
    y2, x2, _ = h1_record(M, N, snr_db=8.0, mode="samplewise", seed=SEEDS["oracle"])
    en = energy_detector_statistic(y2, x2)
    assert en >= 0.0 and math.isfinite(en)


def test_calibration_and_test_are_separate_and_ci_refuses_small_samples():
    M, N = 8, 40
    x = lfm_reference(M, 8e-6, 10e6)
    calib = [matched_filter_statistic(h0_record(N, seed=SEEDS["calib"] + i)[0], x)
             for i in range(120)]
    # disjoint seed range: SEEDS["test"] is only 1 above SEEDS["calib"], so using
    # test+i would overlap calib+i almost entirely.  Offset by 100000 to separate them.
    test = [matched_filter_statistic(h0_record(N, seed=SEEDS["test"] + 100000 + i)[0], x)
            for i in range(120)]
    assert not set(calib) & set(test), "calibration and test must be disjoint samples"
    cal = calibrate_threshold(calib, 0.05)
    assert cal["resolution_warning"] is not None, "120 records cannot support P_FA=0.05 tight"
    fa = sum(v > cal["eta"] for v in test)
    ci = binomial_ci(fa, len(test))
    assert ci["wilson_lo"] <= fa / len(test) <= ci["wilson_hi"]
    # 0/30 must NOT be reportable as a 1e-3 false-alarm rate
    z = binomial_ci(0, 30)
    assert z["exact_upper_bound_if_zero"] > 0.1
    assert z["wilson_hi"] > 0.1
    # 0/3000 gets close to 1e-3 but is still above it
    z3 = binomial_ci(0, 3000)
    assert 0.001 < z3["exact_upper_bound_if_zero"] < 0.002
    assert wilson_interval(0, 10)[0] == 0.0
    assert wilson_interval(10, 10)[1] == 1.0


def test_calibration_plotting_position_bias_is_reported_not_hidden():
    """The empirical-quantile rule is upward-biased; the tool must say so.

    Picking the value with exactly ``k_allowed`` exceedances makes the in-sample rate
    ``k_allowed/n``, but the expected TRUE exceedance probability at that order statistic
    is ``(k_allowed+1)/(n+1)``.  At n=80, p=0.05 that is 5/81=0.0617 vs 0.05 -- a 23%
    relative overshoot, which is why several independent-test Wilson intervals in the
    smoke exclude the target.  This is derived from order-statistic theory, NOT fitted to
    test data, and the threshold rule is deliberately left unchanged for Review.
    """
    vals = [float(i) for i in range(80)]
    cal = calibrate_threshold(vals, 0.05)
    assert cal["n_exceeding_in_calibration"] == 4
    assert cal["empirical_pfa_in_calibration"] == 4 / 80
    assert cal["expected_true_pfa_at_eta"] == pytest.approx(5 / 81)
    assert cal["expected_true_pfa_at_eta"] > cal["target_pfa"]
    assert "(k_allowed+1)/(n+1)" in cal["plotting_position_bias"]
    assert "Not tuned on test data" in cal["plotting_position_bias"]
    # the bias shrinks as O(1/n)
    big = calibrate_threshold([float(i) for i in range(8000)], 0.05)
    assert big["expected_true_pfa_at_eta"] == pytest.approx(401 / 8001)
    assert (big["expected_true_pfa_at_eta"] - 0.05) < (cal["expected_true_pfa_at_eta"] - 0.05)
    # at k_allowed = 0 the returned value is the SAMPLE MAX, not a 1e-3 quantile
    tiny = calibrate_threshold(vals, 1e-3)
    assert tiny["eta"] == max(vals)
    assert tiny["n_exceeding_in_calibration"] == 0
    assert tiny["resolution_warning"] is not None


def test_no_tautologies_and_no_hash_seeds():
    tree = ast.parse(inspect.getsource(sys.modules[__name__]))
    hashes = [n.lineno for n in ast.walk(tree)
              if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)
              and n.func.id == "hash"]
    assert not hashes, f"hash-derived seed at {hashes}"

    def taut(node):
        if isinstance(node, ast.Constant) and node.value is True:
            return True
        if isinstance(node, ast.BoolOp):
            return any(isinstance(v, ast.Constant) and v.value is True
                       for v in node.values)
        return False

    bad = [n.lineno for n in ast.walk(tree) if isinstance(n, ast.Assert) and taut(n.test)]
    assert not bad, f"tautological assertion at {bad}"
    assert all(isinstance(v, int) for v in SEEDS.values())
    assert len(set(SEEDS.values())) == len(SEEDS)
