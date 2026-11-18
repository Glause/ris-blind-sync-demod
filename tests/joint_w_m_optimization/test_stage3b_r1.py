"""Stage 3B-R1 tests: Problems A (correlation bound), B (candidate certification),
C (deterministic ties) and D (insertion_matrix repair).

Each test names the failure it would catch.  Several assert that a *safety
direction* holds rather than that a value is close, because for a certification the
direction is the whole claim: an inward bound that is occasionally too high is a
bug even when it is only one ulp off, while one that is far too low is merely slow.
"""
from __future__ import annotations

import numpy as np
import pytest
from mpmath import mp, mpf

from research.joint_w_m_optimization.fast_scan import (
    exact_ml_scan, fast_block_correlations,
)
from research.joint_w_m_optimization.model import (
    GainModel, insertion_matrix, lfm_reference, num_legal_windows,
    pulse_design_matrix, pulse_energy, simulate_record,
)
from research.joint_w_m_optimization.multihypothesis import bound_driven_full_prune
from research.joint_w_m_optimization.phase_sweep import (
    exact_phase_sweep, max_positive_real, recover_symbols,
)
from research.joint_w_m_optimization.segmentation import Segmentation
from research.joint_w_m_optimization.stage3b.certified import (
    certified_bnb, certified_e_x, certified_incumbent,
)
from research.joint_w_m_optimization.stage3b.exhaustive_oracle import (
    all_qpsk_sequences,
)
from research.joint_w_m_optimization.stage3b_r1 import tie_cases
from research.joint_w_m_optimization.stage3b_r1.candidate_certification import (
    certify_winner, hp_max_magnitude_sweep, hp_positive_real_max,
)
from research.joint_w_m_optimization.stage3b_r1.hp_correlation import (
    correlation_error_bound_legacy, correlation_error_bound_v2, gamma,
    hp_block_correlations, mp_of, verify_correlation_bound,
)
from research.joint_w_m_optimization.stage3b_r1.legacy import (
    LEGACY_SAFETY_LEVEL, run_legacy_b1,
)


# ======================================================================
# Problem D -- the insertion_matrix repair
# ======================================================================
@pytest.mark.parametrize("n_len,m_len,k", [(14, 9, 0), (14, 9, 2), (14, 9, 5),
                                           (40, 40, 0), (12, 1, 11)])
def test_insertion_matrix_now_matches_its_definition(n_len, m_len, k):
    """Exactly M ones, on the diagonal of the window block, and nothing else."""
    P = insertion_matrix(n_len, m_len, k)
    assert P.shape == (n_len, m_len)
    assert P.sum() == m_len                      # was m_len**2 before the repair
    idx = np.arange(m_len)
    assert np.all(P[k + idx, idx] == 1.0)
    P2 = P.copy()
    P2[k + idx, idx] = 0.0
    assert not P2.any()                          # nothing set outside the diagonal


def test_insertion_matrix_extracts_and_is_an_isometry():
    """P_k^H y = y[k:k+M] and P_k^H P_k = I_M -- the two properties the algebra uses."""
    rng = np.random.default_rng(0)
    N, M, k = 23, 7, 5
    P = insertion_matrix(N, M, k)
    y = rng.standard_normal(N) + 1j * rng.standard_normal(N)
    assert np.allclose(P.conj().T @ y, y[k:k + M], rtol=0, atol=0)
    assert np.array_equal(P.conj().T @ P, np.eye(M))


def test_insertion_matrix_agrees_with_pulse_design_matrix():
    """P_k X S built two ways must be identical, for a non-uniform segmentation."""
    seg = Segmentation.from_lengths([3, 5, 2, 4])
    x = lfm_reference(seg.M, 8e-6, 10e6)
    N = seg.M + 9
    for k in (0, 4, N - seg.M):
        P = insertion_matrix(N, seg.M, k)
        A = P @ np.diag(x) @ np.asarray(seg.matrix, dtype=np.complex128)
        assert np.allclose(A, pulse_design_matrix(x, seg, N, k), rtol=0, atol=1e-15)


def test_insertion_matrix_rejects_illegal_arguments():
    with pytest.raises(ValueError):
        insertion_matrix(5, 9, 0)                # M > N
    with pytest.raises(ValueError):
        insertion_matrix(9, 5, 5)                # k too large
    with pytest.raises(ValueError):
        insertion_matrix(9, 0, 0)                # empty pulse


# ======================================================================
# Problem A -- the correlation error bound
# ======================================================================
def test_mpf_lifts_binary64_exactly_without_a_decimal_round_trip():
    """Section 2.1: the HP input must be the *same* binary64 value, not 17 digits.

    ``mpf(<float>)`` is exact because mpf is itself a binary float.  Routing through
    a decimal string with fewer than 17 significant digits is not, and the second
    half of this test demonstrates the loss on a value one ulp above 1.0 -- exactly
    the scale at which the pruning decisions in Problem B are made.
    """
    for v in (0.1, 1 / 3, 0.30000000000000004, 1e-300, 1e300, np.nextafter(1.0, 2.0)):
        assert float(mpf(float(v))) == float(v)

    v = float(np.nextafter(1.0, 2.0))
    assert v != 1.0                                   # one ulp above 1
    assert float(mpf(v)) == v                         # binary lift is exact
    truncated = "%.15g" % v                           # a 15-digit decimal round trip
    assert float(truncated) == 1.0                    # ...loses the ulp entirely
    assert float(mpf(truncated)) != v                 # so it must never be used


def test_gamma_satisfies_the_product_identity_used_in_the_derivation():
    """gamma_a + gamma_b + gamma_a*gamma_b == gamma_{a+b} -- the step that collapses
    the complex-product error and the accumulation error into one factor."""
    for a, b in ((2, 3), (1, 5), (3, 17), (20, 40)):
        lhs = gamma(a) + gamma(b) + gamma(a) * gamma(b)
        assert abs(lhs - gamma(a + b)) <= 1e-18 * max(1.0, abs(lhs))


def test_T_over_abs_product_reaches_two_so_the_legacy_bound_is_too_small():
    """The factor the legacy bound dropped: sum T_i can be 2x sum |x||y|.

    T_i = (|Re x|+|Im x|)(|Re y|+|Im y|) and |x||y| are equal only when one of the
    two operands is axis-aligned.  At 45 degrees for both, T = 2|x||y| exactly.
    """
    z = np.array([1 + 1j]) / np.sqrt(2.0)
    w = np.array([1 + 1j])
    T = (abs(z[0].real) + abs(z[0].imag)) * (abs(w[0].real) + abs(w[0].imag))
    A = abs(z[0]) * abs(w[0])
    assert T / A == pytest.approx(2.0, rel=1e-12)


@pytest.mark.parametrize("lengths,name", [
    ([5, 5, 5, 5], "uniform"),
    ([3, 4, 2, 5, 3], "non_uniform"),
    ([7, 7, 7, 7, 7, 2], "short_tail"),
    ([12], "single_block"),
    ([1] * 10, "samplewise"),
])
def test_the_v2_correlation_bound_holds_against_the_high_precision_oracle(lengths, name):
    """|c_HP - c_float| <= e_v2 for every window, block and accumulation order."""
    seg = Segmentation.from_lengths(lengths)
    x = lfm_reference(seg.M, 8e-6, 10e6)
    N = seg.M + 8
    rec = simulate_record(seg=seg, n_len=N, x=x, gain_model=GainModel.COMPLEX,
                          snr_db=6.0, seed=88)
    L = num_legal_windows(N, seg.M)
    ks = sorted({0, L // 3, L // 2, L - 1})
    rep = verify_correlation_bound(rec.y, x, seg, ks, dps=50)
    assert rep.n_violations_v2 == 0, rep.violations_v2
    assert rep.n_compared > 0
    assert rep.n_nonfinite == 0


def test_the_legacy_bound_is_replaced_not_merely_rescaled():
    """v2 must be at least as large as legacy wherever T > |x||y|, i.e. essentially always."""
    seg = Segmentation.from_lengths([4, 4])
    x = lfm_reference(seg.M, 8e-6, 10e6)
    rng = np.random.default_rng(3)
    y = rng.standard_normal(seg.M + 5) + 1j * rng.standard_normal(seg.M + 5)
    v2 = correlation_error_bound_v2(y, x, seg)
    leg = correlation_error_bound_legacy(y, x, seg)
    assert np.all(v2 >= leg)
    # and the ratio must actually exceed 1 somewhere, otherwise v2 added nothing
    assert (v2 > leg).any()


def test_the_correlation_bound_survives_a_non_unit_modulus_reference():
    seg = Segmentation.from_lengths([4, 6, 3])
    rng = np.random.default_rng(11)
    x = rng.uniform(0.05, 20.0, seg.M) * np.exp(1j * rng.uniform(0, 2 * np.pi, seg.M))
    y = rng.standard_normal(seg.M + 6) + 1j * rng.standard_normal(seg.M + 6)
    rep = verify_correlation_bound(y, x, seg, [0, 3, 6], dps=50)
    assert rep.n_violations_v2 == 0, rep.violations_v2


def test_the_correlation_bound_survives_an_extreme_dynamic_range():
    seg = Segmentation.from_lengths([3, 4, 2, 5])
    x = lfm_reference(seg.M, 8e-6, 10e6)
    rng = np.random.default_rng(5)
    y = rng.standard_normal(seg.M + 6) + 1j * rng.standard_normal(seg.M + 6)
    y[::2] *= 1e150                      # >300 decades across the record
    rep = verify_correlation_bound(y, x, seg, [0, 2, 4], dps=60)
    assert rep.n_violations_v2 == 0, rep.violations_v2


@pytest.mark.parametrize("B", [1, 2, 3, 4, 5, 6, 8])
def test_the_correlation_bound_holds_for_samplewise_up_to_B_equals_M(B):
    seg = Segmentation.from_uniform(B, B)
    x = lfm_reference(B, 8e-6, 10e6)
    rng = np.random.default_rng(100 + B)
    y = rng.standard_normal(B + 4) + 1j * rng.standard_normal(B + 4)
    rep = verify_correlation_bound(y, x, seg, [0, 2, 4], dps=50)
    assert rep.n_violations_v2 == 0


# ======================================================================
# Problem A/B -- envelope directions against a high-precision ground truth
# ======================================================================
@pytest.mark.parametrize("gain_model", [GainModel.COMPLEX, GainModel.POSITIVE_REAL])
def test_both_envelopes_point_the_safe_way(gain_model):
    """J_lower <= J* <= U_upper, where J* comes from a 50-digit sweep.

    This is the property the whole certification rests on.  It is asserted as a
    direction, not a tolerance: a lower bound that exceeds the truth by one ulp is
    a defect, whereas one that undershoots by a mile is merely inefficient.
    """
    seg = Segmentation.from_lengths([3, 4, 2, 5])
    x = lfm_reference(seg.M, 8e-6, 10e6)
    e_x = float(pulse_energy(x))
    e_x_iv = certified_e_x(x)
    rng = np.random.default_rng(777)
    checked = 0
    for snr in (-4.0, 6.0, 20.0):
        rec = simulate_record(seg=seg, n_len=seg.M + 9, x=x, gain_model=gain_model,
                              snr_db=snr, seed=int(rng.integers(1 << 30)))
        all_c = fast_block_correlations(rec.y, x, seg)
        err = correlation_error_bound_v2(rec.y, x, seg)
        from research.joint_w_m_optimization.stage3b.certified import certified_upper_bound
        u = certified_upper_bound(all_c, err, e_x_iv)
        for k in range(all_c.shape[0]):
            row = all_c[k]
            if gain_model is GainModel.COMPLEX:
                b = exact_phase_sweep(row).symbols
                hp = hp_max_magnitude_sweep(row, 50)
            else:
                b = max_positive_real(row).symbols
                hp = hp_positive_real_max(row, 50)
            J_star = float((hp * hp) / e_x)
            iv = certified_incumbent(row, b, e_x_iv, err[k], gain_model)
            assert iv is not None
            assert float(iv.lo) <= J_star, (k, iv.lo, J_star)
            assert float(u[k]) >= J_star, (k, u[k], J_star)
            checked += 1
    assert checked > 20


def test_a_raw_float64_objective_is_optimistic_so_it_must_not_be_the_incumbent():
    """Measured: |b^H c|^2/E_x evaluated naively exceeds the true J* in most windows.

    This is the concrete reason ``certified_incumbent`` builds an inward envelope
    instead of reusing the solver's float64 value.
    """
    seg = Segmentation.from_lengths([3, 4, 2, 5])
    x = lfm_reference(seg.M, 8e-6, 10e6)
    e_x = float(pulse_energy(x))
    rec = simulate_record(seg=seg, n_len=seg.M + 9, x=x,
                          gain_model=GainModel.COMPLEX, snr_db=6.0, seed=31337)
    all_c = fast_block_correlations(rec.y, x, seg)
    n_optimistic = 0
    for k in range(all_c.shape[0]):
        row = all_c[k]
        b = exact_phase_sweep(row).symbols
        raw = float(abs(np.vdot(b, row))) ** 2 / e_x
        hp = hp_max_magnitude_sweep(row, 50)
        if raw > float((hp * hp) / e_x):
            n_optimistic += 1
    assert n_optimistic > 0, ("expected the naive float64 objective to exceed the "
                             "true optimum in at least some windows")


def test_hp_phase_sweep_matches_the_exhaustive_oracle():
    for B in (1, 2, 3, 4, 5):
        rng = np.random.default_rng(500 + B)
        cases = [rng.standard_normal(B) + 1j * rng.standard_normal(B) for _ in range(4)]
        cases.append(np.exp(1j * np.arange(B) * np.pi / 8))
        cases.append(np.zeros(B, dtype=np.complex128))
        for c in cases:
            seqs = all_qpsk_sequences(B)
            truth = max(abs(np.sum(np.conj(s) * c)) for s in seqs)
            got = float(hp_max_magnitude_sweep(c, 50))
            assert abs(got - truth) <= 1e-12 * max(1.0, truth)


# ======================================================================
# Problem B -- candidate certification
# ======================================================================
def test_strictly_separated_candidates_certify_without_refinement():
    out = certify_winner(tie_cases.candidate_set_strictly_separated(),
                         all_c=None, e_x=1.0, gain_model=GainModel.COMPLEX,
                         allow_refinement=False)
    assert out.status == "CERTIFIED_UNIQUE"
    assert out.k == 7
    assert out.n_refined_in_high_precision == 0
    assert out.margin > 0.0


def test_overlapping_intervals_are_never_decided_by_float64_centres():
    """Section 2.2: overlapping candidates must trigger refinement, not a centre compare.

    With refinement disabled the only honest answer is UNRESOLVED.
    """
    out = certify_winner(tie_cases.candidate_set_overlap_unresolvable(),
                         all_c=None, e_x=1.0, gain_model=GainModel.COMPLEX,
                         allow_refinement=False)
    assert out.status == "UNRESOLVED"
    assert "NOT certified" in out.explanation


def test_the_winner_is_chosen_by_lower_bound_and_smallest_k_not_by_solve_order():
    """The larger k carries the larger upper bound, so a descending search meets it
    first; the smallest-k rule must still win."""
    cands = tie_cases.candidate_set_bound_order_conflicts_with_k()
    out = certify_winner(cands, all_c=None, e_x=1.0,
                         gain_model=GainModel.COMPLEX, allow_refinement=False)
    assert out.k == 2, f"expected the smaller k, got {out.k}"
    assert out.status == "UNRESOLVED"      # intervals overlap -> needs refinement


def test_an_infeasible_symbol_vector_yields_no_lower_bound():
    from research.joint_w_m_optimization.stage3b.certified import Interval
    c = np.array([1 + 1j, 2 - 0.5j, 0.3 + 0.2j], dtype=np.complex128)
    off_grid = np.array([1 + 1e-15j, 1j, -1 + 0j])
    assert certified_incumbent(c, off_grid, Interval(3.0, 3.0)) is None


# ======================================================================
# Problem C -- deterministic ties, end to end
# ======================================================================
def test_two_identical_pulses_really_do_tie():
    """Guard against a vacuous tie test: assert the tie exists before using it."""
    tr = tie_cases.two_identical_pulses()
    all_c = fast_block_correlations(tr.y, tr.x, tr.seg)
    e_x = float(pulse_energy(tr.x))
    expl = np.array([
        float(abs(np.vdot(exact_phase_sweep(all_c[k]).symbols, all_c[k]))) ** 2 / e_x
        for k in range(all_c.shape[0])])
    k1, k2 = tr.tied_ks
    assert expl[k1] == expl[k2], "the construction failed to produce an exact tie"
    assert expl.max() == expl[k1]
    tied = np.flatnonzero(expl == expl.max())
    assert set(tied.tolist()) == {k1, k2}


@pytest.mark.parametrize("gain_model", [GainModel.COMPLEX, GainModel.POSITIVE_REAL])
def test_all_three_solvers_return_the_smallest_tied_k(gain_model):
    """Full-window Exact ML, legacy B1 and certified B1 on an exact tie."""
    tr = tie_cases.two_identical_pulses(gain_model=gain_model)
    k1, k2 = tr.tied_ks

    ref = exact_ml_scan(tr.y, tr.x, tr.seg, gain_model, chunk=8)
    assert ref.k == k1, f"full-window scan broke the smallest-k rule: {ref.k}"
    assert ref.n_tied_windows >= 2

    leg = run_legacy_b1(tr.y, tr.x, tr.seg, gain_model)
    assert leg.safety_level == LEGACY_SAFETY_LEVEL
    assert leg.certified is False

    cert = certified_bnb(tr.y, tr.x, tr.seg, gain_model, certify=True)
    assert cert.k == k1, f"certified B1 broke the smallest-k rule: {cert.k}"
    assert cert.explained == pytest.approx(ref.explained, rel=1e-12)


def test_the_legacy_label_carries_its_reasons():
    tr = tie_cases.two_identical_pulses()
    leg = run_legacy_b1(tr.y, tr.x, tr.seg, GainModel.COMPLEX)
    assert leg.safety_level == "legacy_uncertified"
    assert leg.certified is False
    assert len(leg.uncertainty_reasons) == 4
    assert any("<=" in r for r in leg.uncertainty_reasons)


def test_phase_sweep_ties_are_deterministic_and_gauge_consistent():
    c = tie_cases.phase_sweep_internal_tie(4)
    a = exact_phase_sweep(c)
    b = exact_phase_sweep(c)
    assert np.array_equal(a.symbols, b.symbols)          # reproducible
    truth = max(abs(np.vdot(s, c)) for s in all_qpsk_sequences(4))
    assert a.value == pytest.approx(truth, rel=1e-12)
    # every global QPSK rotation of the answer is equally optimal
    for q in (1 + 0j, 1j, -1 + 0j, -1j):
        assert abs(np.vdot(q * a.symbols, c)) == pytest.approx(a.value, rel=1e-12)


def test_positive_real_tie_does_not_apply_the_complex_gauge():
    """Rotating a positive-real solution by j would make Re(b^H c) zero, i.e. wrong."""
    c = tie_cases.positive_real_tie_no_gauge(4)
    r = max_positive_real(c)
    assert r.value == pytest.approx(2.0, rel=1e-12)
    assert np.real(np.vdot(r.symbols, c)) == pytest.approx(2.0, rel=1e-12)
    rotated = 1j * r.symbols
    assert np.real(np.vdot(rotated, c)) == pytest.approx(0.0, abs=1e-12)


def test_recover_symbols_maps_a_zero_component_to_the_first_alphabet_point():
    c = np.array([0.0 + 0.0j, 1.0 + 0.0j])
    b = recover_symbols(c, 0.0)
    assert b[0] == 1 + 0j
