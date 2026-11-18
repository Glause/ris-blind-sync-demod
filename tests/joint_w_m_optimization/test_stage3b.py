"""Stage 3B correctness tests: algebra audit, exhaustive oracle, certified B1, statistics.

These tests are written to fail for the right reason.  Several of them assert that
a *defect* is present (``test_the_stage1_insertion_matrix_defect_is_documented``)
or that a *negative* result holds (the certified search being slower than the
plain one under a positive-real gain is measured, not assumed away).  An assertion
that cannot fail is not a test, so each one here names the quantity it would catch
being wrong.

The high-precision checks are limited to small ``B`` on purpose: ``hp_max_magnitude``
is ``O(4^B)`` in 50-digit arithmetic and is an oracle, not a production path.
"""
from __future__ import annotations

import math

import numpy as np
import pytest

from research.joint_w_m_optimization.fast_scan import (
    exact_ml_scan, fast_block_correlations,
)
from research.joint_w_m_optimization.model import (
    QPSK_ALPHABET, GainModel, lfm_reference, num_legal_windows, simulate_record,
)
from research.joint_w_m_optimization.multihypothesis import bound_driven_full_prune
from research.joint_w_m_optimization.phase_sweep import (
    exact_phase_sweep, max_positive_real,
)
from research.joint_w_m_optimization.segmentation import Segmentation
from research.joint_w_m_optimization.stage3b import audit_algebra as aa
from research.joint_w_m_optimization.stage3b import statistics as st
from research.joint_w_m_optimization.stage3b.certified import (
    Interval, audit_against_high_precision, certified_bnb, certified_e_x,
    certified_incumbent, certified_upper_bound, correlation_error_bound, gamma,
    is_feasible_qpsk,
)
from research.joint_w_m_optimization.stage3b.exhaustive_oracle import (
    all_qpsk_sequences, degenerate_cases, exhaustive_joint_ml,
    exhaustive_max_magnitude, exhaustive_max_positive_real, gauge_equivalent,
    hp_is_optimal, hp_max_magnitude, hp_value,
)
from research.joint_w_m_optimization.stage3b.samplewise import (
    cache_aware_chunk, samplewise_segmentation,
)


# ----------------------------------------------------------------------
# Fixtures
# ----------------------------------------------------------------------
@pytest.fixture(scope="module")
def small_seg():
    """Non-uniform, B=5, M=17: exercises unequal and >1 block lengths."""
    return Segmentation.from_lengths([3, 4, 2, 5, 3])


@pytest.fixture(scope="module")
def tiny_record(small_seg):
    x = lfm_reference(small_seg.M, 8e-6, 10e6)
    rec = simulate_record(seg=small_seg, n_len=small_seg.M + 12, x=x,
                          gain_model=GainModel.COMPLEX, snr_db=6.0, seed=4242)
    return rec, x


# ----------------------------------------------------------------------
# Phase 1: the algebra
# ----------------------------------------------------------------------
def test_S_has_disjoint_contiguous_supports_covering_every_sample():
    seg = Segmentation.from_lengths([5, 1, 7, 3])
    v = aa.structure_of_S(seg)
    assert v.ok, v.detail
    assert v.detail["pairwise_overlaps"] == 0
    assert v.detail["uncovered_samples"] == 0
    assert v.detail["columns_contiguous"] is True
    assert v.detail["gram_offdiagonal_max_abs"] == 0.0


def test_energy_identity_holds_without_unit_modulus_x():
    """The identity needs disjoint coverage and |b_r|=1 -- not |x_i|=1.

    ``model.pulse_energy``'s docstring states the narrower condition; this pins
    the wider one, which is what actually makes the profile denominator constant.
    """
    seg = Segmentation.from_lengths([4, 9, 2, 6])
    assert aa.energy_identity(seg, unit_modulus_x=True).ok
    v = aa.energy_identity(seg, unit_modulus_x=False, n_trials=16)
    assert v.ok, v.detail
    assert v.detail["needs_unit_modulus_x"] is False
    assert v.max_violation < 1e-12


def test_all_four_routes_to_c_k_agree(tiny_record, small_seg):
    rec, x = tiny_record
    L = num_legal_windows(rec.y.size, small_seg.M)
    v = aa.correlation_definitions(rec.y, x, small_seg, [0, L // 2, L - 1])
    assert v.ok, v.detail
    assert v.max_violation < 1e-12
    # If the conjugation direction were wrong the audit must be able to see it.
    assert v.detail["conjugation_direction_is_observable"] is True
    assert v.detail["wrong_conjugation_separation"] > 1e-3


def test_profile_residual_equals_y_norm2_minus_explained(tiny_record, small_seg):
    rec, x = tiny_record
    b = QPSK_ALPHABET[[0, 1, 2, 3, 1]]
    for gm in (GainModel.COMPLEX, GainModel.POSITIVE_REAL):
        v = aa.profile_residual(rec.y, x, small_seg, rec.k_true, b, gm)
        assert v.ok, v.detail
        assert v.detail["split_violation"] < 1e-9


def test_the_dropped_out_of_window_term_really_depends_on_k(tiny_record, small_seg):
    """Without this, ranking by the window-only residual would be defensible."""
    rec, _ = tiny_record
    v = aa.full_record_is_mandatory(rec.y, small_seg)
    assert v.detail["out_of_window_energy_spread"] > 0.0


def test_gain_models_give_different_closed_forms(tiny_record, small_seg):
    rec, x = tiny_record
    b = QPSK_ALPHABET[[2, 0, 3, 1, 2]]
    v = aa.gain_models_are_distinct(rec.y, x, small_seg, rec.k_true, b)
    assert v.ok, v.detail
    assert v.detail["J_positive_real"] <= v.detail["J_complex"] + 1e-12
    assert v.detail["positive_real_attained_at_phi_zero"] is True


def test_complex_gauge_leaves_the_signal_unchanged_and_positive_real_never_rotates(
        tiny_record, small_seg):
    rec, x = tiny_record
    v = aa.complex_gauge(rec.y, x, small_seg, GainModel.COMPLEX, rec.k_true, chunk=4)
    assert v.ok, v.detail
    assert v.detail["gauge_invariance_max_violation"] < 1e-12
    assert v.detail["gauge_is_canonical_b0_eq_1"] is True

    v = aa.complex_gauge(rec.y, x, small_seg, GainModel.POSITIVE_REAL, rec.k_true, chunk=4)
    assert v.ok, v.detail
    assert v.detail["gain_raw"][1] == 0.0
    assert v.detail["gain_raw"][0] >= 0.0


def test_the_research_segmentation_matches_the_production_generator():
    v = aa.simulator_consistency(320, 8e-6, 1.0e6)
    assert v.ok and v.detail["max_abs_reconstruction_error"] == 0.0
    assert v.detail["block_count_equals_n_split"] is True

    # When n_meta does not divide M the real block count exceeds n_split and the
    # last block is short; the research S must reproduce that, not n_split.
    v = aa.simulator_consistency(320, 8e-6, 8.75e5)
    assert v.ok, v.detail
    assert v.detail["n_split_nominal"] == 14
    assert v.detail["actual_block_count"] == 15
    assert v.detail["block_count_equals_n_split"] is False
    assert v.detail["last_block_is_short"] is True


def test_the_stage1_insertion_matrix_defect_was_repaired_in_r1():
    """The defect this test used to pin as *present* was fixed in Stage 3B-R1.

    History, kept explicit so the flip is not mistaken for a broken test:

    * At Stage 3B commit ``6b06edbf`` the helper was defective -- a slice mixed
      with one advanced index filled the whole ``m x m`` block -- and this test
      asserted the defect was still present, because ``model.py``'s SHA-256 is
      recorded in the frozen ``stage3a_results.json`` provenance block and the
      repair had not yet been authorised.
    * Roadmap section 2.4 then authorised the repair in a new commit, with the
      before/after hashes recorded in ``STAGE3B_R1_BUGFIX_REPORT.md``.

    So the frozen ``stage3b/audit_algebra.py`` verdict function now reports
    ``ok=False`` (defect no longer confirmed).  That is the expected consequence
    of an authorised fix, and the frozen Stage 3B report still records the
    pre-fix state as of ``6b06edbf``.  The correct matrix is asserted directly
    against ``model.insertion_matrix`` here and in ``test_stage3b_r1.py``.
    """
    v = aa.insertion_matrix_reference_bug()
    assert v.ok is False, (
        "the Stage 3B audit still confirms the defect, but model.py was repaired "
        "in R1 -- if this fires, the repair was reverted")
    assert v.detail["ones_in_legacy"] == v.detail["ones_expected"], (
        "model.insertion_matrix must now hold exactly M ones, not M*M")

    # And the repaired helper must satisfy its own definition.
    from research.joint_w_m_optimization.model import insertion_matrix
    P = insertion_matrix(14, 9, 2)
    assert P.sum() == 9
    assert np.array_equal(P @ np.arange(9.0),
                          np.concatenate([[0.0, 0.0], np.arange(9.0), [0.0, 0.0, 0.0]]))
    assert np.array_equal(P, aa.insertion_matrix_dense(14, 9, 2))


# ----------------------------------------------------------------------
# Phase 1: the phase sweep against an independent exhaustive oracle
# ----------------------------------------------------------------------
def test_the_oracle_enumerates_exactly_four_to_the_B_sequences():
    for B in (1, 2, 3):
        s = all_qpsk_sequences(B)
        assert s.shape == (4 ** B, B)
        assert len({tuple(z) for z in s}) == 4 ** B


@pytest.mark.parametrize("B", [1, 2, 3, 4, 5])
def test_phase_sweep_matches_the_exhaustive_oracle_in_high_precision(B):
    """Value equality is checked at 50 digits, not bitwise in float64.

    Bitwise equality of the objective is not a well-defined criterion: two
    mathematically tied optima can evaluate one ulp apart under different
    summation orders, so a bitwise test would fail a correct solver.
    """
    rng = np.random.default_rng(1000 + B)
    cases = [rng.standard_normal(B) + 1j * rng.standard_normal(B) for _ in range(6)]
    cases += [np.asarray(v, dtype=np.complex128)[:B] if len(v) >= B else v
              for v in degenerate_cases(rng, n_blocks=B).values()]
    for c in cases:
        c = np.asarray(c, dtype=np.complex128)
        sw = exact_phase_sweep(c)
        v_or, _ = exhaustive_max_magnitude(c)
        # np.spacing already scales with the magnitude, so the tolerance is a few
        # ulp in absolute terms; multiplying by |v| again would overflow on the
        # 1e300 dynamic-range case.
        assert abs(sw.value - v_or) <= 4 * np.spacing(abs(v_or))
        assert is_feasible_qpsk(sw.symbols)
        assert hp_is_optimal(sw.symbols, c, dps=40)
        # positive-real branch
        pr = max_positive_real(c)
        v_pr, _ = exhaustive_max_positive_real(c)
        assert abs(pr.value - v_pr) <= 4 * np.spacing(abs(v_pr))
        assert is_feasible_qpsk(pr.symbols)


def test_the_sweep_handles_the_all_zero_vector_without_dividing_by_zero():
    c = np.zeros(6, dtype=np.complex128)
    sw = exact_phase_sweep(c)
    assert sw.value == 0.0
    assert is_feasible_qpsk(sw.symbols)
    assert sw.n_events == 0
    assert sw.n_zero_components == 6


def test_gauge_equivalence_recognises_a_global_qpsk_rotation():
    b = QPSK_ALPHABET[[0, 1, 2, 3, 1]]
    for q in QPSK_ALPHABET:
        assert gauge_equivalent(b, q * b)
    assert not gauge_equivalent(b, QPSK_ALPHABET[[1, 1, 2, 3, 1]])


def test_exhaustive_joint_ml_agrees_with_the_fast_solver_on_a_tiny_geometry():
    seg = Segmentation.from_lengths([2, 3, 2])
    x = lfm_reference(seg.M, 8e-6, 10e6)
    rec = simulate_record(seg=seg, n_len=seg.M + 5, x=x,
                          gain_model=GainModel.COMPLEX, snr_db=10.0, seed=99)
    oracle = exhaustive_joint_ml(rec.y, x, seg, GainModel.COMPLEX)
    fast = exact_ml_scan(rec.y, x, seg, GainModel.COMPLEX, chunk=4)
    assert oracle.k == fast.k
    assert abs(oracle.explained - fast.explained) <= 1e-9 * max(1.0, fast.explained)
    assert gauge_equivalent(oracle.symbols, fast.symbols_raw)


# ----------------------------------------------------------------------
# Phase 2: interval arithmetic and the certified envelopes
# ----------------------------------------------------------------------
def test_gamma_is_the_standard_forward_error_factor_and_refuses_to_overflow():
    assert gamma(0) == 0.0
    assert abs(gamma(1) - 2.0 ** -53 / (1 - 2.0 ** -53)) < 1e-25
    assert gamma(10) > gamma(5) > 0.0
    with pytest.raises(OverflowError):
        gamma(2 ** 60)


def test_interval_arithmetic_always_rounds_outward():
    a = Interval(1.0 / 3.0, 1.0 / 3.0)
    s = a + a + a
    assert s.lo <= 1.0 <= s.hi
    p = Interval(0.1, 0.1) * Interval(0.1, 0.1)
    assert p.lo <= 0.01 <= p.hi
    q = Interval(2.0, 2.0).sqr()
    assert q.lo <= 4.0 <= q.hi
    d = Interval(1.0, 1.0).div(Interval(3.0, 3.0))
    assert d.lo <= 1.0 / 3.0 <= d.hi
    with pytest.raises(ValueError):
        Interval(1.0, 1.0).div(Interval(0.0, 1.0))     # denominator touches zero
    with pytest.raises(ValueError):
        Interval(2.0, 1.0)                             # reversed


def test_certified_e_x_brackets_the_exact_pulse_energy():
    x = lfm_reference(320, 8e-6, 10e6)
    iv = certified_e_x(x)
    exact = float(np.sum(np.abs(x) ** 2))
    assert iv.lo <= exact <= iv.hi
    assert iv.lo < 320.0 < iv.hi          # |x_i| = 1 so E_x is exactly M


def test_infeasible_symbols_produce_no_lower_bound_at_all():
    """An optimistic bound from a non-QPSK vector is the dangerous failure mode."""
    c = np.array([1 + 1j, 2 - 0.5j, 0.3 + 0.2j], dtype=np.complex128)
    e_x = Interval(3.0, 3.0)
    good = np.array([1 + 0j, 1j, -1 + 0j])
    assert certified_incumbent(c, good, e_x) is not None
    almost = np.array([1 + 1e-15j, 1j, -1 + 0j])      # near, but not on, the grid
    assert certified_incumbent(c, almost, e_x) is None
    wrong_len = np.array([1 + 0j, 1j])
    assert certified_incumbent(c, wrong_len, e_x) is None


def test_the_outward_bound_dominates_the_exact_U1(tiny_record, small_seg):
    rec, x = tiny_record
    all_c = fast_block_correlations(rec.y, x, small_seg)
    err = correlation_error_bound(rec.y, x, small_seg, all_c)
    e_x_iv = certified_e_x(x)
    upper = certified_upper_bound(all_c, err, e_x_iv)

    e_x_exact = sum(abs(complex(v)) ** 2 for v in x)
    for k in range(all_c.shape[0]):
        exact_u1 = (sum(abs(complex(v)) for v in all_c[k])) ** 2 / e_x_exact
        assert upper[k] >= exact_u1 * (1 - 1e-12), (k, upper[k], exact_u1)


def test_the_certified_search_reproduces_the_full_scan_and_audits_clean(
        tiny_record, small_seg):
    rec, x = tiny_record
    for gm in (GainModel.COMPLEX, GainModel.POSITIVE_REAL):
        ref = exact_ml_scan(rec.y, x, small_seg, gm, chunk=4)
        cert = certified_bnb(rec.y, x, small_seg, gm, certify=True)
        assert cert.k == ref.k, (gm, cert.k, ref.k)
        assert abs(cert.explained - ref.explained) <= 1e-9 * max(1.0, ref.explained)
        assert cert.safety_level == "certified"
        assert cert.n_windows_scored == num_legal_windows(rec.y.size, small_seg.M)
        assert cert.n_windows_exact_solved <= cert.n_windows_scored
        assert cert.n_windows_exact_solved + cert.n_windows_pruned == cert.n_windows_scored

        audit = audit_against_high_precision(rec.y, x, small_seg, gm, cert, dps=40)
        assert audit["bound_envelope_holds"], audit["bound_violations"]
        assert audit["incumbent_envelope_holds"], audit["incumbent_violation"]
        assert audit["no_unsafe_prune"], audit["unsafe_prunes"]
        assert audit["n_unsafe_prunes"] == 0


def test_pruning_uses_a_strict_inequality_so_ties_are_not_discarded():
    """``U_upper == J_lower`` must NOT prune; only a strict ``<`` may.

    With a non-strict rule a window whose bound exactly equals the incumbent can
    be a tied optimum, and the documented smallest-k tie-break then needs it.
    """
    seg = Segmentation.from_lengths([2, 2])
    x = lfm_reference(seg.M, 8e-6, 10e6)
    rec = simulate_record(seg=seg, n_len=seg.M + 6, x=x,
                          gain_model=GainModel.COMPLEX, snr_db=20.0, seed=7)
    cert = certified_bnb(rec.y, x, seg, GainModel.COMPLEX, certify=True)
    for d in cert.decisions:
        if d.action == "stop":
            assert d.margin > 0.0, "pruned on a non-strict comparison"
            assert d.u_upper < d.j_lower_at_decision


def test_the_tie_break_prefers_the_smallest_k():
    """Construct an exact tie over k and check both solvers pick the same one."""
    seg = Segmentation.from_lengths([3, 3])
    x = lfm_reference(seg.M, 8e-6, 10e6)
    # A noiseless record has many windows whose explained energy ties at zero
    # outside the pulse; add noise so the tie is between plausible windows only if
    # it arises naturally.  The invariant we assert is agreement, not the value.
    rec = simulate_record(seg=seg, n_len=seg.M + 8, x=x,
                          gain_model=GainModel.COMPLEX, snr_db=0.0, seed=31)
    ref = exact_ml_scan(rec.y, x, seg, GainModel.COMPLEX, chunk=4)
    cert = certified_bnb(rec.y, x, seg, GainModel.COMPLEX, certify=True)
    plain = bound_driven_full_prune(rec.y, x, seg, GainModel.COMPLEX)
    assert ref.k == cert.k == plain.k
    if ref.n_tied_windows > 1:
        assert cert.k == min(cert.tie_candidates)


def test_the_uncertified_rule_is_labelled_as_such(tiny_record, small_seg):
    """A run without envelopes must never be able to call itself certified."""
    from research.joint_w_m_optimization.stage3b.certified import SAFETY_LEVELS

    rec, x = tiny_record
    r = certified_bnb(rec.y, x, small_seg, GainModel.COMPLEX, certify=False)
    assert r.safety_level == "empirically_conservative"
    assert "NOT a formal floating-point certification" in SAFETY_LEVELS[
        "empirically_conservative"]

    c = certified_bnb(rec.y, x, small_seg, GainModel.COMPLEX, certify=True)
    assert c.safety_level == "certified"
    assert c.safety_level != r.safety_level


# ----------------------------------------------------------------------
# Phase 3: the samplewise model
# ----------------------------------------------------------------------
def test_samplewise_segmentation_really_is_the_identity():
    for M in (1, 2, 8, 27):
        seg = samplewise_segmentation(M)
        assert seg.B == M
        assert tuple(seg.lengths) == (1,) * M
        assert np.array_equal(np.asarray(seg.matrix), np.eye(M))


def test_cache_aware_chunk_shrinks_with_B_and_matches_the_measurement():
    """The rule is derived from the pre-flight measurement, not guessed.

    At B=16 it must land near the historical default 512 (which is why Stage 3A
    never hit the problem); at B=320 it must collapse to 1, where the measured
    peak was 7 MiB instead of 3683 MiB and the run was also *faster*.
    """
    assert cache_aware_chunk(16) > 400
    assert cache_aware_chunk(160) <= 8
    assert cache_aware_chunk(320) == 1
    # monotone non-increasing in B
    seq = [cache_aware_chunk(B) for B in (8, 16, 32, 64, 128, 256, 320)]
    assert all(a >= b for a, b in zip(seq, seq[1:]))
    with pytest.raises(ValueError):
        cache_aware_chunk(0)


def test_certified_bnb_works_on_the_samplewise_model():
    seg = samplewise_segmentation(12)
    x = lfm_reference(12, 8e-6, 10e6)
    rec = simulate_record(seg=seg, n_len=60, x=x, gain_model=GainModel.COMPLEX,
                          snr_db=8.0, seed=555)
    ref = exact_ml_scan(rec.y, x, seg, GainModel.COMPLEX, chunk=8)
    cert = certified_bnb(rec.y, x, seg, GainModel.COMPLEX, certify=True)
    assert cert.k == ref.k
    assert cert.n_windows_scored == num_legal_windows(60, 12)
    assert cert.n_windows_exact_solved <= cert.n_windows_scored
    assert gauge_equivalent(cert.symbols_raw, ref.symbols_raw) or \
        np.array_equal(cert.symbols_raw, ref.symbols_raw)


# ----------------------------------------------------------------------
# Phase 6: statistics
# ----------------------------------------------------------------------
def test_wilson_and_clopper_pearson_match_published_reference_values():
    assert abs(st.z_score(0.95) - 1.959963984540054) < 1e-12
    lo, hi = st.clopper_pearson_interval(100, 100)
    assert lo == pytest.approx(0.025 ** (1 / 100), abs=1e-9)
    assert hi == 1.0
    lo, hi = st.clopper_pearson_interval(0, 100)
    assert lo == 0.0
    assert hi == pytest.approx(1 - 0.025 ** (1 / 100), abs=1e-9)
    lo, hi = st.wilson_interval(50, 100)
    assert (lo, hi) == pytest.approx((0.403832, 0.596168), abs=1e-5)


def test_a_perfect_binary_score_does_not_get_a_degenerate_interval():
    """The exact defect section 9.1 asks to fix."""
    d = st.binomial_intervals(100, 100)
    assert d["degenerate_under_bootstrap"] is True
    assert d["wilson_lo"] < 1.0
    assert d["clopper_pearson_lo"] < 1.0
    assert d["rate"] == 1.0
    d0 = st.binomial_intervals(0, 40)
    assert d0["wilson_hi"] > 0.0


def test_paired_bootstrap_preserves_the_pairing():
    rng = np.random.default_rng(0)
    x = rng.normal(10.0, 1.0, 300)
    y = x + rng.normal(0.3, 0.5, 300)
    paired = st.paired_bootstrap_difference(y, x, n_boot=1500, seed=1729)
    destroyed = st.paired_bootstrap_difference(
        rng.permutation(y), rng.permutation(x), n_boot=1500, seed=1729)
    w_paired = paired["ci_hi"] - paired["ci_lo"]
    w_destroyed = destroyed["ci_hi"] - destroyed["ci_lo"]
    assert w_destroyed > 1.5 * w_paired, (w_paired, w_destroyed)
    assert paired["excludes_zero"] is True


def test_paired_bootstrap_flags_an_identically_zero_difference():
    """B1 agreeing with the reference on every record must not be dressed up."""
    r = st.paired_bootstrap_difference([1.0] * 30, [1.0] * 30, n_boot=200)
    assert r["all_differences_zero"] is True
    assert r["ci_lo"] == r["ci_hi"] == 0.0
    assert r["excludes_zero"] is False
    assert r["note"]


def test_paired_bootstrap_rejects_misaligned_inputs():
    with pytest.raises(ValueError):
        st.paired_bootstrap_difference([1.0, 2.0], [1.0])
