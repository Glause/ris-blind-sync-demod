"""Stage 3B-R1.1 tests: Problems A-D plus the section 7 and section 8 gates.

Every interval test asserts a **direction** against an exact reference, never mere
closeness.  An envelope that is close but on the wrong side is the only failure that
matters here, and a tolerance-based assertion would pass it.

The tie tests assert the tie *exists* before asserting how it was resolved, because
the Stage 3B campaign produced zero tied records and its tie assertions therefore
never executed -- a vacuous pass, which roadmap section 2.3 forbids.
"""
from __future__ import annotations

from fractions import Fraction

import numpy as np
import pytest
from mpmath import mp, mpf

from research.joint_w_m_optimization.fast_scan import exact_ml_scan
from research.joint_w_m_optimization.model import (
    GainModel, lfm_reference, num_legal_windows, pulse_energy, simulate_record,
)
from research.joint_w_m_optimization.phase_sweep import exact_phase_sweep, max_positive_real
from research.joint_w_m_optimization.segmentation import Segmentation
from research.joint_w_m_optimization.stage3b_r1.legacy import (
    LEGACY_SAFETY_LEVEL, run_legacy_b1,
)
from research.joint_w_m_optimization.stage3b_r1_1.certified_bnb import (
    CERTIFIED_TIED_MIN_K, CERTIFIED_UNIQUE, UNRESOLVED, CertificationError,
    certified_bnb_r1_1,
)
from research.joint_w_m_optimization.stage3b_r1_1.exact_rational import (
    certify_candidate, exact_correlations, exact_e_x, exact_objective,
    exact_window_optimum_from_c, fr, qpsk_index_of_exact,
)
from research.joint_w_m_optimization.stage3b_r1_1.interval_sum import (
    IntervalError, RealInterval, gamma, signed_sum_interval_fsum,
    signed_sum_interval_gamma,
)
from research.joint_w_m_optimization.stage3b_r1_1.tie_record import (
    build_tie_record, verify_tie_record,
)

mp.dps = 60


def _exact_sum(terms) -> mpf:
    s = mpf(0)
    for t in terms:
        s += mpf(float(t))
    return s


# ======================================================================
# Problem A -- signed-sum intervals
# ======================================================================
CANCELLATION_CASES = {
    "textbook_1e16": [1e16, -1e16, 1.0],
    "reordered": [1e16, 1.0, -1e16],
    "near_zero_huge_terms": [1e15, -1e15, 1e-5, -1e-5, 3e-6],
    "all_positive": [1.0, 2.0, 3.0, 4.0],
    "mixed_no_cancellation": [1.5, -0.25, 7.0, -3.5],
    "subnormal_scale": [5e-324, -5e-324, 1e-320],
    "huge_dynamic_range": [1e300, -1e300, 1e150, 1.0],
    "many_terms": list(np.linspace(-1.0, 1.0, 999)),
    "alternating": [(-1.0) ** i * (1.0 / (i + 1)) for i in range(64)],
}


@pytest.mark.parametrize("name", sorted(CANCELLATION_CASES))
def test_fsum_interval_brackets_the_exact_sum(name):
    """Direction, not proximity: S_lo <= S_exact <= S_hi in 60-digit arithmetic."""
    terms = CANCELLATION_CASES[name]
    ex = _exact_sum(terms)
    iv = signed_sum_interval_fsum(terms, terms)
    assert mpf(iv.lo) <= ex <= mpf(iv.hi), (name, iv, str(ex))


@pytest.mark.parametrize("name", sorted(CANCELLATION_CASES))
def test_gamma_interval_brackets_the_exact_sum(name):
    """The correctly stated gamma_{n-1} * sum|r_i| form, as an independent check."""
    terms = CANCELLATION_CASES[name]
    ex = _exact_sum(terms)
    iv = signed_sum_interval_gamma(terms, terms)
    assert mpf(iv.lo) <= ex <= mpf(iv.hi)


@pytest.mark.parametrize("name", sorted(CANCELLATION_CASES))
def test_fsum_interval_is_never_wider_than_the_gamma_form(name):
    """fsum is correctly rounded, so it must dominate the textbook bound."""
    t = CANCELLATION_CASES[name]
    a = signed_sum_interval_fsum(t, t)
    b = signed_sum_interval_gamma(t, t)
    assert b.lo <= a.lo and a.hi <= b.hi


def test_the_old_result_scaled_bound_is_unsound_under_sequential_cancellation():
    """The exact defect section 3 describes, demonstrated on sequential accumulation.

    ``np.sum`` uses pairwise summation and happens to return 1.0 here, which is why
    the defect went unnoticed.  A sequential left-to-right accumulation -- which is
    what any plain Python loop or many fused kernels do -- returns 0.0, and the old
    bound ``gamma_n * |result|`` then collapses to a zero-width interval around a
    value that is wrong by 1.0.  The test asserts the *bound* is unsound, not that
    numpy is broken.
    """
    terms = [1e16, 1.0, -1e16]
    seq = 0.0
    for t in terms:
        seq += t                                    # sequential, not pairwise
    assert seq == 0.0, "expected sequential accumulation to lose the 1.0"
    exact = 1.0
    old_lo = seq - gamma(2) * abs(seq)
    old_hi = seq + gamma(2) * abs(seq)
    assert not (old_lo <= exact <= old_hi), (
        "the result-scaled bound must fail here; if this fires, the demonstration "
        "no longer reproduces and the report claim must be withdrawn")
    # The replacement covers it, for both accumulation orders.
    # NOTE (fixed in R1.2): this line used to read `... or True`, which is a
    # tautology and therefore not a test at all.  The assertion below is the real
    # one: the fsum envelope of the *exact term list* must contain the exact sum,
    # and the gamma envelope of the same list must contain it too.
    assert signed_sum_interval_fsum(terms, terms).contains(exact), (
        "fsum envelope failed to contain the exact sum")
    iv = signed_sum_interval_fsum([seq], [seq])      # envelope of the computed sum
    assert iv.lo <= 0.0 <= iv.hi
    g = signed_sum_interval_gamma(terms, terms)
    assert g.lo <= exact <= g.hi, "gamma envelope failed to contain the exact sum"


def test_interval_arithmetic_rounds_outward_and_rejects_the_degenerate():
    a = RealInterval.rounded(1.0 / 3.0)
    b = RealInterval.rounded(0.1)
    assert (a + b).contains(1.0 / 3.0 + 0.1)
    assert (a - b).contains(1.0 / 3.0 - 0.1)
    assert (a * b).contains((1.0 / 3.0) * 0.1)
    assert a.sqr().contains((1.0 / 3.0) ** 2)
    assert a.abs().contains(abs(1.0 / 3.0))
    assert RealInterval.exact(1.0).div(RealInterval.exact(3.0)).contains(1.0 / 3.0)

    for bad in (
        lambda: RealInterval(float("nan"), 1.0),
        lambda: RealInterval(2.0, 1.0),
        lambda: RealInterval.exact(float("inf")),
        lambda: signed_sum_interval_fsum([1.0, float("inf")], [1.0, float("inf")]),
        lambda: signed_sum_interval_fsum([], []),
        lambda: signed_sum_interval_fsum([1.0], [1.0, 2.0]),
        lambda: signed_sum_interval_fsum([2.0], [1.0]),
        lambda: RealInterval.exact(1.0).div(RealInterval(-1.0, 1.0)),
        lambda: RealInterval.exact(1e300) * RealInterval.exact(1e300),
    ):
        with pytest.raises(IntervalError):
            bad()


def test_gamma_identity_and_overflow_guard():
    for a, b in ((2, 3), (1, 5), (3, 17), (20, 40)):
        assert abs(gamma(a) + gamma(b) + gamma(a) * gamma(b) - gamma(a + b)) < 1e-20
    with pytest.raises(OverflowError):
        gamma(2 ** 60)


# ======================================================================
# Problem B -- exact rational objectives
# ======================================================================
def test_float_to_fraction_lift_is_bit_exact_not_decimal():
    assert fr(0.1) == Fraction(3602879701896397, 2 ** 55)
    assert fr(0.1) != Fraction(1, 10)
    v = float(np.nextafter(1.0, 2.0))
    assert fr(v) == Fraction(v)
    assert fr(v) != Fraction(1)


def test_exact_alphabet_membership_rejects_a_near_miss():
    assert qpsk_index_of_exact(1j) == 1
    assert qpsk_index_of_exact(-1 + 0j) == 2
    assert qpsk_index_of_exact(1 + 1e-15j) is None
    assert qpsk_index_of_exact(0.7071 + 0.7071j) is None


def test_exact_objective_matches_the_enumerated_window_optimum():
    seg = Segmentation.from_lengths([2, 3, 2])
    x = lfm_reference(seg.M, 8e-6, 10e6)
    rec = simulate_record(seg=seg, n_len=seg.M + 4, x=x,
                          gain_model=GainModel.COMPLEX, snr_db=8.0, seed=77)
    e_x = exact_e_x(rec.y.size and x)
    L = num_legal_windows(rec.y.size, seg.M)
    c_exact = exact_correlations(rec.y, x, seg, list(range(L)))
    for gm in (GainModel.COMPLEX, GainModel.POSITIVE_REAL):
        for k in range(L):
            opt = exact_window_optimum_from_c(c_exact[k], e_x, gm)
            cert = certify_candidate(k, opt.symbols, c_exact[k], e_x, gm)
            assert cert.j_exact_is_window_optimum
            assert cert.j_exact == opt.j_star
            assert exact_objective(opt.symbols, c_exact[k], e_x, gm) == opt.j_star


def test_exact_arithmetic_separates_values_that_float64_cannot():
    v1 = Fraction(1, 3)
    v2 = v1 + Fraction(1, 10 ** 30)
    assert float(v1) == float(v2)
    assert v1 != v2 and v1 < v2


def test_infeasible_symbols_are_refused_an_exact_objective():
    e_x = Fraction(2)
    with pytest.raises(ValueError):
        exact_objective([1 + 1e-15j, 1j], [1 + 0j, 1 + 0j], e_x, GainModel.COMPLEX)
    with pytest.raises(ValueError):
        certify_candidate(0, np.array([1 + 1e-15j, 1j]), [1 + 0j, 1 + 0j], e_x,
                          GainModel.COMPLEX)


def test_exact_enumeration_refuses_to_guess_above_b_eight():
    e_x = Fraction(8)
    row = [1 + 0j] * 9
    with pytest.raises(MemoryError):
        exact_window_optimum_from_c(row, e_x, GainModel.COMPLEX)


# ======================================================================
# Problem C -- end-to-end certified search
# ======================================================================
#: Explicit, stable seed table for the end-to-end agreement test.  A literal dict
#: rather than a derived value, so the same commit always exercises the same
#: records and a failure can be reproduced from the reported seed alone.
R11_SEEDS = {
    ("complex", -4.0): 20260101,
    ("complex", 4.0): 20260102,
    ("complex", 16.0): 20260103,
    ("positive_real", -4.0): 20260104,
    ("positive_real", 4.0): 20260105,
    ("positive_real", 16.0): 20260106,
}

SEGS = [Segmentation.from_lengths([2, 3, 2]),
        Segmentation.from_lengths([3] * 4),
        Segmentation.from_lengths([1] * 6),
        Segmentation.from_lengths([2, 2, 3, 1]),
        Segmentation.from_lengths([4, 1, 4])]


@pytest.mark.parametrize("gain_model", [GainModel.COMPLEX, GainModel.POSITIVE_REAL])
@pytest.mark.parametrize("snr", [-4.0, 4.0, 16.0])
def test_certified_bnb_matches_full_window_exact_ml(gain_model, snr):
    """Section 8.1: per-record agreement, with an exact-rational cross-check."""
    # Seeds are derived from a literal, stable integer table -- never from
    # hash(str), which Python randomises per process (PYTHONHASHSEED) and which
    # therefore made this test irreproducible across runs.  Fixed in R1.2 per
    # roadmap section 6.2.
    seed = R11_SEEDS[(gain_model.value, snr)]
    rng = np.random.default_rng(seed)
    for seg in SEGS:
        x = lfm_reference(seg.M, 8e-6, 10e6)
        rec = simulate_record(seg=seg, n_len=seg.M + 7, x=x, gain_model=gain_model,
                              snr_db=snr, seed=int(rng.integers(1 << 30)))
        ref = exact_ml_scan(rec.y, x, seg, gain_model, chunk=4)
        cert = certified_bnb_r1_1(rec.y, x, seg, gain_model)

        assert cert.k == ref.k, (seg.lengths, ref.k, cert.k)
        assert cert.explained == pytest.approx(ref.explained, rel=1e-12)
        assert cert.status in (CERTIFIED_UNIQUE, CERTIFIED_TIED_MIN_K)
        assert cert.safety_level == "certified_exact"
        # window accounting must be internally consistent
        assert cert.n_windows_scored == num_legal_windows(rec.y.size, seg.M)
        assert cert.n_windows_exact_solved + cert.n_windows_pruned == cert.n_windows_scored
        assert cert.n_windows_exact_solved <= cert.n_windows_scored

        # Independent exact check: the returned symbols attain the exact optimum of
        # the exact correlations of the raw binary64 record.
        e_x = exact_e_x(x)
        c_ex = exact_correlations(rec.y, x, seg, [cert.k])
        opt = exact_window_optimum_from_c(c_ex[0], e_x, gain_model)
        got = exact_objective(cert.symbols, c_ex[0], e_x, gain_model)
        assert got == opt.j_star, "returned symbols are not the exact window optimum"


def test_every_prune_decision_is_strict_and_auditable():
    seg = Segmentation.from_lengths([2, 3, 2])
    x = lfm_reference(seg.M, 8e-6, 10e6)
    rec = simulate_record(seg=seg, n_len=seg.M + 9, x=x,
                          gain_model=GainModel.COMPLEX, snr_db=10.0, seed=99)
    r = certified_bnb_r1_1(rec.y, x, seg, GainModel.COMPLEX)
    stops = [d for d in r.decisions if d.action == "stop"]
    assert len(stops) == 1
    d = stops[0]
    assert d.margin is not None and d.margin > 0.0, "prune was not strict"
    assert d.u_upper < d.j_lower_at_decision
    solved = [x for x in r.decisions if x.action == "solved"]
    assert len(solved) == r.n_windows_exact_solved
    # the timing split must be complete and sum to (about) the total
    t = r.timings_s
    parts = t["correlation_s"] + t["bound_s"] + t["sort_s"] + t["exact_solve_s"] + t["refine_s"] + t["certify_s"]
    assert parts <= t["total_s"] * 1.05 + 1e-9


def test_the_incumbent_that_prunes_is_the_candidate_that_is_returned():
    """Section 2.2 criteria 3 and 4, checked on the returned record itself."""
    seg = Segmentation.from_lengths([3, 4, 2, 5])
    x = lfm_reference(seg.M, 8e-6, 10e6)
    rec = simulate_record(seg=seg, n_len=seg.M + 9, x=x,
                          gain_model=GainModel.COMPLEX, snr_db=6.0, seed=2024)
    r = certified_bnb_r1_1(rec.y, x, seg, GainModel.COMPLEX)
    winner = next(c for c in r.candidates if c.k == r.k)
    # every stop decision used the winner's lower bound, not some other candidate's
    for d in r.decisions:
        if d.action == "stop":
            assert d.j_lower_at_decision == pytest.approx(winner.j_lower, rel=0, abs=0)
    assert winner.j_exact_is_optimum
    assert r.explained == pytest.approx(float(winner.j_exact), rel=1e-15)


# ======================================================================
# Problem D -- deterministic tie with the full refinement path
# ======================================================================
@pytest.mark.parametrize("gain_model", [GainModel.COMPLEX, GainModel.POSITIVE_REAL])
def test_exact_tie_with_unequal_bounds_is_certified_as_tied_min_k(gain_model):
    tr = build_tie_record(gain_model)
    v = verify_tie_record(tr)

    # 1. the tie is real, exact, and the bounds really differ
    assert v["intended_pair_both_tied"] is True
    assert v["j_star_is_rational"] is True
    assert v["u1_differs"] is True
    assert v["larger_k_has_larger_u1"] is True
    assert v["n_tied_windows"] >= 2

    # 2. the certified search reaches the tie branch and returns the smallest k
    cert = certified_bnb_r1_1(tr.y, tr.x, tr.seg, gain_model)
    assert cert.status == CERTIFIED_TIED_MIN_K, cert.status_reason
    assert cert.k == v["smallest_tied_k"]
    assert set(cert.tied_ks) == set(v["tied_ks"])
    assert cert.n_refinements >= 1
    assert "exact_enumeration" in cert.refinement_kinds

    # 3. it agrees with the full-window reference
    ref = exact_ml_scan(tr.y, tr.x, tr.seg, gain_model, chunk=4)
    assert ref.k == cert.k
    assert ref.n_tied_windows == len(v["tied_ks"])


@pytest.mark.parametrize("gain_model", [GainModel.COMPLEX, GainModel.POSITIVE_REAL])
def test_legacy_b1_breaks_the_smallest_k_rule_on_this_record(gain_model):
    """The F6 defect, demonstrated on real data rather than argued from code.

    This test *documents a known failure of the legacy implementation*.  It asserts
    the disagreement so that if the legacy code is ever repaired the test fails and
    the reports get updated, instead of silently going stale.
    """
    tr = build_tie_record(gain_model)
    ref = exact_ml_scan(tr.y, tr.x, tr.seg, gain_model, chunk=4)
    leg = run_legacy_b1(tr.y, tr.x, tr.seg, gain_model)
    cert = certified_bnb_r1_1(tr.y, tr.x, tr.seg, gain_model)

    assert leg.safety_level == LEGACY_SAFETY_LEVEL
    assert leg.certified is False
    assert cert.k == ref.k
    # legacy returns a tied-but-not-smallest window; its objective is still optimal
    assert leg.k != ref.k, "legacy now honours smallest-k; update the R1.1 reports"
    assert leg.explained == pytest.approx(ref.explained, rel=1e-12)


# ======================================================================
# Section 7 -- degenerate and illegal inputs
# ======================================================================
def _small_record():
    seg = Segmentation.from_lengths([2, 3])
    x = lfm_reference(seg.M, 8e-6, 10e6)
    rec = simulate_record(seg=seg, n_len=seg.M + 5, x=x,
                          gain_model=GainModel.COMPLEX, snr_db=6.0, seed=5)
    return rec, x, seg


def test_non_finite_and_mismatched_inputs_raise_instead_of_certifying():
    rec, x, seg = _small_record()
    y_nan = rec.y.copy(); y_nan[2] = complex("nan")
    y_inf = rec.y.copy(); y_inf[2] = complex("inf")
    x_nan = x.copy(); x_nan[1] = complex("nan")

    for yy, xx in ((y_nan, x), (y_inf, x), (rec.y, x_nan)):
        with pytest.raises(CertificationError):
            certified_bnb_r1_1(yy, xx, seg, GainModel.COMPLEX)
    with pytest.raises(CertificationError):
        certified_bnb_r1_1(rec.y[:3], x, seg, GainModel.COMPLEX)      # N < M
    with pytest.raises(CertificationError):
        certified_bnb_r1_1(np.zeros(0, dtype=complex), x, seg, GainModel.COMPLEX)
    with pytest.raises(CertificationError):
        certified_bnb_r1_1(rec.y, x[:3], seg, GainModel.COMPLEX)      # len(x) != M


def test_unsupported_dtype_is_rejected_rather_than_silently_cast():
    rec, x, seg = _small_record()
    with pytest.raises(CertificationError):
        certified_bnb_r1_1(rec.y.astype(np.complex64), x.astype(np.complex64),
                           seg, GainModel.COMPLEX)


def test_a_zero_record_is_an_all_windows_tie_not_an_error():
    """y == 0 makes every window's optimum exactly 0: a genuine n-way tie."""
    rec, x, seg = _small_record()
    z = np.zeros(rec.y.size, dtype=np.complex128)
    r = certified_bnb_r1_1(z, x, seg, GainModel.COMPLEX)
    assert r.status == CERTIFIED_TIED_MIN_K
    assert r.k == 0
    assert r.explained == 0.0
    assert len(r.tied_ks) == r.n_windows_scored
    assert r.safety_level == "certified_exact"


def test_zero_energy_reference_is_refused():
    seg = Segmentation.from_lengths([2, 3])
    x0 = np.zeros(seg.M, dtype=np.complex128)
    y = np.ones(seg.M + 5, dtype=np.complex128)
    with pytest.raises(CertificationError):
        certified_bnb_r1_1(y, x0, seg, GainModel.COMPLEX)


# ======================================================================
# Section 9 -- cost accounting is present, not merely claimed
# ======================================================================
def test_the_timing_split_exposes_the_refinement_and_certification_costs():
    tr = build_tie_record(GainModel.COMPLEX)
    r = certified_bnb_r1_1(tr.y, tr.x, tr.seg, GainModel.COMPLEX)
    for key in ("correlation_s", "bound_s", "sort_s", "exact_solve_s",
                "refine_s", "certify_s", "total_s"):
        assert key in r.timings_s
        assert r.timings_s[key] >= 0.0
    assert r.timings_s["refine_s"] > 0.0, "the tie record must exercise refinement"
    assert isinstance(r.n_refinements, int) and r.n_refinements >= 1
