"""Stage 3B-R1.3 tests: the twenty categories required by task book section 9.

Two rules, both learned from defects this round is fixing.

**Assert a direction against an exact reference, never a proximity.**  Every bound test
asserts ``L_computed <= V_exact <= U_computed`` with ``V_exact`` a ``Fraction`` lifted
from the raw binary64 input.  ``assert abs(a-b) < tol`` passes for a bound that is close
on the wrong side, which is the only side that matters -- and R1.2's ``gamma`` was below
its exact value for 7 of 12 sampled ``n`` while every proximity check still passed.

**Prove the precondition before asserting the conclusion.**  The mixed-validity test
first asserts that the record really does contain both valid and invalid windows, and
that the invalid ones sit where the old logic would skip them.  R1.1 shipped tie
assertions that never executed because its campaign produced no tied records; a test
whose premise is false reports a pass while testing nothing.

Seeds are literal integers (``SEEDS``), never ``hash(str)``: Python randomises string
hashes per process, so a hash-derived seed is not reproducible from a reported number.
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

from research.joint_w_m_optimization.fast_scan import exact_ml_scan, fast_block_correlations
from research.joint_w_m_optimization.model import (
    GainModel, lfm_reference, num_legal_windows, simulate_record,
)
from research.joint_w_m_optimization.segmentation import Segmentation
from research.joint_w_m_optimization.stage3b_r1_1.exact_rational import (
    QPSK_GAUSSIAN, fr, qpsk_index_of_exact,
)
from research.joint_w_m_optimization.stage3b_r1_1.tie_record import (
    build_tie_record, verify_tie_record,
)
from research.joint_w_m_optimization.stage3b_r1_2.certified_bnb import certified_bnb_r1_2
from research.joint_w_m_optimization.stage3b_r1_2.correlation_bounds import (
    correlation_error_bound_r12,
)
from research.joint_w_m_optimization.stage3b_r1_2.exact_phase_sweep import (
    exact_complex_window_optimum_sweep,
)
from research.joint_w_m_optimization.stage3b_r1_2.exact_rational import (
    exact_correlation_row, exact_e_x, exact_objective,
    exact_positive_real_window_optimum,
)
from research.joint_w_m_optimization.stage3b_r1_3.certified_bnb import (
    CERTIFIED_TIED_MIN_K, CERTIFIED_UNIQUE, UNRESOLVED, CertificationError,
    certified_bnb_r1_3,
)
from research.joint_w_m_optimization.stage3b_r1_3.correlation_bounds import (
    controlled_block_correlations, correlation_error_bound_r13, modulus_upper,
    sum_of_moduli_upper, t_upper_terms, upper_envelope, verify_bound_against_exact,
)
from research.joint_w_m_optimization.stage3b_r1_3.exact_rational import (
    norm2_interval, residual_interval, solve_inner,
)
from research.joint_w_m_optimization.stage3b_r1_3.interval_sum import (
    ETA, SMALLEST_NORMAL, UnderflowEnvironmentError, add_down_nonneg, add_up_nonneg,
    check_underflow_environment, float_down, float_up, gamma_exact, gamma_up,
    mul_down_nonneg, mul_up_nonneg, sum_down_nonneg, sum_up_nonneg,
    verify_float_of_fraction_is_correctly_rounded,
)

GAIN_MODELS = [GainModel.COMPLEX, GainModel.POSITIVE_REAL]

#: Literal seed table.  Mirrored into results/seed_manifest.json by the benchmark.
SEEDS = {
    ("complex", -4.0): 20261301,
    ("complex", 0.0): 20261302,
    ("complex", 4.0): 20261309,
    ("complex", 6.0): 20261310,
    ("complex", 10.0): 20261303,
    ("complex", 12.0): 20261304,
    ("positive_real", -4.0): 20261305,
    ("positive_real", 0.0): 20261306,
    ("positive_real", 4.0): 20261311,
    ("positive_real", 6.0): 20261312,
    ("positive_real", 10.0): 20261307,
    ("positive_real", 12.0): 20261308,
}

U53 = 2.0 ** -53


def _seed(gm, snr):
    return SEEDS[(gm.value, float(snr))]


def _record(seg, gm, snr, n_extra=24, seed=None):
    x = lfm_reference(seg.M, 8e-6, 10e6)
    s = _seed(gm, snr) if seed is None else seed
    rec = simulate_record(seg=seg, n_len=seg.M + n_extra, x=x, gain_model=gm,
                          snr_db=snr, seed=s)
    return rec, x


def _exact_truth(seg, y, x, gm):
    """Exact ``J*_k`` for EVERY window, by enumeration or the rational sweep.

    This is the independent oracle: correlations are lifted from the raw binary64
    ``x, y`` in ``Fraction``, never taken from any float64 routine.  Comparing two
    algorithms that share ``fast_block_correlations`` would not be independent, which
    is what section 9.1 forbids.
    """
    e_x = exact_e_x(x)
    L = num_legal_windows(y.size, seg.M)
    js = []
    for k in range(L):
        c = exact_correlation_row(y, x, seg, k)
        if gm is GainModel.POSITIVE_REAL:
            js.append(exact_positive_real_window_optimum(c, e_x).j_star)
        elif seg.B <= 6:
            from research.joint_w_m_optimization.stage3b_r1_2.exact_rational import (
                exact_complex_window_optimum,
            )
            js.append(exact_complex_window_optimum(c, e_x).j_star)
        else:
            js.append(exact_complex_window_optimum_sweep(c, e_x)[0])
    return js, e_x


def _mixed_validity_record():
    """A real record with BOTH valid and invalid windows under the R1.3 bound.

    R1.3's bound is provable in the subnormal range, so subnormality no longer
    invalidates a window; the remaining invalidity source is overflow of ``sum T_i``.
    To overflow ``sum T_i`` while keeping ``J*`` representable, exploit the asymmetry
    between the two quantities: ``T_i`` uses ``|Re|+|Im|`` (no cancellation) while
    ``c`` uses signed sums.  With ``x = s*ones`` and ``y`` alternating ``+-A`` on the
    first ``M`` samples and zero afterwards:

        sum T_i = q*s*A  -> overflow for q=8, s=1e153, A=3.5e154  (2.8e308)
        J*      = A^2/M  -> 1.53e308, inside binary64
        c       -> cancels to 0 for even-aligned windows

    Windows overlapping the huge region have an invalid bound; windows past it have a
    valid (zero) bound.  Verified by the test before anything is asserted about them.
    """
    seg = Segmentation.from_lengths([8])
    s, A = 1e153, 3.5e154
    x = np.full(8, s, dtype=np.complex128)
    y = np.zeros(24, dtype=np.complex128)
    y[0:8] = A * np.array([1, -1] * 4, dtype=np.float64)
    return seg, x, y


# ======================================================================
# 1, 2, 3, 4, 5 -- the T_i construction, step by step
# ======================================================================
def test_category1_q1_counterexample_T_upper_beats_exact_T():
    """Category 1: ``x = y = 1 + j*2^-53``, ``q = 1``.  The task book's counterexample.

    ``fl(1+u) = 1`` by ties-to-even, so R1.2's computed ``T~ = 1`` while the exact
    ``T = (1+u)^2 > 1``.  The test pins BOTH halves: the premise (the float sum really
    does lose ``u``) and the fix (the outward construction really does exceed it).
    """
    x = np.array([complex(1.0, U53)], dtype=np.complex128)
    y = np.array([complex(1.0, U53)], dtype=np.complex128)
    # premise
    assert 1.0 + U53 == 1.0, "ties-to-even must round 1+2^-53 down to 1"
    T_exact = (1 + Fraction(1, 2) ** 53) ** 2
    T_r12 = float((np.abs(x.real) + np.abs(x.imag))[0]
                  * (np.abs(y.real) + np.abs(y.imag))[0])
    assert fr(T_r12) < T_exact, "R1.2's plain-float T must understate the exact T"
    # fix
    Tu = t_upper_terms(x, y)
    assert fr(Tu[0]) >= T_exact, "the outward T must dominate the exact T"
    # and the resulting correlation bound must hold
    seg = Segmentation.from_lengths([1])
    cb = correlation_error_bound_r13(y, x, seg)
    cf = controlled_block_correlations(y, x, seg)
    a, b = exact_correlation_row(y, x, seg, 0)[0]
    d = abs(a - fr(cf[0, 0].real)) + abs(b - fr(cf[0, 0].imag))
    assert d <= fr(cb.error[0, 0])
    assert cb.valid[0, 0]


@pytest.mark.parametrize("q", [1, 2])
def test_category2_constructive_bound_for_q1_and_q2(q):
    """Category 2: constructive error-bound checks at the two shortest block lengths."""
    seg = Segmentation.from_lengths([q])
    for scale in (1.0, 1e-160, 1e150):
        x = np.full(q, complex(1.0, U53), dtype=np.complex128) * scale
        y = np.full(q + 2, complex(1.0, U53), dtype=np.complex128) * scale
        cb = correlation_error_bound_r13(y, x, seg)
        cf = controlled_block_correlations(y, x, seg)
        for k in range(num_legal_windows(y.size, seg.M)):
            a, b = exact_correlation_row(y, x, seg, k)[0]
            if not (np.isfinite(cf[k, 0].real) and np.isfinite(cf[k, 0].imag)):
                continue
            d = abs(a - fr(cf[k, 0].real)) + abs(b - fr(cf[k, 0].imag))
            assert d <= fr(cb.error[k, 0]), f"q={q} scale={scale} k={k}"


def test_category3_ax_ay_addition_rounds_outward():
    """Category 3: the ``|Re|+|Im|`` sums must be outward, including the losing case."""
    rng = np.random.default_rng(20261310)
    for _ in range(200):
        v = (rng.standard_normal(4) + 1j * rng.standard_normal(4))
        v *= 10.0 ** float(rng.integers(-160, 160))
        exact = [abs(fr(z.real)) + abs(fr(z.imag)) for z in v]
        # the private helper is what t_upper_terms uses; exercise it through the public
        # product with a unit second factor so the sum direction is what is measured
        got = t_upper_terms(v, np.ones_like(v))
        for e, g in zip(exact, got):
            assert fr(g) >= e, f"|Re|+|Im| rounded inward: {float(g)} < {float(e)}"
    # the specific ties-to-even loser
    v = np.array([complex(1.0, U53)], dtype=np.complex128)
    assert float((np.abs(v.real) + np.abs(v.imag))[0]) == 1.0   # plain float loses u
    assert fr(t_upper_terms(v, np.ones_like(v))[0]) >= 1 + Fraction(1, 2) ** 53


def test_category4_T_product_rounds_outward():
    """Category 4: the ``ax*ay`` product must be outward, including underflow to zero."""
    rng = np.random.default_rng(20261311)
    n_checked = 0
    for _ in range(200):
        # exponents capped so the product stays inside binary64: an overflowing product
        # is outside the model (_validate rejects it) and is not what this test is about
        a = np.abs(rng.standard_normal(3)) * 10.0 ** float(rng.integers(-150, 150))
        b = np.abs(rng.standard_normal(3)) * 10.0 ** float(rng.integers(-150, 150))
        got = mul_up_nonneg(a, b)
        for ai, bi, gi in zip(a, b, got):
            if not np.isfinite(gi):
                continue
            assert fr(gi) >= fr(ai) * fr(bi)
            n_checked += 1
    assert n_checked > 0
    # a product that flushes to zero must still be bounded above by the outward step
    a = np.array([2.0 ** -600])
    b = np.array([2.0 ** -600])
    assert float(a[0] * b[0]) == 0.0
    assert fr(mul_up_nonneg(a, b)[0]) >= Fraction(2) ** -1200
    # an exact zero must stay zero, not become a manufactured subnormal
    z = mul_up_nonneg(np.array([0.0]), np.array([1e300]))
    assert z[0] == 0.0


def test_category5_T_accumulation_rounds_outward():
    """Category 5: the term-by-term accumulation must dominate the exact sum."""
    rng = np.random.default_rng(20261312)
    for n in (1, 2, 8, 20, 320):
        terms = np.abs(rng.standard_normal((n, 3))) * 10.0 ** float(rng.integers(-160, 160))
        got = sum_up_nonneg(terms)
        for j in range(3):
            exact = sum((fr(terms[i, j]) for i in range(n)), Fraction(0))
            assert fr(got[j]) >= exact, f"n={n} col={j}: accumulation rounded inward"
        lo = sum_down_nonneg(terms)
        for j in range(3):
            exact = sum((fr(terms[i, j]) for i in range(n)), Fraction(0))
            assert fr(lo[j]) <= exact


# ======================================================================
# 6, 7, 8 -- underflow, subnormal, and the complex accumulation bound
# ======================================================================
def test_category6_T_underflow_and_subnormal_still_bounded():
    """Category 6: subnormal and underflowed ``T`` terms must not break the bound.

    R1.2 invalidated these windows; R1.3's absolute ``ETA`` floor makes the bound
    provable there, so the window stays valid AND the bound holds.  Both are asserted.
    """
    seg = Segmentation.from_lengths([4])
    for scale in (1e-160, 1e-200, 1e-310):
        x = np.full(4, complex(1.0, 1.0), dtype=np.complex128) * scale
        y = np.full(7, complex(1.0, 1.0), dtype=np.complex128) * scale
        cb = correlation_error_bound_r13(y, x, seg)
        cf = controlled_block_correlations(y, x, seg)
        for k in range(num_legal_windows(y.size, seg.M)):
            a, b = exact_correlation_row(y, x, seg, k)[0]
            d = abs(a - fr(cf[k, 0].real)) + abs(b - fr(cf[k, 0].imag))
            assert d <= fr(cb.error[k, 0]), f"scale={scale} k={k}: {float(d)} > {cb.error[k,0]}"
        assert cb.n_subnormal_windows > 0 or cb.n_underflow_terms > 0, (
            "the construction must actually reach the subnormal/underflow range")


def test_category7_complex_product_intermediate_underflow():
    """Category 7: the real/imaginary intermediates of the complex product underflow.

    With ``x = y = 1e-200*(1+j)`` every real multiply is ``1e-400``, far below the
    subnormal floor, so all four intermediates flush to zero.  The bound must still
    dominate the exact correlation error, which is itself tiny but non-zero.
    """
    seg = Segmentation.from_lengths([3])
    x = np.full(3, complex(1e-200, 1e-200), dtype=np.complex128)
    y = np.full(6, complex(1e-200, 1e-200), dtype=np.complex128)
    cb = correlation_error_bound_r13(y, x, seg)
    cf = controlled_block_correlations(y, x, seg)
    assert np.all(cf == 0.0), "the float correlation must have flushed to zero"
    for k in range(num_legal_windows(y.size, seg.M)):
        a, b = exact_correlation_row(y, x, seg, k)[0]
        assert (a, b) != (Fraction(0), Fraction(0)), "the exact correlation is non-zero"
        d = abs(a) + abs(b)
        assert d <= fr(cb.error[k, 0]), (
            f"k={k}: exact |c|={float(d)} exceeds the bound {cb.error[k,0]}")


@pytest.mark.parametrize("q", [1, 2, 20, 320])
def test_category8_complex_accumulation_bound_holds(q):
    """Category 8: the full complex multiply-and-accumulate bound, at four block lengths."""
    seg = Segmentation.from_lengths([q])
    rng = np.random.default_rng(20261313 + q)
    n_checked = 0
    for scale in (1.0, 1e-100, 1e100):
        x = (rng.standard_normal(q) + 1j * rng.standard_normal(q)) * scale
        y = (rng.standard_normal(q + 5) + 1j * rng.standard_normal(q + 5)) * scale
        cb = correlation_error_bound_r13(y, x, seg)
        cf = controlled_block_correlations(y, x, seg)
        for k in range(num_legal_windows(y.size, seg.M)):
            a, b = exact_correlation_row(y, x, seg, k)[0]
            if not (np.isfinite(cf[k, 0].real) and np.isfinite(cf[k, 0].imag)):
                continue
            d = abs(a - fr(cf[k, 0].real)) + abs(b - fr(cf[k, 0].imag))
            assert d <= fr(cb.error[k, 0]), f"q={q} scale={scale} k={k}"
            n_checked += 1
    assert n_checked > 0


# ======================================================================
# 9, 10 -- production q=20 and samplewise q=320
# ======================================================================
@pytest.mark.parametrize("gm", GAIN_MODELS, ids=lambda g: g.value)
def test_category9_production_q20(gm):
    """Category 9: ``q = 20``, ``B = 16``, ``M = 320``, ``L = 2881``."""
    seg = Segmentation.from_lengths([20] * 16)
    x = lfm_reference(seg.M, 8e-6, 10e6)
    rec = simulate_record(seg=seg, n_len=3200, x=x, gain_model=gm, snr_db=0.0,
                          seed=_seed(gm, 0.0))
    rep = verify_bound_against_exact(rec.y, x, seg, ks=[0, 1, 675, 1440, 2880])
    assert rep["n_violations"] == 0, rep["violations"]
    assert rep["n_compared"] > 0
    r = certified_bnb_r1_3(rec.y, x, seg, gm)
    assert r.k == exact_ml_scan(rec.y, x, seg, gm).k
    assert r.status in (CERTIFIED_UNIQUE, CERTIFIED_TIED_MIN_K)
    assert r.n_windows_scored == 2881


@pytest.mark.parametrize("gm", GAIN_MODELS, ids=lambda g: g.value)
def test_category10_samplewise_q1_B320(gm):
    """Category 10: samplewise ``S = I_M`` with ``M = 320``, so every ``q_r = 1``.

    ``q = 1`` is the case where the task book's counterexample bites hardest: there is
    no accumulation to average the construction error away.
    """
    seg = Segmentation.from_lengths([1] * 320)
    x = lfm_reference(seg.M, 8e-6, 10e6)
    rec = simulate_record(seg=seg, n_len=640, x=x, gain_model=gm, snr_db=10.0,
                          seed=_seed(gm, 10.0))
    cb = correlation_error_bound_r13(rec.y, x, seg)
    assert cb.max_q == 1
    rep = verify_bound_against_exact(rec.y, x, seg, ks=[0, 1, 160, 320])
    assert rep["n_violations"] == 0, rep["violations"]
    r = certified_bnb_r1_3(rec.y, x, seg, gm)
    assert r.k == exact_ml_scan(rec.y, x, seg, gm).k
    assert r.status in (CERTIFIED_UNIQUE, CERTIFIED_TIED_MIN_K)


def test_category10b_samplewise_q320_single_block():
    """Category 10 variant: one block of length 320, the longest accumulation."""
    seg = Segmentation.from_lengths([320])
    x = lfm_reference(seg.M, 8e-6, 10e6)
    rec = simulate_record(seg=seg, n_len=640, x=x, gain_model=GainModel.COMPLEX,
                          snr_db=10.0, seed=20261320)
    cb = correlation_error_bound_r13(rec.y, x, seg)
    assert cb.max_q == 320
    rep = verify_bound_against_exact(rec.y, x, seg, ks=[0, 1, 160, 320])
    assert rep["n_violations"] == 0, rep["violations"]


# ======================================================================
# 11, 12, 13 -- mixed validity, no skipped invalid window, valid pruning intact
# ======================================================================
def test_category11_mixed_validity_precondition_then_behaviour():
    """Category 11 + 12: the record really is mixed, and no invalid window is skipped.

    The precondition is asserted FIRST.  Without it the test could pass on a record
    where every window is valid, which would exercise nothing -- the vacuous-pass
    failure mode R1.1 shipped.
    """
    seg, x, y = _mixed_validity_record()
    L = num_legal_windows(y.size, seg.M)
    cb = correlation_error_bound_r13(y, x, seg)
    invalid = [k for k in range(L) if not cb.window_valid(k)]
    valid = [k for k in range(L) if cb.window_valid(k)]

    # --- preconditions ---
    assert invalid, "the construction must produce at least one invalid window"
    assert valid, "the construction must produce at least one valid window"
    assert any("overflow" in s for s in cb.invalid_reasons)
    # the invalid windows' correlations are finite, so J* is representable and the
    # record is not simply rejected outright
    cf = controlled_block_correlations(y, x, seg)
    assert all(np.all(np.isfinite(cf[k])) for k in invalid)

    r = certified_bnb_r1_3(y, x, seg, GainModel.COMPLEX)
    solved = {w.k for w in r.solved_windows}

    # --- 1. every invalid window was solved exactly ---
    assert set(invalid) <= solved, (
        f"invalid windows {sorted(set(invalid) - solved)} were never solved")
    assert r.n_windows_invalid == len(invalid)
    assert r.n_windows_invalid_solved == len(invalid)
    # --- 2. no invalid window is counted as safely pruned ---
    assert r.n_windows_valid_pruned == len(valid) - (len(solved) - len(invalid))
    assert all(w.bound_valid for w in r.solved_windows
               if w.k not in invalid)
    stop_steps = [s for s in r.prune_steps if s.action == "stop"]
    assert all(s.bound_valid for s in stop_steps), (
        "a stop decision was justified by an invalid bound")
    # --- 4. agreement with the exact full-window reference ---
    js, _ = _exact_truth(seg, y, x, GainModel.COMPLEX)
    top = max(js)
    want = min(k for k in range(L) if js[k] == top)
    assert r.k == want
    assert Fraction(r.explained_exact) == top
    # --- 5. the certification carries a complete proof ---
    assert r.status in (CERTIFIED_UNIQUE, CERTIFIED_TIED_MIN_K)
    assert r.safety_level == "certified_exact_original_input"
    assert r.n_windows_exact_solved + r.n_windows_valid_pruned == L
    assert all(w.inner_optimum_certified for w in r.solved_windows)


def test_category12_r1_2_skips_invalid_windows_that_r1_3_solves():
    """Category 12, as a regression contrast: R1.2's hole, pinned.

    On the subnormal-tail record R1.2 left 12 invalid windows unsolved while counting
    them as pruned, and two of them had true ``J* = 0.125`` -- not negligible.  R1.3's
    bound is provable in the subnormal range so those windows are valid there; the
    contrast that matters is that R1.3 never counts an unsolved window as pruned.
    """
    seg = Segmentation.from_lengths([4, 4])
    x = lfm_reference(seg.M, 8e-6, 10e6)
    y = np.zeros(24, dtype=np.complex128)
    y[0:8] = x
    y[8:24] = np.resize(x, 16) * 1e-320
    L = num_legal_windows(y.size, seg.M)

    cb12 = correlation_error_bound_r12(y, x, seg)
    inv12 = [k for k in range(L) if not cb12.window_valid(k)]
    assert inv12, "precondition: R1.2's bound must invalidate some windows here"
    r12 = certified_bnb_r1_2(y, x, seg, GainModel.COMPLEX)
    skipped12 = [k for k in inv12 if k not in {w.k for w in r12.solved_windows}]
    assert skipped12, "precondition: R1.2 must actually skip some of them"
    # and the skipped ones are not all negligible -- the unstated lemma is false
    js, _ = _exact_truth(seg, y, x, GainModel.COMPLEX)
    assert max(js[k] for k in skipped12) > Fraction(0), (
        "a skipped invalid window has a non-zero exact optimum")

    r13 = certified_bnb_r1_3(y, x, seg, GainModel.COMPLEX)
    assert r13.n_windows_exact_solved + r13.n_windows_valid_pruned == L
    cb13 = correlation_error_bound_r13(y, x, seg)
    inv13 = [k for k in range(L) if not cb13.window_valid(k)]
    assert set(inv13) <= {w.k for w in r13.solved_windows}
    top = max(js)
    assert Fraction(r13.explained_exact) == top
    assert r13.k == min(k for k in range(L) if js[k] == top)


def test_category13_valid_windows_still_prune():
    """Category 13: the fix must not disable pruning altogether.

    Solving every window would also be 'correct' but would throw away the entire point
    of B1.  On an ordinary record almost all windows must still be pruned.
    """
    seg = Segmentation.from_lengths([20] * 16)
    x = lfm_reference(seg.M, 8e-6, 10e6)
    rec = simulate_record(seg=seg, n_len=3200, x=x, gain_model=GainModel.COMPLEX,
                          snr_db=10.0, seed=_seed(GainModel.COMPLEX, 10.0))
    r = certified_bnb_r1_3(rec.y, x, seg, GainModel.COMPLEX)
    assert r.n_windows_scored == 2881
    assert r.n_windows_valid_pruned > 0.95 * 2881, (
        f"only {r.n_windows_valid_pruned} of 2881 pruned; the fix must not kill pruning")
    assert r.n_windows_exact_solved <= 4
    assert r.pruning_ratio > 0.95


def test_all_invalid_and_all_valid_extremes():
    """The two degenerate validity patterns, alongside the mixed case."""
    seg, x, y = _mixed_validity_record()
    L = num_legal_windows(y.size, seg.M)
    # all valid: an ordinary record
    rec, xx = _record(seg, GainModel.COMPLEX, 10.0)
    cb = correlation_error_bound_r13(rec.y, xx, seg)
    assert cb.all_valid()
    r = certified_bnb_r1_3(rec.y, xx, seg, GainModel.COMPLEX)
    assert r.n_windows_invalid == 0
    assert r.n_windows_invalid_solved == 0
    assert r.n_windows_exact_solved + r.n_windows_valid_pruned == r.n_windows_scored
    # all invalid: every window overlaps the overflowing region
    y2 = np.zeros(12, dtype=np.complex128)
    y2[0:8] = 3.5e154 * np.array([1, -1] * 4, dtype=np.float64)
    cb2 = correlation_error_bound_r13(y2, x, seg)
    L2 = num_legal_windows(y2.size, seg.M)
    assert not cb2.all_valid()
    r2 = certified_bnb_r1_3(y2, x, seg, GainModel.COMPLEX)
    assert r2.n_windows_invalid_solved == r2.n_windows_invalid
    assert r2.n_windows_valid_pruned == L2 - r2.n_windows_exact_solved
    assert r2.n_windows_exact_solved + r2.n_windows_valid_pruned == L2


# ======================================================================
# 14 -- modulus and sum upper bounds, strictly outward
# ======================================================================
def _sqrt_upper(q: Fraction) -> Fraction:
    """A rational UPPER bound on ``sqrt(q)`` for ``q >= 0``, with no floating point.

    ``sqrt(p/q) = sqrt(p*q)/q``; with ``m = isqrt(p*q)`` we have ``sqrt(p*q) <= m+1``,
    so ``(m+1)/q`` is a rational upper bound.  Needed because ``|c|`` is irrational in
    general while the bound under test is a float: comparing against ``|Re|+|Im|``
    instead would compare against a *looser* quantity and report a false inward bound.
    """
    if q <= 0:
        return Fraction(0)
    p, r = q.numerator, q.denominator
    m = math.isqrt(p * r)
    return Fraction(m + 1, r)


def test_category14_modulus_and_sum_upper_are_outward_and_tight():
    """Category 14: direction against exact ``Fraction`` values, plus tightness."""
    seg = Segmentation.from_lengths([3] * 4)
    rec, x = _record(seg, GainModel.COMPLEX, 6.0)
    y = rec.y
    cf = controlled_block_correlations(y, x, seg)
    cb = correlation_error_bound_r13(y, x, seg)
    mu = modulus_upper(cf, cb.error)
    su = sum_of_moduli_upper(cf, cb.error)
    L = num_legal_windows(y.size, seg.M)
    worst = 0.0
    for k in range(L):
        c_ex = exact_correlation_row(y, x, seg, k)
        true_sum = Fraction(0)
        for r in range(seg.B):
            a, b = c_ex[r]
            sq = a * a + b * b
            assert fr(mu[k, r]) ** 2 >= sq, f"k={k} r={r}: modulus bound is inward"
            if sq > 0:
                worst = max(worst, float(fr(mu[k, r]) ** 2 / sq))
            true_sum += _sqrt_upper(sq)
        assert fr(su[k]) >= true_sum, f"k={k}: sum bound is inward"
    assert worst < 1.0001, f"the modulus bound is unexpectedly loose: {worst}"


def test_category14b_upper_envelope_square_and_division_are_outward():
    """Category 14: the square and the division each get their own outward step."""
    seg = Segmentation.from_lengths([3] * 4)
    rec, x = _record(seg, GainModel.COMPLEX, 6.0)
    y = rec.y
    cf = controlled_block_correlations(y, x, seg)
    cb = correlation_error_bound_r13(y, x, seg)
    e_x = exact_e_x(x)
    up = upper_envelope(cf, cb.error, float_down(e_x))
    js, _ = _exact_truth(seg, y, x, GainModel.COMPLEX)
    for k in range(len(js)):
        assert float(js[k]) <= up[k], f"k={k}: U_upper below the exact J*"
    with pytest.raises(ValueError):
        upper_envelope(cf, cb.error, 0.0)
    with pytest.raises(ValueError):
        upper_envelope(cf, cb.error, -1.0)


def test_gamma_is_never_below_its_exact_value():
    """Section 5.3: R1.2's float gamma was below exact for 7 of 12 sampled n."""
    from research.joint_w_m_optimization.stage3b_r1_2.correlation_bounds import gamma as g12
    ns = [1, 2, 3, 5, 19, 21, 63, 319, 321, 639, 2881, 3201]
    below_r12 = [n for n in ns if fr(g12(n)) < gamma_exact(n)]
    assert below_r12, ("precondition: R1.2's float gamma must actually round down for "
                       "some n, otherwise this regression test proves nothing")
    for n in ns:
        assert fr(gamma_up(n)) >= gamma_exact(n), f"gamma_up({n}) is below exact"
    assert gamma_up(0) == 0.0


# ======================================================================
# 15, 16 -- norm interval under squared underflow, and the residual interval
# ======================================================================
@pytest.mark.parametrize("scale", [1.0, 1e-160, 1e-200, 1e150])
def test_category15_norm2_interval_brackets_exact_under_squared_underflow(scale):
    """Category 15: the norm interval must hold where R1.2's relative model failed."""
    rng = np.random.default_rng(20261330)
    y = (rng.standard_normal(40) + 1j * rng.standard_normal(40)) * scale
    lo, hi = norm2_interval(y)
    exact = sum((fr(v.real) ** 2 + fr(v.imag) ** 2 for v in y), Fraction(0))
    assert fr(lo) <= exact <= fr(hi), (
        f"scale={scale}: [{lo}, {hi}] does not bracket {float(exact)}")
    assert lo >= 0.0


def test_category15b_norm2_overflow_reports_unbounded_not_a_fake_finite():
    """Category 15: an unrepresentable norm must not be reported as a finite bound."""
    y = np.array([1e308, -1e308, 1.0, 0.0], dtype=np.complex128)
    lo, hi = norm2_interval(y)
    assert math.isinf(hi), "the upper end must be +inf, not a finite understatement"
    exact = sum((fr(v.real) ** 2 + fr(v.imag) ** 2 for v in y), Fraction(0))
    assert fr(lo) <= exact
    # and the search must still certify: the norm is a reported quantity, not a decision
    seg = Segmentation.from_lengths([2])
    x = np.ones(2, dtype=np.complex128)
    r = certified_bnb_r1_3(y, x, seg, GainModel.POSITIVE_REAL)
    assert r.status in (CERTIFIED_UNIQUE, CERTIFIED_TIED_MIN_K)
    assert math.isinf(r.residual_hi)


def test_category16_residual_interval_carries_every_contribution():
    """Category 16: residual and profile likelihood intervals, including float(J*)-J*."""
    seg = Segmentation.from_lengths([3] * 4)
    rec, x = _record(seg, GainModel.COMPLEX, 10.0)
    r = certified_bnb_r1_3(rec.y, x, seg, GainModel.COMPLEX)
    exact_norm = sum((fr(v.real) ** 2 + fr(v.imag) ** 2 for v in rec.y), Fraction(0))
    j = Fraction(r.explained_exact)
    exact_res = exact_norm - j
    assert fr(r.residual_lo) <= exact_res <= fr(r.residual_hi)
    assert fr(r.profile_likelihood_lo) <= -exact_res <= fr(r.profile_likelihood_hi)
    assert fr(r.y_norm2_lo) <= exact_norm <= fr(r.y_norm2_hi)
    # the contribution R1.2 omitted must be present and correct
    assert r.explained_abs_err == float(abs(fr(r.explained) - j))
    assert r.explained_abs_err > 0.0, (
        "float(J*) must actually differ from J* here, or the test proves nothing")
    # and the interval must be wider than the norm error alone
    assert (r.residual_hi - r.residual_lo) >= 2 * r.explained_abs_err


# ======================================================================
# 17 -- exact gain fields really hold Fractions
# ======================================================================
@pytest.mark.parametrize("gm", GAIN_MODELS, ids=lambda g: g.value)
def test_category17_gain_exact_fields_are_fractions(gm):
    """Category 17: ``gain_exact`` must not be a rounded Python complex."""
    seg = Segmentation.from_lengths([3] * 4)
    rec, x = _record(seg, gm, 10.0)
    r = certified_bnb_r1_3(rec.y, x, seg, gm)
    w = r.solved_windows[0]
    for name in ("gain_exact_re", "gain_exact_im",
                 "gain_gauged_exact_re", "gain_gauged_exact_im"):
        assert isinstance(getattr(w, name), Fraction), f"{name} is not a Fraction"
    # they must reproduce the exact objective: |g|^2 E_x == J*
    e_x = exact_e_x(x)
    if gm is GainModel.COMPLEX:
        lhs = (w.gain_exact_re ** 2 + w.gain_exact_im ** 2) * e_x
    else:
        lhs = w.gain_exact_re ** 2 * e_x
        assert w.gain_exact_im == 0
        assert w.gain_gauged_exact_re == w.gain_exact_re, "no gauge rotation allowed"
        assert w.gain_gauged_exact_im == 0
    assert lhs == w.j_star_exact
    # the display field is the correctly rounded image, not the exact value
    assert w.gain == complex(float(w.gain_exact_re), float(w.gain_exact_im))


# ======================================================================
# 18 -- FTZ/DAZ and gradual underflow environment
# ======================================================================
def test_category18_underflow_environment_is_probed_not_assumed():
    """Category 18: the environment check runs and its measurements are reported."""
    env = check_underflow_environment()
    assert env["gradual_underflow_ok"] is True
    assert env["smallest_subnormal_is_2^-1074"] is True
    assert env["step_equals_eta"] is True
    assert env["underflow_product_is_zero"] is True
    assert env["next_up_from_zero_exceeds_exact"] is True
    assert env["subnormal_add_not_flushed"] is True
    assert ETA == 2.0 ** -1074
    # the search records the probe result, so a reader can see it was checked
    seg = Segmentation.from_lengths([3] * 4)
    rec, x = _record(seg, GainModel.COMPLEX, 10.0)
    r = certified_bnb_r1_3(rec.y, x, seg, GainModel.COMPLEX)
    assert r.environment["gradual_underflow_ok"] is True


def test_category18b_float_of_fraction_is_correctly_rounded_here():
    """``float_down``/``float_up`` are only valid if this holds on this interpreter."""
    rep = verify_float_of_fraction_is_correctly_rounded(1200)
    assert rep["correctly_rounded"], rep
    assert rep["n_not_nearest"] == 0


def test_directed_rounding_brackets_and_is_tight():
    for q in (Fraction(1, 3), Fraction(10 ** 20, 3), Fraction(1, 2 ** 60), Fraction(0),
              Fraction(-7, 2), Fraction(1, 2 ** 1000), Fraction(2) ** 50 + Fraction(1, 7)):
        lo, hi = float_down(q), float_up(q)
        nearest = float(q)
        assert Fraction(lo) <= q <= Fraction(hi)
        assert lo in (nearest, np.nextafter(nearest, -np.inf))
        assert hi in (nearest, np.nextafter(nearest, np.inf))
    with pytest.raises(UnderflowEnvironmentError):
        float_down(Fraction(10) ** 400)
    with pytest.raises(UnderflowEnvironmentError):
        float_up(-Fraction(10) ** 400)


def test_outward_ops_refuse_signed_and_nan_inputs():
    with pytest.raises(UnderflowEnvironmentError):
        add_up_nonneg(np.array([1.0]), np.array([-1.0]))
    with pytest.raises(UnderflowEnvironmentError):
        mul_up_nonneg(np.array([np.nan]), np.array([1.0]))
    with pytest.raises(UnderflowEnvironmentError):
        sum_up_nonneg(np.empty((0, 3)))


# ======================================================================
# 19 -- repeated events, zero components, mathematical ties (regression)
# ======================================================================
def test_category19_repeated_events_and_zero_components():
    """Category 19: the R1.2 sweep regressions must still hold through R1.3."""
    c = [(Fraction(3), Fraction(1))] * 6
    j, syms, n_local, cands = exact_complex_window_optimum_sweep(c, Fraction(2),
                                                                keep_candidates=True)
    from research.joint_w_m_optimization.stage3b_r1_2.exact_phase_sweep import event_points
    assert len(event_points(c)) == 1, "six identical blocks give one event"
    assert j == exact_objective(syms, c, Fraction(2), GainModel.COMPLEX)
    assert any(cd.kind == "t0" for cd in cands)

    cz = [(Fraction(5), Fraction(0)), (Fraction(0), Fraction(0)),
          (Fraction(0), Fraction(0)), (Fraction(2), Fraction(3))]
    jz, sz, nz, _ = exact_complex_window_optimum_sweep(cz, Fraction(1))
    assert nz % 16 == 0, "two zero blocks leave 4^2 coordinate choices"
    assert all(qpsk_index_of_exact(z) is not None for z in sz)

    ca = [(Fraction(0), Fraction(0))] * 3
    ja, sa, na, _ = exact_complex_window_optimum_sweep(ca, Fraction(7))
    assert ja == 0 and na == 4 ** 3


@pytest.mark.parametrize("gm", GAIN_MODELS, ids=lambda g: g.value)
def test_category19b_mathematical_tie_with_different_bounds(gm):
    """Category 19: exact tie, unequal ``U_1``, smallest ``k`` returned."""
    tr = build_tie_record(gm)
    v = verify_tie_record(tr)
    assert v["intended_pair_both_tied"]
    assert v["u1_differs"]
    assert v["larger_k_has_larger_u1"]
    r = certified_bnb_r1_3(tr.y, tr.x, tr.seg, gm)
    assert r.status == CERTIFIED_TIED_MIN_K
    assert r.k == v["smallest_tied_k"] == min(r.tied_ks)
    assert set(r.tied_ks) == set(v["tied_ks"])
    assert Fraction(r.explained_exact) == tr.j_star_exact
    assert set(r.tied_ks) <= {w.k for w in r.solved_windows}


def test_category19c_objectives_float64_cannot_separate():
    """Category 19: ``J*`` differing by ``2^-60`` -- float64 sees a tie, exact does not."""
    seg = Segmentation.from_lengths([1])
    x = np.ones(1, dtype=np.complex128)
    y = np.zeros(6, dtype=np.complex128)
    y[1] = 1.0
    y[2] = complex(1.0, 2.0 ** -30)
    e_x = exact_e_x(x)
    j1 = exact_objective(np.array([1 + 0j]), exact_correlation_row(y, x, seg, 1),
                         e_x, GainModel.COMPLEX)
    j2 = exact_objective(np.array([1 + 0j]), exact_correlation_row(y, x, seg, 2),
                         e_x, GainModel.COMPLEX)
    assert j2 - j1 == Fraction(1, 2 ** 60)
    assert float(j1) == float(j2)
    r = certified_bnb_r1_3(y, x, seg, GainModel.COMPLEX)
    assert r.k == 2
    assert r.status == CERTIFIED_UNIQUE
    assert Fraction(r.explained_exact) == j2


# ======================================================================
# 20 -- both gain models, full regression against the exact oracle
# ======================================================================
@pytest.mark.parametrize("lengths", [[2, 3, 2], [3] * 4, [1] * 6, [2, 2, 3, 1], [5, 1, 4, 2]])
@pytest.mark.parametrize("gm", GAIN_MODELS, ids=lambda g: g.value)
@pytest.mark.parametrize("snr", [-4.0, 0.0, 12.0])
def test_category20_full_regression_against_exact_oracle(lengths, gm, snr):
    """Category 20 + section 9.1: every window enumerated exactly, both gain models.

    Non-uniform and short-tail segmentations are included so ``B=16, q=20`` is never
    treated as a physical prior.
    """
    seg = Segmentation.from_lengths(lengths)
    rec, x = _record(seg, gm, snr)
    ref = exact_ml_scan(rec.y, x, seg, gm)
    r = certified_bnb_r1_3(rec.y, x, seg, gm)
    assert r.k == ref.k
    js, _ = _exact_truth(seg, rec.y, x, gm)
    top = max(js)
    tied = tuple(k for k in range(len(js)) if js[k] == top)
    assert r.k == min(tied)
    assert Fraction(r.explained_exact) == top
    assert set(r.tied_ks) == set(tied)
    assert r.status in (CERTIFIED_UNIQUE, CERTIFIED_TIED_MIN_K)
    assert r.n_windows_exact_solved + r.n_windows_valid_pruned == r.n_windows_scored
    assert all(w.inner_optimum_certified for w in r.solved_windows)
    # every pruned window really is worse, exactly
    solved = {w.k for w in r.solved_windows}
    for k in range(len(js)):
        if k not in solved:
            assert js[k] < top


def test_unresolved_is_reachable_only_by_explicit_request():
    """The ``UNRESOLVED`` branch must be exercised, not left to rot."""
    seg = Segmentation.from_lengths([20] * 16)
    x = lfm_reference(seg.M, 8e-6, 10e6)
    rec = simulate_record(seg=seg, n_len=3200, x=x, gain_model=GainModel.COMPLEX,
                          snr_db=0.0, seed=_seed(GainModel.COMPLEX, 0.0))
    r = certified_bnb_r1_3(rec.y, x, seg, GainModel.COMPLEX, allow_exact_sweep=False)
    assert r.status == UNRESOLVED
    assert r.safety_level == "not_certified"
    assert r.n_inner_uncertified >= 1
    assert "allow_exact_sweep=False" in r.status_reason
    assert r.k == exact_ml_scan(rec.y, x, seg, GainModel.COMPLEX).k


def test_timing_decomposition_is_complete_by_construction():
    seg = Segmentation.from_lengths([3] * 4)
    for gm in GAIN_MODELS:
        rec, x = _record(seg, gm, 4.0)
        r = certified_bnb_r1_3(rec.y, x, seg, gm)
        t = r.timings_s
        parts = sum(v for k, v in t.items() if k != "total_s")
        assert abs(parts - t["total_s"]) < 1e-12
        assert t["other_s"] < max(0.10 * t["total_s"], 2e-3)
        for key in ("environment_s", "norm2_s", "exact_e_x_s", "correlation_s",
                    "bound_s", "sort_s", "exact_solve_s", "exact_lift_s", "certify_s"):
            assert key in t and t[key] >= 0.0


def test_n_tied_semantics_are_separated():
    """Defect H: the two counts must not be conflated, and must be named honestly."""
    seg = Segmentation.from_lengths([20] * 16)
    x = lfm_reference(seg.M, 8e-6, 10e6)
    rec = simulate_record(seg=seg, n_len=3200, x=x, gain_model=GainModel.COMPLEX,
                          snr_db=10.0, seed=_seed(GainModel.COMPLEX, 10.0))
    r = certified_bnb_r1_3(rec.y, x, seg, GainModel.COMPLEX)
    w = r.solved_windows[0]
    assert w.inner_method == "exact_rational_phase_sweep"
    # the sweep reports a LOCAL multiplicity and must NOT claim a global count
    assert w.n_optimal_sequences is None
    assert w.n_tied_at_selected_parameter is not None
    # enumeration reports a GLOBAL count and no parameter
    seg2 = Segmentation.from_lengths([2, 3, 2])
    rec2, x2 = _record(seg2, GainModel.COMPLEX, 10.0)
    r2 = certified_bnb_r1_3(rec2.y, x2, seg2, GainModel.COMPLEX)
    w2 = r2.solved_windows[0]
    assert w2.inner_method == "enumerated_4^B"
    assert w2.n_optimal_sequences is not None
    assert w2.n_tied_at_selected_parameter is None


def test_no_tautologies_and_no_hash_seeds_in_this_file():
    """Structural guards, checked by AST so they cannot match their own docstring."""
    tree = ast.parse(inspect.getsource(sys.modules[__name__]))
    hashes = [n.lineno for n in ast.walk(tree)
              if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)
              and n.func.id == "hash"]
    assert not hashes, f"hash()-derived seed at lines {hashes}"

    def taut(node):
        if isinstance(node, ast.Constant) and node.value is True:
            return True
        if isinstance(node, ast.BoolOp):
            return any(isinstance(v, ast.Constant) and v.value is True
                       for v in node.values)
        return False

    bad = [n.lineno for n in ast.walk(tree) if isinstance(n, ast.Assert) and taut(n.test)]
    assert not bad, f"tautological assertion at lines {bad}"
    dead = [n.lineno for n in ast.walk(tree)
            if isinstance(n, ast.IfExp) and isinstance(n.test, ast.Constant)
            and n.test.value is False]
    assert not dead, f"dead `if False else` at lines {dead}"
    assert all(isinstance(v, int) for v in SEEDS.values())
    assert len(set(SEEDS.values())) == len(SEEDS)
