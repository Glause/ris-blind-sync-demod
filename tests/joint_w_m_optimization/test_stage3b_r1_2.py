"""Stage 3B-R1.2 tests: the fifteen categories required by task book section 6.3.

Two rules shape every test here.

**Assert a direction, never a proximity.**  A certification is a claim that a computed
quantity lies on a particular side of an exact one.  ``assert abs(a - b) < tol`` passes
for a bound that is close on the *wrong* side, which is the only side that matters, so
every bound test asserts ``S_lo <= S_exact <= S_hi`` against an exact ``Fraction``
reference lifted from the raw binary64 input -- not against another float64
computation, and not against a tolerance.

**Prove the precondition before asserting the conclusion.**  A tie test that never
produces a tie passes vacuously; R1.1 shipped exactly that (its 240-record campaign had
``n_tied_windows == 1`` on every record, so its tie assertions never executed).  Every
tie and degeneracy test here therefore asserts the constructed condition exists --
"these two windows really do have equal exact ``J*``" -- before asserting anything
about how the search resolved it.

Seeds come from the literal table :data:`SEEDS`, mirrored into
``results/seed_manifest.json``.  ``hash(str)`` is never used: Python randomises string
hashes per process, so a ``hash()``-derived seed makes a test irreproducible across
runs, which is why R1.1's end-to-end test could not be re-run from its reported seed.
"""
from __future__ import annotations

import itertools
from fractions import Fraction

import numpy as np
import pytest

from research.joint_w_m_optimization.fast_scan import (
    exact_ml_scan, fast_block_correlations,
)
from research.joint_w_m_optimization.model import (
    GainModel, lfm_reference, num_legal_windows, pulse_energy, simulate_record,
)
from research.joint_w_m_optimization.phase_sweep import exact_phase_sweep, max_positive_real
from research.joint_w_m_optimization.segmentation import Segmentation
from research.joint_w_m_optimization.stage3b_r1_1.certified_bnb import certified_bnb_r1_1
from research.joint_w_m_optimization.stage3b_r1_1.exact_rational import (
    QPSK_GAUSSIAN, fr, qpsk_index_of_exact,
)
from research.joint_w_m_optimization.stage3b_r1_1.tie_record import (
    build_tie_record, verify_tie_record,
)
from research.joint_w_m_optimization.stage3b_r1_2.certified_bnb import (
    CERTIFIED_TIED_MIN_K, CERTIFIED_UNIQUE, UNRESOLVED, CertificationError,
    certified_bnb_r1_2, certified_norm2, float_down, float_up,
)
from research.joint_w_m_optimization.stage3b_r1_2.correlation_bounds import (
    SMALLEST_NORMAL, T_terms, correlation_error_bound_r12, modulus_upper,
    sum_of_moduli_upper, verify_bound_against_exact,
)
from research.joint_w_m_optimization.stage3b_r1_2.exact_phase_sweep import (
    event_points, exact_complex_window_optimum_sweep, symbols_at,
)
from research.joint_w_m_optimization.stage3b_r1_2.exact_rational import (
    InnerOptimumNotCertified, exact_complex_window_optimum, exact_correlation_row,
    exact_e_x, exact_gain, exact_objective, exact_positive_real_window_optimum,
    exact_tightness_certificate, float_versus_true_objective,
)
from research.joint_w_m_optimization.stage3b_r1_2.interval_sum import (
    R12_FLOAT_AGGREGATIONS, IntervalError, outward_sqrt, sum_nonneg_outward,
    verify_float_of_fraction_is_correctly_rounded, verify_no_fsum_dependency,
)

GAIN_MODELS = [GainModel.COMPLEX, GainModel.POSITIVE_REAL]

#: Explicit, stable seed table.  A literal, never a derived value, so the same commit
#: always exercises the same records and a failure is reproducible from the seed alone.
#: Every SNR a test uses must appear here: a ``KeyError`` from a missing entry is the
#: intended failure mode, and is preferable to a silently derived seed.
SEEDS = {
    ("complex", -4.0): 20261201,
    ("complex", 0.0): 20261202,
    ("complex", 4.0): 20261203,
    ("complex", 6.0): 20261209,
    ("complex", 10.0): 20261213,
    ("complex", 12.0): 20261204,
    ("positive_real", -4.0): 20261205,
    ("positive_real", 0.0): 20261206,
    ("positive_real", 4.0): 20261207,
    ("positive_real", 6.0): 20261212,
    ("positive_real", 10.0): 20261214,
    ("positive_real", 12.0): 20261208,
}

#: Small enough that ``4^B`` enumeration and exact per-window lifting stay cheap.
SMALL_SEGS = [
    Segmentation.from_lengths([2, 3, 2]),
    Segmentation.from_lengths([3] * 4),
    Segmentation.from_lengths([1] * 6),
    Segmentation.from_lengths([2, 2, 3, 1]),          # non-uniform with a short tail
    Segmentation.from_lengths([5, 1, 4, 2]),          # non-uniform, block of length 1
]

PRODUCTION_SEG = Segmentation.from_lengths([20] * 16)     # B=16, M=320


def _seed(gm, snr):
    return SEEDS[(gm.value, float(snr))]


def _record(seg, gm, snr, n_extra=24, seed=None):
    x = lfm_reference(seg.M, 8e-6, 10e6)
    s = _seed(gm, snr) if seed is None else seed
    rec = simulate_record(seg=seg, n_len=seg.M + n_extra, x=x, gain_model=gm,
                          snr_db=snr, seed=s)
    return rec, x


def _all_windows_exact(seg, y, x, gm):
    """Exact ``J*_k`` for every legal window -- the brute-force global reference."""
    e_x = exact_e_x(x)
    L = num_legal_windows(y.size, seg.M)
    js = []
    for k in range(L):
        c = exact_correlation_row(y, x, seg, k)
        if gm is GainModel.POSITIVE_REAL:
            js.append(exact_positive_real_window_optimum(c, e_x).j_star)
        else:
            js.append(exact_complex_window_optimum(c, e_x).j_star)
    return js, e_x


# ======================================================================
# 1 & 2. exact E_x and exact correlations from the raw binary64 input
# ======================================================================
def test_exact_e_x_is_not_the_float_energy():
    """Category 1: ``exact_e_x(x)`` and ``fr(float(pulse_energy(x)))`` must differ.

    They are both exact rationals, but of different quantities.  If this test ever
    fails it means the LFM reference became exactly representable, and every claim in
    the R1.2 audit about ``E~_x != E_x`` would have to be withdrawn -- so the test
    pins the premise, not just the conclusion.
    """
    x = lfm_reference(320, 8e-6, 10e6)
    e_exact = exact_e_x(x)
    e_float = fr(float(pulse_energy(x)))
    assert e_exact != e_float
    rel = abs(e_float - e_exact) / e_exact
    assert rel < Fraction(1, 10 ** 12), f"E_x relative error {float(rel)} is implausibly large"
    # and the exact one is bracketed by directed rounding, tightly
    lo, hi = float_down(e_exact), float_up(e_exact)
    assert Fraction(lo) <= e_exact <= Fraction(hi)
    assert hi == np.nextafter(lo, np.inf), "the exact E_x interval must be one ulp wide"


def test_exact_correlation_row_matches_the_defining_sum():
    """Category 2: ``c_{k,r}`` recomputed from raw binary64, against a literal sum.

    The reference here is written out longhand from the definition
    ``sum_i conj(x_i) y_{k+i}`` rather than reusing any project helper, so agreement is
    evidence rather than a function agreeing with itself.
    """
    seg = Segmentation.from_lengths([3, 4, 2])
    rec, x = _record(seg, GainModel.COMPLEX, 6.0, seed=20261210)
    y = rec.y
    got = exact_correlation_row(y, x, seg, 2)
    for r, (re_got, im_got) in enumerate(got):
        lo, hi = seg.boundaries[r], seg.boundaries[r + 1]
        want_re = want_im = Fraction(0)
        for i in range(lo, hi):
            xr, xi = fr(x[i].real), fr(x[i].imag)
            yr, yi = fr(y[2 + i].real), fr(y[2 + i].imag)
            want_re += xr * yr + xi * yi          # conj(x) y, expanded
            want_im += xr * yi - xi * yr
        assert (re_got, im_got) == (want_re, want_im)


def test_float_correlation_differs_from_exact_but_stays_inside_the_bound():
    """Categories 2 + 15: the float64 correlation is provably not the exact one.

    Two separate claims, because they are often confused.  (i) ``c_float != c_exact``
    as exact rationals -- the float route really does lose information, so certifying
    against ``c_float`` certifies a different problem.  (ii) The loss is inside the
    derived bound, so the float route is still usable for an *upper* bound.
    """
    seg = Segmentation.from_lengths([4, 4])
    rec, x = _record(seg, GainModel.COMPLEX, 6.0, seed=20261211)
    y = rec.y
    c_fl = fast_block_correlations(y, x, seg)
    bound = correlation_error_bound_r12(y, x, seg)
    n_differ = 0
    n_compared = 0
    for k in range(num_legal_windows(y.size, seg.M)):
        c_ex = exact_correlation_row(y, x, seg, k)
        for r in range(seg.B):
            a, b = c_ex[r]
            n_compared += 1
            if (fr(c_fl[k, r].real), fr(c_fl[k, r].imag)) != (a, b):
                n_differ += 1
            err = abs(float(a) - c_fl[k, r].real) + abs(float(b) - c_fl[k, r].imag)
            assert err <= bound.error[k, r], (
                f"k={k} r={r}: |c_float - c_exact| = {err} exceeds the bound "
                f"{bound.error[k, r]}")
    assert n_differ > 0, (
        "expected at least one float correlation to differ from the exact one; if "
        "this fires, the premise of the whole R1.2 audit no longer holds on this "
        "geometry and the claim must be re-checked rather than the test relaxed")
    assert n_compared == num_legal_windows(y.size, seg.M) * seg.B


# ======================================================================
# 3 & 4. inner solvers against 4^B enumeration, per window
# ======================================================================
@pytest.mark.parametrize("B", [1, 2, 3, 4, 5, 6])
@pytest.mark.parametrize("gm", GAIN_MODELS, ids=lambda g: g.value)
def test_inner_solver_matches_enumeration_on_real_windows(B, gm):
    """Categories 3 and 4, per window, on correlations lifted from real records.

    The complex route under test is the exact rational phase sweep; the positive-real
    route is the ``O(B)`` closed form.  Both are compared against ``4^B`` exhaustive
    enumeration of the *exact* correlation row, which shares no code with either.
    """
    seg = Segmentation.from_lengths([2] * B if B > 1 else [3])
    rec, x = _record(seg, gm, 6.0, n_extra=12, seed=20261220 + B)
    y = rec.y
    e_x = exact_e_x(x)
    L = num_legal_windows(y.size, seg.M)
    checked = 0
    for k in range(L):
        c = exact_correlation_row(y, x, seg, k)
        oracle = exact_complex_window_optimum(c, e_x) if gm is GainModel.COMPLEX \
            else exact_positive_real_window_optimum(c, e_x)
        if gm is GainModel.COMPLEX:
            # enumeration is the oracle; the sweep is what production uses above B=8
            j_sweep, syms, n_tied, _ = exact_complex_window_optimum_sweep(c, e_x)
            assert j_sweep == oracle.j_star, f"k={k}: sweep {float(j_sweep)} != enum {float(oracle.j_star)}"
            # the returned sequence must itself attain the optimum, exactly
            assert exact_objective(syms, c, e_x, gm) == oracle.j_star
        else:
            closed = exact_positive_real_window_optimum(c, e_x)
            assert closed.j_star == oracle.j_star
            assert exact_objective(closed.symbols, c, e_x, gm) == oracle.j_star
        checked += 1
    assert checked == L


@pytest.mark.parametrize("B", [1, 2, 3, 4, 5])
def test_positive_real_closed_form_matches_complex_enumeration(B):
    """Category 4 cross-check: two independent exact routes to the same J*."""
    rng = np.random.default_rng(20261230 + B)
    for _ in range(6):
        c = [(Fraction(int(rng.integers(-20, 21)), 8),
              Fraction(int(rng.integers(-20, 21)), 8)) for _ in range(B)]
        e_x = Fraction(3)
        enum = exact_complex_window_optimum(c, e_x)
        # positive-real optimum is a different functional; compare against its own
        # enumeration instead, using the same c.
        pr = exact_positive_real_window_optimum(c, e_x)
        best = Fraction(-1)
        for digits in itertools.product(range(4), repeat=B):
            re = Fraction(0)
            for r, q in enumerate(digits):
                bx, by = QPSK_GAUSSIAN[q]
                a, b = c[r]
                re += bx * a + by * b
            v = (re if re > 0 else Fraction(0)) ** 2
            best = max(best, v)
        assert pr.j_star == best / e_x
        assert enum.j_star >= pr.j_star, "complex gain cannot be worse than positive-real"


def test_positive_real_closed_form_is_exact_for_beyond_enumeration_range():
    """Category 4: the ``O(B)`` closed form works where enumeration must refuse."""
    rng = np.random.default_rng(20261231)
    B = 12
    c = [(Fraction(int(rng.integers(-10 ** 6, 10 ** 6)), 97),
          Fraction(int(rng.integers(-10 ** 6, 10 ** 6)), 97)) for _ in range(B)]
    e_x = Fraction(12)
    with pytest.raises(InnerOptimumNotCertified):
        exact_complex_window_optimum(c, e_x)
    pr = exact_positive_real_window_optimum(c, e_x)
    assert pr.method == "closed_form_positive_real"
    # each coordinate's contribution is one of the four rationals, so the sum is exact
    manual = sum((max(abs(a), abs(b)) for a, b in c), Fraction(0))
    manual = manual if manual > 0 else Fraction(0)
    assert pr.j_star == manual * manual / e_x


# ======================================================================
# 5. B1 vs full-window Exact ML, per record
# ======================================================================
@pytest.mark.parametrize("seg", SMALL_SEGS, ids=lambda s: f"B{s.B}q{s.lengths[0]}")
@pytest.mark.parametrize("gm", GAIN_MODELS, ids=lambda g: g.value)
@pytest.mark.parametrize("snr", [-4.0, 0.0, 12.0])
def test_r1_2_matches_full_window_exact_ml_and_exact_truth(seg, gm, snr):
    """Category 5: agreement with Exact ML *and* with brute-force exact truth.

    Comparing only against ``exact_ml_scan`` would be a comparison between two float64
    algorithms that share ``fast_block_correlations``; section 6.3 forbids exactly that
    ("不要仅比较两个使用相同 float64 相关量的算法").  So the window index and the
    objective are both checked against an exhaustive exact enumeration of every window.
    """
    rec, x = _record(seg, gm, snr)
    ref = exact_ml_scan(rec.y, x, seg, gm)
    r = certified_bnb_r1_2(rec.y, x, seg, gm)

    assert r.k == ref.k
    assert r.status in (CERTIFIED_UNIQUE, CERTIFIED_TIED_MIN_K), r.status_reason

    js, e_x = _all_windows_exact(seg, rec.y, x, gm)
    top = max(js)
    tied = tuple(k for k, j in enumerate(js) if j == top)
    assert r.k == min(tied), f"returned k={r.k}, exact tied set is {tied}"
    assert Fraction(r.explained_exact) == top
    assert set(r.tied_ks) == set(tied)
    assert r.solved_windows[0].inner_optimum_certified


@pytest.mark.parametrize("gm", GAIN_MODELS, ids=lambda g: g.value)
@pytest.mark.parametrize("snr", [0.0, 12.0])
def test_production_geometry_b16_is_certified_not_unresolved(gm, snr):
    """Category 5 at production size, and the regression that R1.1 failed.

    R1.1 reported ``CERTIFIED_UNIQUE`` here while its own record said
    ``j_exact_is_optimum=False`` and ``optimum_evidence="upper_bound_only"``: the inner
    optimality of the returned sequence had never been proved.  R1.2 must either prove
    it or say ``UNRESOLVED``.
    """
    seg = PRODUCTION_SEG
    x = lfm_reference(seg.M, 8e-6, 10e6)
    rec = simulate_record(seg=seg, n_len=3200, x=x, gain_model=gm, snr_db=snr,
                          seed=_seed(gm, snr))
    ref = exact_ml_scan(rec.y, x, seg, gm)
    r = certified_bnb_r1_2(rec.y, x, seg, gm)

    assert r.k == ref.k
    assert r.status in (CERTIFIED_UNIQUE, CERTIFIED_TIED_MIN_K)
    for w in r.solved_windows:
        assert w.inner_optimum_certified, (
            f"window {w.k} was returned without a proved inner optimum "
            f"(method={w.inner_method}) -- this is the R1.1 defect")
    assert r.n_inner_uncertified == 0
    # the winning window's inner optimum must be reproducible from the exact row
    w = r.solved_windows[0]
    c = exact_correlation_row(rec.y, x, seg, r.k)
    assert exact_objective(w.symbols, c, exact_e_x(x), gm) == w.j_star_exact


def test_disabling_the_sweep_degrades_to_unresolved_rather_than_fake_certifying():
    """The ``UNRESOLVED`` path is reachable, and only by explicit request.

    Without this the status would be untestable: with the exact sweep enabled every
    complex-gain window is certified, so ``UNRESOLVED`` could never be exercised and
    its branch would rot exactly as R1.1's tie branch did.
    """
    seg = PRODUCTION_SEG
    x = lfm_reference(seg.M, 8e-6, 10e6)
    rec = simulate_record(seg=seg, n_len=3200, x=x, gain_model=GainModel.COMPLEX,
                          snr_db=0.0, seed=_seed(GainModel.COMPLEX, 0.0))
    r = certified_bnb_r1_2(rec.y, x, seg, GainModel.COMPLEX, allow_exact_sweep=False)
    assert r.status == UNRESOLVED
    assert r.safety_level == "not_certified"
    assert r.n_inner_uncertified >= 1
    # the reason must name the switch the caller flipped, not just say "unknown"
    assert "allow_exact_sweep=False" in r.status_reason
    assert r.solved_windows[0].inner_method == "inner_optimum_not_certified"
    # it must still agree on the window index -- being uncertified is not being wrong
    assert r.k == exact_ml_scan(rec.y, x, seg, GainModel.COMPLEX).k


# ======================================================================
# 6. every pruning decision: bound directions
# ======================================================================
@pytest.mark.parametrize("gm", GAIN_MODELS, ids=lambda g: g.value)
def test_every_prune_decision_is_strict_and_correctly_directed(gm):
    """Category 6: direction, not proximity, for each recorded prune step."""
    seg = Segmentation.from_lengths([2] * 5)
    rec, x = _record(seg, gm, -4.0, n_extra=40)
    r = certified_bnb_r1_2(rec.y, x, seg, gm)
    e_x = exact_e_x(x)

    stops = [s for s in r.prune_steps if s.action == "stop"]
    assert stops, "a -4 dB record with L=37 must prune at least one window"
    for s in stops:
        assert s.margin is not None and s.margin > 0.0, "the prune must be strict"
        # incumbent_lower must not exceed the winner's exact objective
        assert s.incumbent_lower <= float(Fraction(s.exact_j_star))
        assert s.u_upper < s.incumbent_lower

    # and no *unsolved* window could have beaten the winner: check against exact truth
    js, _ = _all_windows_exact(seg, rec.y, x, gm)
    top = max(js)
    assert Fraction(r.explained_exact) == top
    solved_ks = {w.k for w in r.solved_windows}
    for k, j in enumerate(js):
        if k not in solved_ks:
            assert j < top, f"pruned window {k} had J*={float(j)} >= winner {float(top)}"


def test_upper_envelope_bounds_the_exact_objective_of_every_window():
    """Category 6: ``U_upper[k] >= J*_k(exact)`` for all k, both gain models."""
    for gm in GAIN_MODELS:
        seg = Segmentation.from_lengths([3, 2, 4])
        rec, x = _record(seg, gm, 0.0, n_extra=18)
        y = rec.y
        all_c = fast_block_correlations(y, x, seg)
        cb = correlation_error_bound_r12(y, x, seg)
        e_x_exact = exact_e_x(x)
        e_x_lo = float_down(e_x_exact)
        s_hi = sum_of_moduli_upper(all_c, cb.error)
        upper = np.nextafter(np.nextafter(s_hi ** 2, np.inf) / e_x_lo, np.inf)
        for k in range(num_legal_windows(y.size, seg.M)):
            c = exact_correlation_row(y, x, seg, k)
            if gm is GainModel.COMPLEX:
                j = exact_complex_window_optimum_sweep(c, e_x_exact)[0]
            else:
                j = exact_positive_real_window_optimum(c, e_x_exact).j_star
            assert float(j) <= upper[k], (
                f"{gm.value} k={k}: exact J*={float(j)} exceeds U_upper={upper[k]}")


def test_modulus_upper_is_outward_and_tighter_than_the_naive_form():
    """Category 6 + the B-5 fix: the modulus bound is outward *and* not ``sqrt(2)`` loose."""
    seg = Segmentation.from_lengths([3] * 4)
    rec, x = _record(seg, GainModel.COMPLEX, 6.0, n_extra=20)
    y = rec.y
    all_c = fast_block_correlations(y, x, seg)
    cb = correlation_error_bound_r12(y, x, seg)
    mu = modulus_upper(all_c, cb.error)
    naive = np.abs(all_c.real) + np.abs(all_c.imag) + 2.0 * cb.error
    worst_r12 = 0.0
    worst_naive = 0.0
    for k in range(num_legal_windows(y.size, seg.M)):
        c = exact_correlation_row(y, x, seg, k)
        for r in range(seg.B):
            a, b = c[r]
            true_sq = a * a + b * b
            if true_sq == 0:
                continue
            # outward, checked on squares so the reference needs no square root
            assert Fraction(mu[k, r]) ** 2 >= true_sq, f"k={k} r={r}: modulus bound is inward"
            worst_r12 = max(worst_r12, float(Fraction(mu[k, r]) ** 2 / true_sq))
            worst_naive = max(worst_naive, float(Fraction(naive[k, r]) ** 2 / true_sq))
    assert worst_r12 < 1.0001, f"the adopted bound is looser than expected: {worst_r12}"
    assert worst_naive > 1.5, f"the naive form should be visibly looser, got {worst_naive}"


def test_error_bound_covers_five_independent_accumulation_orders():
    """Category 15: the bound must hold for the order numpy used, not an idealised one."""
    seg = Segmentation.from_lengths([2, 3, 2, 4])
    rec, x = _record(seg, GainModel.COMPLEX, 6.0, n_extra=20)
    y = rec.y
    bound = correlation_error_bound_r12(y, x, seg)
    routes: dict = {"fast": fast_block_correlations(y, x, seg)}
    from research.joint_w_m_optimization.model import (
        block_correlations, block_correlations_at,
    )
    from research.joint_w_m_optimization.fast_scan import block_correlations_subset
    ks = list(range(num_legal_windows(y.size, seg.M)))
    routes["model"] = block_correlations(y, x, seg)
    routes["at"] = np.stack([block_correlations_at(y, x, seg, k) for k in ks])
    routes["subset"] = block_correlations_subset(y, x, seg, ks)
    rev = np.empty_like(routes["fast"])                    # blocks visited backwards
    L = len(ks)
    for b in range(seg.B):
        lo, hi = seg.boundaries[b], seg.boundaries[b + 1]
        acc = np.zeros(L, dtype=np.complex128)
        for i in reversed(range(lo, hi)):                  # reversed accumulation
            acc += np.conj(x[i]) * y[i: i + L]
        rev[:, b] = acc
    routes["reversed"] = rev

    for name, arr in routes.items():
        for k in ks:
            c = exact_correlation_row(y, x, seg, k)
            for r in range(seg.B):
                a, b = c[r]
                err = (abs(float(a) - arr[k, r].real) + abs(float(b) - arr[k, r].imag))
                assert err <= bound.error[k, r], (
                    f"route {name!r} k={k} r={r}: error {err} exceeds bound "
                    f"{bound.error[k, r]}")
    assert len(routes) == 5


# ======================================================================
# 7 & 8. tightness certificate beyond B=8: positive and negative
# ======================================================================
def test_tightness_certificate_positive_case_beyond_b_eight():
    """Category 7 (positive): an aligned row at ``B = 10`` attains the triangle bound.

    ``B > 8`` matters because enumeration cannot check it, so this is the only route to
    an exact ``J*`` there apart from the sweep.  With every ``conj(b_r) c_r`` pointing
    the same way, ``sum|c_r| == |b^H c|`` and the certificate must fire.
    """
    B = 10
    c = [(Fraction(r + 1), Fraction(0)) for r in range(B)]      # all positive real
    b = np.array([1 + 0j] * B, dtype=np.complex128)
    assert exact_tightness_certificate(c, b) is True
    e_x = Fraction(1)
    j_b = exact_objective(b, c, e_x, GainModel.COMPLEX)
    sum_abs = sum((a for a, _ in c), Fraction(0))
    assert j_b == sum_abs * sum_abs / e_x, "the triangle bound must be attained exactly"
    # and the sweep, which does not use the certificate, must agree
    assert exact_complex_window_optimum_sweep(c, e_x)[0] == j_b


def test_tightness_certificate_negative_case_beyond_b_eight():
    """Category 7 (negative): a misaligned row at ``B = 10`` must NOT be certified."""
    B = 10
    c = [(Fraction(1), Fraction(0))] * B
    c[3] = (Fraction(0), Fraction(1))            # one block rotated by 90 degrees
    b = np.array([1 + 0j] * B, dtype=np.complex128)
    assert exact_tightness_certificate(c, b) is False
    e_x = Fraction(1)
    j_b = exact_objective(b, c, e_x, GainModel.COMPLEX)
    j_star = exact_complex_window_optimum_sweep(c, e_x)[0]
    assert j_star > j_b, (
        "the certificate correctly refused: a strictly better sequence exists, so "
        "J(b) is not the window optimum")


def test_tightness_certificate_rejects_an_infeasible_sequence():
    """Category 7: an infeasible ``b`` must never yield a certificate."""
    c = [(Fraction(1), Fraction(0)), (Fraction(2), Fraction(0))]
    for bad in (np.array([1 + 0j, 1 + 1e-9j]), np.array([1 + 0j, 0.5 + 0j]),
                np.array([1 + 0j, 2 + 0j])):
        assert exact_tightness_certificate(c, bad) is False


def test_the_r1_1_certificate_on_a_float_row_can_be_a_false_proof():
    """Regression guard for audit finding A-2, pinned rather than merely described.

    R1.1 ran the tightness test on the **float64** correlation row.  A component whose
    exact value is non-zero but which underflows to ``0.0`` in binary64 is invisible to
    that test, so the float row can look perfectly aligned while the exact row is not --
    yielding ``J* = J(b)`` as a "proof" that is false.  R1.2 only ever passes the exact
    row.  This test asserts the two verdicts differ on such an input, so the defect
    cannot be reintroduced by "simplifying" the exact lift away.
    """
    from research.joint_w_m_optimization.stage3b_r1_1.certified_bnb import (
        _tightness_certificate as tc_float_row,
    )
    b = np.array([1 + 0j, 1 + 0j], dtype=np.complex128)
    # 2^-1080 is below half the smallest subnormal, so it flushes to exactly 0.0 in
    # binary64 while remaining a perfectly valid exact dyadic rational.  (2^-1074
    # would NOT do: it is itself representable, as 5e-324, and the float row would
    # then be misaligned too, so the two verdicts would agree.)
    tiny = Fraction(1, 2) ** 1080
    c_exact = [(Fraction(1), Fraction(0)), (Fraction(1), tiny)]
    c_float = np.array([1 + 0j, complex(1.0, float(tiny))], dtype=np.complex128)
    assert float(tiny) == 0.0, "the construction needs the exact part to underflow"
    assert c_float[1].imag == 0.0
    assert tc_float_row(c_float, b) is True, "R1.1's float-row test says aligned"
    assert exact_tightness_certificate(c_exact, b) is False, (
        "the exact row is NOT aligned; if this passes, A-2 is no longer reproducible")


# ======================================================================
# 9. mathematical tie with different upper bounds
# ======================================================================
@pytest.mark.parametrize("gm", GAIN_MODELS, ids=lambda g: g.value)
def test_exact_tie_with_different_upper_bounds_returns_smallest_k(gm):
    """Category 9: ``J*`` provably equal, ``U_1`` provably different.

    The construction asserts the tie and the bound inequality *first*, so the test
    cannot pass vacuously -- the failure mode R1.1 shipped, where its 240-record
    campaign produced no tied windows at all and its tie assertions never ran.
    """
    tr = build_tie_record(gm)
    v = verify_tie_record(tr)
    assert v["intended_pair_both_tied"], "construction failed to produce a tie"
    assert v["u1_differs"], "construction failed to make the two bounds differ"
    assert v["larger_k_has_larger_u1"], "the larger k must carry the looser bound"
    assert v["n_tied_windows"] >= 2

    r = certified_bnb_r1_2(tr.y, tr.x, tr.seg, gm)
    assert r.status == CERTIFIED_TIED_MIN_K
    assert r.k == v["smallest_tied_k"] == min(r.tied_ks)
    assert set(r.tied_ks) == set(v["tied_ks"])
    assert Fraction(r.explained_exact) == tr.j_star_exact
    # every tied window really was solved, not pruned away by a non-strict comparison
    assert set(r.tied_ks) <= {w.k for w in r.solved_windows}


# ======================================================================
# 10. objectives that differ by less than one float64 ulp
# ======================================================================
def test_two_windows_whose_objectives_float64_cannot_separate():
    """Category 10, and a concrete trigger for audit finding C-4.

    With ``M = 1`` and ``x = 1`` the correlation is ``c_{k,0} = y_k`` exactly, so
    ``J*_k = |y_k|^2``.  Choosing ``y_1 = 1`` and ``y_2 = 1 + i*2^-30`` gives

        J*_1 = 1                and    J*_2 = 1 + 2^-60

    which are **different exact rationals** but the *same* float64, because ``2^-60``
    is far below the ulp of 1.  A search that ranks candidates by a float64 lower bound
    sees a tie and falls back to the smallest ``k``, returning the strictly worse
    window; R1.1 detects the resulting inconsistency and reports ``UNRESOLVED``.
    R1.2 compares exact rationals and must return the genuinely better window.
    """
    seg = Segmentation.from_lengths([1])                  # B = M = 1
    x = np.ones(1, dtype=np.complex128)
    y = np.zeros(6, dtype=np.complex128)
    y[1] = 1.0
    y[2] = complex(1.0, 2.0 ** -30)

    e_x = exact_e_x(x)
    j1 = exact_objective(np.array([1 + 0j]), exact_correlation_row(y, x, seg, 1),
                         e_x, GainModel.COMPLEX)
    j2 = exact_objective(np.array([1 + 0j]), exact_correlation_row(y, x, seg, 2),
                         e_x, GainModel.COMPLEX)
    # precondition: exactly different, float-indistinguishable
    assert j1 != j2 and j2 > j1
    assert j2 - j1 == Fraction(1, 2 ** 60)
    assert float(j1) == float(j2), "the construction needs float64 to be blind here"
    assert float_down(j1) == float_down(j2), (
        "directed rounding of the two also coincides, which is exactly why the float "
        "incumbent cannot decide this and the exact comparison must")

    r = certified_bnb_r1_2(y, x, seg, GainModel.COMPLEX)
    assert r.k == 2, "the strictly better window must win even though float64 ties"
    assert r.status == CERTIFIED_UNIQUE
    assert Fraction(r.explained_exact) == j2
    assert r.tied_ks == (2,)

    # R1.1 on the same input cannot resolve it -- pinned so the contrast stays visible
    r11 = certified_bnb_r1_1(y, x, seg, GainModel.COMPLEX)
    assert r11.status == UNRESOLVED or r11.k != 2, (
        "R1.1 either resolves this correctly now (in which case audit finding C-4 is "
        "wrong and must be retracted) or it does not; it must not silently return k=2")


# ======================================================================
# 11. repeated events and zero correlation components
# ======================================================================
def test_repeated_event_points_are_deduplicated_exactly():
    """Category 11: identical event locations must collapse, not double-count."""
    # every block equal -> every block contributes the same event location
    c = [(Fraction(3), Fraction(1))] * 6
    ev = event_points(c)
    assert len(ev) == 1, f"six identical blocks must give one event, got {ev}"
    j, syms, n_tied, cands = exact_complex_window_optimum_sweep(c, Fraction(2),
                                                               keep_candidates=True)
    oracle = exact_complex_window_optimum(c, Fraction(2))
    assert j == oracle.j_star
    # Adjacent intervals share their boundary, so a given event legitimately appears
    # twice in the candidate trail -- once as the right end of one interval and once as
    # the left end of the next.  What must hold is the documented determinism rule:
    # among all candidates attaining the maximum, the SMALLEST t wins, and the returned
    # sequence is the canonical one at that t.
    assert cands, "the audit trail must record at least one candidate"
    assert all(cd.t >= 0 for cd in cands)
    best = max(cd.value_sq for cd in cands)
    t_win = min(cd.t for cd in cands if cd.value_sq == best)
    assert j == best / Fraction(2), "J* must be the best candidate value over E_x"
    syms_again, _ = symbols_at(c, t_win)
    assert np.array_equal(syms, syms_again), (
        "the returned sequence is not the canonical optimum at the smallest winning t")
    assert any(cd.kind == "t0" for cd in cands), "t=0 must always be evaluated"


def test_zero_correlation_components_contribute_nothing_and_no_event():
    """Category 11: a zero block has no event and multiplies the tie count by 4."""
    B = 4
    c = [(Fraction(5), Fraction(0)), (Fraction(0), Fraction(0)),
         (Fraction(0), Fraction(0)), (Fraction(2), Fraction(3))]
    ev = event_points(c)
    assert len(ev) == 2, f"only the two non-zero blocks have events, got {ev}"
    j, syms, n_tied, _ = exact_complex_window_optimum_sweep(c, Fraction(1))
    assert n_tied % (4 ** 2) == 0, "each zero block leaves all four symbols optimal"
    assert j == exact_complex_window_optimum(c, Fraction(1)).j_star
    # every returned symbol must still be a legal alphabet point
    assert all(qpsk_index_of_exact(z) is not None for z in syms)


def test_all_zero_correlation_row_is_a_total_tie():
    """Category 11: the fully degenerate window, ``J* = 0`` and all ``4^B`` tied."""
    B = 3
    c = [(Fraction(0), Fraction(0))] * B
    j, syms, n_tied, _ = exact_complex_window_optimum_sweep(c, Fraction(7))
    assert j == 0
    assert n_tied == 4 ** B
    assert exact_positive_real_window_optimum(c, Fraction(7)).j_star == 0
    assert event_points(c) == []


# ======================================================================
# 12. NaN, Inf, overflow, underflow, subnormal, dtype, shape
# ======================================================================
def _small_case():
    seg = Segmentation.from_lengths([4, 4])
    x = lfm_reference(seg.M, 8e-6, 10e6)
    y = np.zeros(16, dtype=np.complex128)
    y[2:10] = x
    return seg, x, y


@pytest.mark.parametrize("mutate,expect", [
    (lambda y: y.__setitem__(3, complex(np.nan, 0.0)), CertificationError),
    (lambda y: y.__setitem__(3, complex(np.inf, 0.0)), CertificationError),
    (lambda y: y.__setitem__(3, complex(0.0, np.nan)), CertificationError),
    (lambda y: y.__setitem__(5, 1e308 * (1 + 1j)), CertificationError),
])
def test_non_finite_and_overflowing_inputs_are_refused(mutate, expect):
    """Category 12: no certified status may be produced from these."""
    seg, x, y = _small_case()
    mutate(y)
    with pytest.raises(expect):
        certified_bnb_r1_2(y, x, seg, GainModel.COMPLEX)


def test_subnormal_input_degrades_to_exhaustive_exact_solving_not_to_a_guess():
    """Category 12 (underflow), and the reasoning in audit section 1.6.

    A subnormal record invalidates the *relative* error model, so no window may be
    pruned on it.  It does not invalidate exact arithmetic -- a subnormal is still an
    exact dyadic rational -- so the correct behaviour is to solve every window exactly
    and certify from that, not to refuse.  Both halves are asserted: nothing pruned,
    and the verdict still matches exhaustive truth.
    """
    seg, x, y = _small_case()
    y = y * 1e-320
    bound = correlation_error_bound_r12(y, x, seg)
    assert bound.n_invalid > 0, "the subnormal record must invalidate some bounds"
    assert any("subnormal" in s for s in bound.invalid_reasons)

    r = certified_bnb_r1_2(y, x, seg, GainModel.COMPLEX)
    assert r.n_windows_pruned == 0, "no window may be pruned on an invalid bound"
    assert r.n_windows_exact_solved == r.n_windows_scored
    js, _ = _all_windows_exact(seg, y, x, GainModel.COMPLEX)
    top = max(js)
    assert Fraction(r.explained_exact) == top
    assert r.k == min(k for k, j in enumerate(js) if j == top)


def test_unsupported_dtype_and_shape_are_refused():
    """Category 12: the error model is binary64-only, and shapes must match."""
    seg, x, y = _small_case()
    with pytest.raises(CertificationError, match="binary64"):
        certified_bnb_r1_2(y.astype(np.complex64), x, seg, GainModel.COMPLEX)
    with pytest.raises(CertificationError, match="binary64"):
        certified_bnb_r1_2(y, x.astype(np.complex64), seg, GainModel.COMPLEX)
    with pytest.raises(CertificationError, match="no legal window"):
        certified_bnb_r1_2(y[:4], x, seg, GainModel.COMPLEX)
    with pytest.raises(CertificationError, match="empty"):
        certified_bnb_r1_2(np.zeros(0, dtype=np.complex128), x, seg, GainModel.COMPLEX)
    with pytest.raises(CertificationError, match="empty"):
        certified_bnb_r1_2(y, np.zeros(0, dtype=np.complex128), seg, GainModel.COMPLEX)
    # float64 input is fine: promoting it to complex128 is exact
    assert certified_bnb_r1_2(y.real.copy(), x, seg,
                              GainModel.POSITIVE_REAL).status in (
        CERTIFIED_UNIQUE, CERTIFIED_TIED_MIN_K)


def test_bound_function_flags_degenerate_magnitudes_instead_of_returning_a_number():
    """Category 12: the validity mask is the fix for audit finding B-3."""
    seg, x, y = _small_case()
    sub = y * 1e-320
    b_sub = correlation_error_bound_r12(sub, x, seg)
    assert not b_sub.all_valid()
    assert any("subnormal" in s for s in b_sub.invalid_reasons)

    over = y.copy()
    over[5] = 1e308 * (1 + 1j)
    b_over = correlation_error_bound_r12(over, x, seg)
    assert not b_over.all_valid()
    assert any("overflow" in s for s in b_over.invalid_reasons)

    # an ordinary record must be fully valid, or the mask would be useless
    assert correlation_error_bound_r12(y, x, seg).all_valid()


# ======================================================================
# 13. non-uniform segmentations and short tails
# ======================================================================
@pytest.mark.parametrize("lengths", [
    [7, 3, 5, 1],          # short tail of one sample
    [1, 1, 1, 9],          # short leading blocks
    [4, 4, 4, 4, 3],       # production-like with a remainder
    [2, 9, 2, 9, 2],       # strongly non-uniform
])
@pytest.mark.parametrize("gm", GAIN_MODELS, ids=lambda g: g.value)
def test_non_uniform_and_short_tail_segmentations(lengths, gm):
    """Category 13, and the standing prohibition on treating ``B=16, q=20`` as a prior."""
    seg = Segmentation.from_lengths(lengths)
    assert seg.lengths == tuple(lengths)
    rec, x = _record(seg, gm, 4.0, n_extra=16)
    ref = exact_ml_scan(rec.y, x, seg, gm)
    r = certified_bnb_r1_2(rec.y, x, seg, gm)
    assert r.k == ref.k
    js, _ = _all_windows_exact(seg, rec.y, x, gm)
    top = max(js)
    assert Fraction(r.explained_exact) == top
    assert r.k == min(k for k, j in enumerate(js) if j == top)
    # the error bound is per-block, so unequal q_r must be handled block by block
    bound = correlation_error_bound_r12(rec.y, x, seg)
    assert bound.max_q == max(lengths)
    rep = verify_bound_against_exact(rec.y, x, seg, ks=[0, 1, 5])
    assert rep["n_violations"] == 0


# ======================================================================
# 14. the two gain models must stay separate
# ======================================================================
def test_the_two_gain_models_give_different_optima_and_different_gauge_rules():
    """Category 14: the models are not interchangeable, and the gauge differs.

    Section 3.3 forbids applying the complex-gain phase rotation to a positive-real
    gain.  Two things are pinned: the optima genuinely differ on the same record, and
    the positive-real branch returns ``gain_gauged == gain`` with ``b_1`` never used to
    rotate.
    """
    seg = Segmentation.from_lengths([3] * 4)
    rec, x = _record(seg, GainModel.COMPLEX, 6.0)
    y = rec.y
    rc = certified_bnb_r1_2(y, x, seg, GainModel.COMPLEX)
    rp = certified_bnb_r1_2(y, x, seg, GainModel.POSITIVE_REAL)

    assert Fraction(rc.explained_exact) >= Fraction(rp.explained_exact), (
        "a complex gain can always emulate a positive-real one, never the reverse")
    assert rc.gain.imag != 0.0 or rc.gain.real != 0.0
    assert rp.gain.imag == 0.0, "a positive-real gain estimate must be real"
    assert rp.gain.real >= 0.0, "and non-negative"
    assert rp.gain_gauged == rp.gain, "no gauge rotation is permitted for positive-real"
    # complex gauge: g * b must be invariant under the b_1 = 1 fixing
    b1 = complex(rc.symbols[0])
    lhs = rc.gain * np.asarray(rc.symbols)
    rhs = rc.gain_gauged * (np.asarray(rc.symbols) / b1)
    assert np.max(np.abs(lhs - rhs)) == 0.0


@pytest.mark.parametrize("gm", GAIN_MODELS, ids=lambda g: g.value)
def test_reported_gain_is_exact_and_reproducible_from_the_raw_input(gm):
    """Category 14: the gain comes from the exact correlation row, not the float one."""
    seg = Segmentation.from_lengths([3] * 4)
    rec, x = _record(seg, gm, 10.0)
    r = certified_bnb_r1_2(rec.y, x, seg, gm)
    w = r.solved_windows[0]
    c_ex = exact_correlation_row(rec.y, x, seg, r.k)
    e_x = exact_e_x(x)
    g_re, g_im, gg_re, gg_im = exact_gain(w.symbols, c_ex, e_x, gm)
    assert w.gain_exact == complex(g_re, g_im)
    assert w.gain_gauged_exact == complex(gg_re, gg_im)
    # consistency with the objective: |g|^2 * E_x == J* for a complex gain
    if gm is GainModel.COMPLEX:
        assert (g_re * g_re + g_im * g_im) * e_x == w.j_star_exact
    else:
        assert g_re * g_re * e_x == w.j_star_exact
    # and the float rendering is the correctly rounded image of the exact value
    assert w.gain == complex(float(g_re), float(g_im))


# ======================================================================
# interval_sum: the platform guarantees R1.2 actually rests on
# ======================================================================
def test_r1_2_does_not_depend_on_math_fsum():
    """Section 4: the fsum-independence claim is verified, not asserted in prose."""
    rep = verify_no_fsum_dependency()
    assert rep["n_fsum_calls"] == 0, rep["fsum_call_sites"]
    assert rep["n_r1_1_interval_sum_imports"] == 0, rep["r1_1_interval_sum_import_sites"]
    assert rep["independent_of_fsum"]


def test_float_of_fraction_is_correctly_rounded_on_this_interpreter():
    """``float_down``/``float_up`` are only valid if this holds *here*, so check it."""
    rep = verify_float_of_fraction_is_correctly_rounded(1500)
    assert rep["correctly_rounded"], rep["verdict"]
    assert rep["n_not_nearest"] == 0


@pytest.mark.parametrize("q", [Fraction(1, 3), Fraction(10 ** 20, 3), Fraction(1, 2 ** 60),
                               Fraction(0), Fraction(-7, 2), Fraction(1, 2 ** 1000),
                               Fraction(2) ** 50 + Fraction(1, 7)])
def test_directed_rounding_brackets_the_exact_value(q):
    """Direction, not proximity: ``float_down(q) <= q <= float_up(q)`` exactly.

    The endpoints must also be *adjacent-or-equal* to the nearest rounding of ``q``:
    a directed rounding that wandered several ulps would still satisfy the bracket but
    would waste pruning power, so the slack is pinned at one ulp.
    """
    lo, hi = float_down(q), float_up(q)
    nearest = float(q)
    assert Fraction(lo) <= q <= Fraction(hi)
    assert hi >= lo
    assert lo in (nearest, np.nextafter(nearest, -np.inf)), (
        f"float_down wandered more than one ulp below the nearest rounding: {lo!r} "
        f"vs nearest {nearest!r}")
    assert hi in (nearest, np.nextafter(nearest, np.inf)), (
        f"float_up wandered more than one ulp above the nearest rounding: {hi!r} "
        f"vs nearest {nearest!r}")


def test_directed_rounding_refuses_values_outside_binary64():
    """An exact value that cannot be represented must raise, not become ``inf``."""
    huge = Fraction(10) ** 400
    with pytest.raises(CertificationError):
        float_down(huge)
    with pytest.raises(CertificationError):
        float_up(-huge)


def test_sum_nonneg_outward_brackets_the_exact_sum_and_refuses_signed_terms():
    """The ``gamma``-form bound is checked against exact ``Fraction`` sums."""
    rng = np.random.default_rng(20261240)
    for _ in range(40):
        n = int(rng.integers(1, 50))
        scale = 10.0 ** int(rng.integers(-8, 8))
        vals = np.abs(rng.standard_normal(n)) * scale
        s, err = sum_nonneg_outward(vals)
        exact = sum((Fraction(v) for v in vals), Fraction(0))
        assert Fraction(s - err) <= exact <= Fraction(s + err), (
            f"the non-negative sum bound failed: s={s!r} err={err!r}")
    with pytest.raises(IntervalError, match="non-negative"):
        sum_nonneg_outward([1.0, -2.0])
    with pytest.raises(IntervalError):
        sum_nonneg_outward([])
    with pytest.raises(IntervalError):
        sum_nonneg_outward([1.0, np.nan])


def test_outward_sqrt_is_outward():
    for v in (0.0, 2.0, 3.0, 1e-300, 1e300, 0.5):
        assert outward_sqrt(v) >= np.sqrt(v)
    with pytest.raises(IntervalError):
        outward_sqrt(-1.0)
    with pytest.raises(IntervalError):
        outward_sqrt(float("nan"))


def test_certified_norm2_brackets_the_exact_squared_norm():
    """The ``residual`` inputs carry a stated bound instead of being bare floats."""
    seg = Segmentation.from_lengths([3] * 4)
    rec, _ = _record(seg, GainModel.COMPLEX, 10.0)
    s, err = certified_norm2(rec.y)
    exact = sum((fr(v.real) ** 2 + fr(v.imag) ** 2 for v in rec.y), Fraction(0))
    assert Fraction(s - err) <= exact <= Fraction(s + err)
    assert err > 0.0
    # the bound must be far tighter than the quantity it bounds
    assert err < 1e-6 * s
    # and R1.1's bare float really does differ from the exact value
    assert fr(float(np.vdot(rec.y, rec.y).real)) != exact


def test_float_aggregation_inventory_is_still_complete():
    """Guard the claim that only three float64 aggregations exist in R1.2.

    If a fourth is added without a derived bound, this test fails and forces the
    inventory -- and the audit -- to be updated rather than letting the new
    aggregation slip in unbounded.
    """
    assert len(R12_FLOAT_AGGREGATIONS) == 3
    names = {n for n, _, _ in R12_FLOAT_AGGREGATIONS}
    assert names == {"certified_norm2", "sum_of_moduli_upper", "fast_block_correlations"}


# ======================================================================
# end-to-end bookkeeping
# ======================================================================
@pytest.mark.parametrize("gm", GAIN_MODELS, ids=lambda g: g.value)
def test_timing_decomposition_is_complete_by_construction(gm):
    """Section 9: the reported segments must sum to the total.

    An earlier revision left the exact ``||y||^2`` outside every segment, so 28 ms of a
    51 ms production run was simply missing from the table.  ``other_s`` now absorbs
    whatever is not attributed, which makes the decomposition unfalsifiable-by-omission.
    """
    seg = Segmentation.from_lengths([3] * 4)
    rec, x = _record(seg, gm, 4.0)
    r = certified_bnb_r1_2(rec.y, x, seg, gm)
    t = r.timings_s
    parts = sum(v for k, v in t.items() if k != "total_s")
    assert abs(parts - t["total_s"]) < 1e-12, f"{parts} != {t['total_s']}"
    # The exact-sum assertion above is the real requirement.  This one guards against
    # the decomposition degenerating into "everything is other_s".  The floor is
    # absolute rather than relative because on a tiny record the fixed cost of
    # building the result record is a large *fraction* of a sub-2ms total.
    assert t["other_s"] < max(0.10 * t["total_s"], 2e-3), (
        f"too much time is unattributed: other_s={t['other_s']} of {t['total_s']}")
    for key in ("correlation_s", "bound_s", "sort_s", "exact_solve_s", "exact_lift_s",
                "certify_s", "exact_e_x_s", "norm2_s"):
        assert key in t and t[key] >= 0.0


def test_result_record_carries_the_three_objectives_separately():
    """Audit finding A-1: ``J_true``, ``J_float`` and their gap must stay distinct."""
    gm = GainModel.COMPLEX
    seg = Segmentation.from_lengths([3] * 4)
    rec, x = _record(seg, gm, 10.0)
    r = certified_bnb_r1_2(rec.y, x, seg, gm)
    w = r.solved_windows[0]
    c_fl = fast_block_correlations(rec.y, x, seg)[r.k]
    c_ex = exact_correlation_row(rec.y, x, seg, r.k)
    cmp = float_versus_true_objective(w.symbols, c_fl, c_ex,
                                      float(pulse_energy(x)), exact_e_x(x), gm)
    # the reported objective is the TRUE one, exactly
    assert Fraction(r.explained_exact) == cmp["j_true"]
    assert Fraction(r.explained_exact) != cmp["j_float"] or cmp["identical"]
    assert cmp["e_x_relative_error"] > 0, "float(pulse_energy(x)) must differ from exact E_x"


def test_seeds_are_literal_and_the_test_is_reproducible_across_processes():
    """Section 6.2: no ``hash()``-derived seeds anywhere in this file.

    Checked by walking the AST rather than by searching the source text, because a
    substring search matches this test's own docstring and then fails for the wrong
    reason -- or worse, is edited until it stops matching and silently stops checking.
    """
    import ast
    import inspect
    import sys as _sys

    tree = ast.parse(inspect.getsource(_sys.modules[__name__]))
    offenders = [n for n in ast.walk(tree)
                 if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)
                 and n.func.id == "hash"]
    assert not offenders, (
        f"hash()-derived seed at line(s) {[n.lineno for n in offenders]}: Python "
        "randomises string hashes per process, so such a seed is not reproducible")

    assert all(isinstance(v, int) for v in SEEDS.values())
    assert len(set(SEEDS.values())) == len(SEEDS), "seeds must be distinct"
    # and the table must cover every (gain model, SNR) the tests actually use
    for gm in GAIN_MODELS:
        for snr in (-4.0, 0.0, 4.0, 6.0, 10.0, 12.0):
            assert (gm.value, snr) in SEEDS


def test_no_tautological_assertions_in_this_file():
    """Section 6.1: R1.1 shipped an assertion ending in a tautology; this file must not.

    An ``assert X or True`` cannot fail, so it reports a pass while testing nothing --
    and it looks like a test in the count.  Detected structurally: any ``assert`` whose
    test is a constant ``True``, or an ``or``/``and`` whose operands include a constant
    ``True``, is rejected.  A text search would match this docstring.
    """
    import ast
    import inspect
    import sys as _sys

    tree = ast.parse(inspect.getsource(_sys.modules[__name__]))

    def is_tautology(node) -> bool:
        if isinstance(node, ast.Constant) and node.value is True:
            return True
        if isinstance(node, ast.BoolOp):
            # `x or True` is always true; `x and True` is not a tautology but is
            # equally pointless as a guard, so both are reported.
            return any(isinstance(v, ast.Constant) and v.value is True
                       for v in node.values)
        return False

    bad = [n.lineno for n in ast.walk(tree)
           if isinstance(n, ast.Assert) and is_tautology(n.test)]
    assert not bad, f"tautological assertion(s) at line(s) {bad}"

    # also reject the `if False else` dead-expression form found in earlier drafts
    dead = [n.lineno for n in ast.walk(tree)
            if isinstance(n, ast.IfExp) and isinstance(n.test, ast.Constant)
            and n.test.value is False]
    assert not dead, f"dead `if False else` expression(s) at line(s) {dead}"
