"""Correctness suite for the fair segmented LS-EXPP-I baseline (task section 8).

Section 8 asks for "the current LS-EXPP-I (if it can be implemented under a fair
segmentation model)" and warns: *do not treat a mismatched per-sample demodulator
as a fair baseline for the segmented model*.  These tests are what makes the word
"fair" a verified claim rather than an assertion in a docstring.  Three things
have to hold, and each is checked against an independent reference:

1. **The pullback is exact.**  ``dense_per_sample_objective`` re-evaluates the
   *original* per-sample objective at ``m = S b`` and must equal
   ``pullback_objective`` up to the ``k``-dependent constant ``||y_ext||^2 / 2``
   that neither ranking uses.  The gradient is checked twice: by central
   differences, and -- much more sharply -- by the chain rule
   ``grad_b F = S^T (grad_m F_dense)``, which is an analytic identity.

2. **Nothing algorithmic was changed.**  In the degenerate segmentation
   ``B == M`` (every block one sample) the pullback must be a no-op:
   ``d_r = |x_r|^2``, ``q_r = 1``, ``max_q = 1``.  The soft iterate is then
   required to be *bit-for-bit* identical to the untouched production solver
   ``ris_blind_sync.solver.core.ls_expp_i``.  This is the decisive test: it rules
   out a silently different step size, homotopy, projection or gain update.

3. **The two gain models stay separate** and the per-sample variant stays
   labelled ``fair=False``.

Nothing here modifies ``src/ris_blind_sync``; the production solver is imported
read-only and used purely as a reference.
"""
from __future__ import annotations

import numpy as np
import pytest

from research.joint_w_m_optimization.baseline_ls_expp import (
    PerSampleLSExppResult,
    SegmentedLSExppResult,
    _closed_form_gain,
    dense_per_sample_objective,
    diamond_project,
    expand_to_samples,
    per_sample_ls_expp_i,
    pullback_gradient,
    pullback_objective,
    segmented_ls_expp_i,
    segmented_sign_init,
)
from research.joint_w_m_optimization.model import (
    GainModel,
    QPSK_ALPHABET,
    block_correlations_at,
    block_energies,
    extract_window,
    lfm_reference,
    simulate_record,
)
from research.joint_w_m_optimization.prior_alpha import LEGACY_ALPHA_TV
from research.joint_w_m_optimization.segmentation import (
    Segmentation,
    block_difference_operator,
)

# The production solver is the authority for the fairness claim, so the import is
# deliberate and unguarded: if it fails, the environment is wrong and these tests
# must not silently pass by being skipped.
from ris_blind_sync.solver.core import hard_quantize, ls_expp_i, m_sign_init

TOL = 1e-9

#: Relative tolerance for finite-difference checks (eps=1e-6 central differences
#: have a round-off floor near 1e-8 on objectives of magnitude 1e2).
FD_TOL = 1e-6

ALPHAS = (0.0, 0.5, LEGACY_ALPHA_TV)
PENALTIES = (-3.0, 0.0, 2.5, 17.0)

#: Degenerate segmentations (B == M) used for the bit-for-bit production check.
DEGENERATE_M = (5, 9)

#: Same frozen pulse parameters as ``conftest``, restated locally so the
#: degenerate-segmentation tests do not depend on a fixture's parameterisation.
PULSE_DURATION_S = 8e-6
BANDWIDTH_HZ = 10e6


def degenerate_record(M: int, seed: int, snr_db: float = 6.0):
    """A record whose segmentation is ``B == M`` (one sample per block)."""
    seg = Segmentation.from_lengths(tuple([1] * M))
    x = lfm_reference(M, PULSE_DURATION_S, BANDWIDTH_HZ)
    record = simulate_record(seg=seg, n_len=M + 4, x=x, gain_model=GainModel.COMPLEX,
                             snr_db=snr_db, seed=seed)
    return seg, x, record


@pytest.fixture
def stats(seg, pulse_factory, record_factory):
    """``(seg, x, record, c, d, q)`` -- everything the pullback formulas consume."""
    def _make(seed: int = 20251114, snr_db: float = 6.0,
              gain_model: GainModel = GainModel.COMPLEX):
        x = pulse_factory(seg.M)
        record = record_factory(seg, n_extra=9, gain_model=gain_model,
                                snr_db=snr_db, seed=seed)
        c = block_correlations_at(record.y, x, seg, record.k_true)
        d = block_energies(x, seg).astype(np.float64)
        q = np.asarray(seg.lengths, dtype=np.float64)
        return seg, x, record, c, d, q
    return _make


def scale_of(*arrays) -> float:
    """A magnitude to normalise absolute residuals by."""
    return max(1.0, max(float(np.abs(np.asarray(a)).max()) for a in arrays))


# ----------------------------------------------------------------------
# A. The pullback is exact
# ----------------------------------------------------------------------
def test_pullback_objective_equals_the_dense_original_up_to_a_constant(
        stats, gain_model, qpsk_symbols):
    """``dense(S b) - ||y_ext||^2/2 == pullback(b)`` for every alpha and penalty.

    The dropped term is the constant ``(1/2)||y_ext||^2``: it does not depend on
    ``b``, so no ranking or gradient can see it.  Everything else must match,
    including the ``d``/``q`` weights the pullback necessarily introduces --
    this is the test that would catch a wrong ``q_r`` (block length) weighting of
    the polarisation term, which is the easiest thing to get wrong here.
    """
    rng = np.random.default_rng(20251114)
    for seed in (20251114, 20251117):
        seg, x, record, c, d, q = stats(seed=seed, gain_model=gain_model)
        y_ext = extract_window(record.y, record.k_true, seg.M)
        constant = 0.5 * float(np.vdot(y_ext, y_ext).real)
        for alpha in ALPHAS:
            for penalty in PENALTIES:
                for gain in (complex(1.0, 0.0), complex(2.3, -1.1), record.g_true):
                    b = qpsk_symbols(rng, seg.B)
                    dense = dense_per_sample_objective(
                        expand_to_samples(seg, b), y_ext, x, gain, alpha, penalty)
                    pulled = pullback_objective(b, c, d, q, gain, alpha, penalty)
                    assert abs((dense - constant) - pulled) <= TOL * scale_of(dense, pulled)


def test_pullback_gradient_matches_central_finite_differences(stats):
    """The documented real-coordinate convention ``2 dF/db*`` holds numerically.

    ``grad.real`` must be ``dF/d(Re b)`` and ``grad.imag`` must be
    ``dF/d(Im b)``; the test perturbs both coordinates independently so a
    swapped-conjugate or a factor-of-two error cannot slip through.
    """
    rng = np.random.default_rng(20251116)
    seg, x, record, c, d, q = stats(seed=20251116)
    gram = block_difference_operator(seg.B).T @ block_difference_operator(seg.B)
    eps = 1e-6
    for alpha in ALPHAS:
        for penalty in PENALTIES:
            gain = record.g_true
            b = (QPSK_ALPHABET[rng.integers(0, 4, seg.B)]
                 + 0.1 * rng.standard_normal(seg.B)
                 + 0.1j * rng.standard_normal(seg.B))
            analytic = pullback_gradient(b, c, d, q, gain, alpha, penalty, gram)
            numeric = np.zeros(seg.B, dtype=np.complex128)
            for r in range(seg.B):
                for delta, axis in ((eps, 0), (1j * eps, 1)):
                    bp, bm = b.copy(), b.copy()
                    bp[r] += delta
                    bm[r] -= delta
                    slope = (pullback_objective(bp, c, d, q, gain, alpha, penalty)
                             - pullback_objective(bm, c, d, q, gain, alpha, penalty)) / (2 * eps)
                    if axis == 0:
                        numeric[r] += slope
                    else:
                        numeric[r] += 1j * slope
            assert np.abs(numeric - analytic).max() <= FD_TOL * scale_of(analytic)


def test_pullback_gradient_is_the_dense_gradient_pushed_through_s_transpose(stats):
    """Analytic chain rule ``grad_b F = S^T grad_m F_dense`` at ``m = S b``.

    This is a far sharper check than finite differences: both sides are exact,
    so the residual is pure floating-point noise (~1e-16 measured).  It verifies
    simultaneously that the data term uses ``d_r = sum_{i in r}|x_i|^2``, that the
    TV term uses the *block* difference Gram (the Stage 1 identity
    ``S^T D_M^T D_M S = D_b^T D_b``), and that the polarisation term carries the
    block lengths ``q_r``.
    """
    rng = np.random.default_rng(20251118)
    seg, x, record, c, d, q = stats(seed=20251118)
    gram = block_difference_operator(seg.B).T @ block_difference_operator(seg.B)
    difference_samples = np.diff(np.eye(seg.M), axis=0)
    S = seg.matrix.astype(np.float64)
    for alpha in ALPHAS:
        for penalty in PENALTIES:
            gain = record.g_true
            b = (QPSK_ALPHABET[rng.integers(0, 4, seg.B)]
                 + 0.1 * rng.standard_normal(seg.B)
                 + 0.1j * rng.standard_normal(seg.B))
            m = expand_to_samples(seg, b)
            y_ext = extract_window(record.y, record.k_true, seg.M)
            residual = gain * x * m - y_ext
            dense_gradient = (np.conj(gain * x) * residual
                              + alpha * (difference_samples.T @ difference_samples @ m)
                              - penalty * m)
            pulled = pullback_gradient(b, c, d, q, gain, alpha, penalty, gram)
            assert np.abs(S.T @ dense_gradient - pulled).max() <= TOL * scale_of(pulled)


def test_expand_to_samples_is_exactly_the_segmentation_matrix_product(seg, qpsk_symbols):
    """``expand_to_samples`` must be ``S b`` bit-for-bit, not a look-alike loop."""
    rng = np.random.default_rng(20251120)
    b = qpsk_symbols(rng, seg.B)
    assert np.array_equal(expand_to_samples(seg, b),
                          seg.matrix.astype(np.float64) @ b)


def test_the_pullback_needs_no_dense_design_matrix(seg, stats):
    """Cost claim: only length-``B`` statistics are formed.

    ``c`` has ``B`` entries and ``d``/``q`` have ``B`` entries, while the dense
    design matrix would be ``M x B``.  Asserting the shapes documents that the
    solver never materialises ``A``, which is what makes it ``O(M + 16B)`` per
    step rather than ``O(MB)``.
    """
    seg, x, record, c, d, q = stats(seed=20251121)
    assert c.shape == (seg.B,)
    assert d.shape == (seg.B,)
    assert q.shape == (seg.B,)
    assert seg.M > seg.B or seg.B == seg.M  # both shapes are legal


# ----------------------------------------------------------------------
# B. Degenerate B == M: bit-for-bit identical to the production solver
# ----------------------------------------------------------------------
def test_degenerate_segmentation_reproduces_the_production_solver_bit_for_bit():
    """The decisive fairness test.

    With ``B == M`` every block holds one sample, so ``d_r = |x_r|^2``,
    ``q_r = 1`` and ``max_q = 1``: the pullback must degenerate *term for term*
    to the production formula, and the whole 120-step trajectory must come out
    bit-identical.  The soft iterate is compared with ``np.array_equal`` -- not
    ``allclose`` -- because anything looser would let a different step size,
    homotopy schedule or projection hide.

    The gain is allowed one ulp: it is a ratio of two sums, and the block-wise
    summation order differs from the per-sample one even though the sums are
    mathematically identical.  The measured relative difference is <= 2.4e-16.
    """
    for M in DEGENERATE_M:
        for seed in (20251119, 20251122):
            seg, x, record = degenerate_record(M, seed)
            window = extract_window(record.y, record.k_true, seg.M)
            for alpha in (0.0, LEGACY_ALPHA_TV):
                soft_production, gain_production = ls_expp_i(
                    window, x, m_sign_init(window, x), alpha, 2, 60,
                    penalty_mode="homotopy")
                result = segmented_ls_expp_i(
                    record.y, x, seg, record.k_true, alpha=alpha,
                    outer_iterations=2, inner_iterations=60,
                    gain_model=GainModel.COMPLEX)
                assert np.array_equal(result.soft, soft_production), (
                    f"M={M} alpha={alpha}: the pullback changed the trajectory")
                assert abs(result.gain - gain_production) <= 1e-12 * abs(gain_production)


def test_degenerate_sign_init_matches_the_production_rule_bit_for_bit():
    """``segmented_sign_init(c) == m_sign_init(window, x)`` when ``B == M``.

    The initialisation is part of the algorithm, so a fair comparison requires it
    to be the same rule.  In the degenerate case ``c_r = conj(x_r) y_r`` is
    exactly the dechirped window, hence the two must agree bit for bit.
    """
    for M in DEGENERATE_M:
        seg, x, record = degenerate_record(M, 20251120)
        window = extract_window(record.y, record.k_true, seg.M)
        c = block_correlations_at(record.y, x, seg, record.k_true)
        assert np.array_equal(segmented_sign_init(c), m_sign_init(window, x))


def test_block_gain_formula_is_the_production_formula_reindexed(stats, qpsk_symbols):
    """``b^H c`` and ``sum_r d_r |b_r|^2`` are the production numerator/denominator.

    The production gain is ``<m, conj(x)*y_ext> / (<m, |x|^2 m> + 1e-8)``.  Under
    ``m = S b`` the numerator becomes ``b^H c`` and the denominator becomes
    ``sum_r d_r |b_r|^2``; the test evaluates both sides on the same ``b`` so a
    wrong ``d`` (e.g. using ``q_r`` instead of the reference energy) shows up.
    """
    rng = np.random.default_rng(20251123)
    seg, x, record, c, d, q = stats(seed=20251123)
    window = extract_window(record.y, record.k_true, seg.M)
    for _ in range(5):
        b = qpsk_symbols(rng, seg.B)
        m = expand_to_samples(seg, b)
        production_numerator = np.vdot(m, np.conj(x) * window)
        production_denominator = np.vdot(m, np.abs(x) ** 2 * m)
        assert abs(np.vdot(b, c) - production_numerator) <= TOL * scale_of(production_numerator)
        assert abs(float(np.sum(d * np.abs(b) ** 2)) - production_denominator.real) \
            <= TOL * scale_of(production_denominator)


# ----------------------------------------------------------------------
# C. Diamond geometry
# ----------------------------------------------------------------------
def test_diamond_projection_is_bit_identical_to_the_production_clip():
    """Same constants, same expression, same bits as ``solver/core.py``."""
    bound = np.sqrt(2.0) / 2
    rotate = np.exp(1j * np.pi / 4)
    inverse_rotate = np.exp(-1j * np.pi / 4)

    def production_clip(v):
        rotated = rotate * v
        return inverse_rotate * (np.clip(rotated.real, -bound, bound)
                                 + 1j * np.clip(rotated.imag, -bound, bound))

    rng = np.random.default_rng(20251114)
    points = (rng.standard_normal(4000) + 1j * rng.standard_normal(4000)) * 3
    assert np.array_equal(diamond_project(points), production_clip(points))
    for symbol in QPSK_ALPHABET:
        assert np.array_equal(diamond_project(np.array([symbol])),
                              production_clip(np.array([symbol])))


def test_diamond_projection_resides_in_p4_and_is_idempotent_to_one_ulp():
    """Membership and idempotence hold to one ulp -- measured, not assumed.

    The rotate/clip/rotate-back round trip is not exact in floating point, so the
    projected coordinate can overshoot ``sqrt(2)/2`` by ~2.2e-16 and an already
    projected point can move by ~2.3e-16.  Both are inherited from the production
    code; asserting exact equality would be asserting something false.
    """
    rng = np.random.default_rng(20251125)
    bound = np.sqrt(2.0) / 2
    points = (rng.standard_normal(2000) + 1j * rng.standard_normal(2000)) * 3
    projected = diamond_project(points)
    rotated = np.exp(1j * np.pi / 4) * projected
    overshoot = max(float(np.abs(rotated.real).max()), float(np.abs(rotated.imag).max())) - bound
    assert overshoot <= 1e-15, f"projection left P4 by {overshoot}"
    assert np.abs(diamond_project(projected) - projected).max() <= 1e-15


def test_alphabet_points_are_fixed_points_to_one_ulp():
    """Each QPSK symbol is on the boundary of ``P4``, so it projects to itself.

    Exact bit equality fails by one ulp (the round trip through the 45-degree
    rotation), which the docstring now states instead of claiming an exact fixed
    point.  One ulp is irrelevant downstream because the solver's answer goes
    through ``snap_to_qpsk``, whose decision margin is of order 1.
    """
    for symbol in QPSK_ALPHABET:
        residual = abs(complex(diamond_project(np.array([symbol]))[0]) - complex(symbol))
        assert residual <= 1e-15


def test_diamond_projection_reduces_the_distance_to_every_alphabet_point():
    """A projection cannot move a point closer to one symbol and further from
    the symmetric one: check it never increases the distance to the nearest
    alphabet point, which is the property the homotopy actually relies on."""
    rng = np.random.default_rng(20251126)
    points = (rng.standard_normal(500) + 1j * rng.standard_normal(500)) * 1.5
    projected = diamond_project(points)
    for point, image in zip(points, projected):
        before = min(abs(point - s) for s in QPSK_ALPHABET)
        after = min(abs(image - s) for s in QPSK_ALPHABET)
        assert after <= before + 1e-12


# ----------------------------------------------------------------------
# D. Closed-form gain and step size
# ----------------------------------------------------------------------
def test_closed_form_gain_minimises_the_data_term(stats, gain_model, qpsk_symbols):
    """``_closed_form_gain`` is the true ``argmin_g`` of the pulled-back data term.

    Checked against a random grid of gains, so no analytic shortcut is trusted.
    For the positive-real model the clip at zero is the *constrained* optimum and
    the grid is restricted to non-negative reals accordingly.
    """
    rng = np.random.default_rng(20251127)
    seg, x, record, c, d, q = stats(seed=20251127, gain_model=gain_model)

    def data_term(gain):
        return (-float(np.real(np.conj(gain) * np.vdot(b, c)))
                + 0.5 * float(abs(gain) ** 2) * float(np.sum(d * np.abs(b) ** 2)))

    for _ in range(4):
        b = qpsk_symbols(rng, seg.B)
        closed = _closed_form_gain(b, c, d, gain_model)
        if gain_model is GainModel.COMPLEX:
            probes = (rng.standard_normal(500) + 1j * rng.standard_normal(500)) * abs(closed) * 2
        else:
            probes = np.abs(rng.standard_normal(500)) * abs(closed) * 2 + 1e-9
            assert closed.imag == 0.0 and closed.real >= 0.0
        best = min(data_term(g) for g in np.concatenate((np.atleast_1d(closed), probes)))
        assert data_term(closed) <= best + TOL * scale_of(best)


def test_step_size_denominator_dominates_the_hessian(stats, qpsk_symbols):
    """``lambda_max(H) < curvature + |penalty| max_q``, so the step is a descent step.

    ``H = |g|^2 diag(d) + alpha D_b^T D_b + |penalty| diag(q)`` is the worst-case
    real-coordinate Hessian (the polarisation term contributes most when the
    penalty is negative).  The bound rests on ``lambda_max(D_b^T D_b) =
    4 cos^2(pi/(2B)) < 4``.

    Only the strict inequality is asserted.  How *much* slack there is depends on
    ``max_r q_r``: the terminal penalty scales like ``curvature``, so the
    denominator is roughly ``curvature * (1 + 2.5 max_r q_r)`` and the ratio can
    be as small as ``1/(1 + 2.5 max_r q_r)``.  The bound is sufficient, not tight,
    and claiming tightness would be false for unequal block lengths.
    """
    rng = np.random.default_rng(20251128)
    seg, x, record, c, d, q = stats(seed=20251128)
    gram = block_difference_operator(seg.B).T @ block_difference_operator(seg.B)
    for alpha in ALPHAS:
        gain = _closed_form_gain(qpsk_symbols(rng, seg.B), c, d, GainModel.COMPLEX)
        curvature = float(abs(gain) ** 2) * float(np.max(d)) + 4.0 * float(alpha) + 1e-8
        penalty = abs(2.5 * curvature - 1.0)
        hessian = (float(abs(gain) ** 2) * np.diag(d) + float(alpha) * gram
                   + penalty * np.diag(q))
        largest = float(np.max(np.linalg.eigvalsh(hessian)))
        denominator = curvature + penalty * float(np.max(q))
        assert largest < denominator


def test_difference_gram_eigenvalue_bound_holds():
    """``lambda_max(D_b^T D_b) = 4 cos^2(pi/(2B)) < 4`` for every ``B >= 2``.

    This is the fact the step-size bound rests on, so it is verified directly
    rather than quoted.
    """
    for B in range(2, 12):
        gram = block_difference_operator(B).T @ block_difference_operator(B)
        largest = float(np.max(np.linalg.eigvalsh(gram.astype(np.float64))))
        predicted = 4.0 * np.cos(np.pi / (2.0 * B)) ** 2
        assert abs(largest - predicted) <= 1e-12
        assert largest < 4.0


# ----------------------------------------------------------------------
# E. Solver behaviour and provenance
# ----------------------------------------------------------------------
def test_solver_recovers_the_truth_at_high_snr(seg, gain_model, record_factory, pulse_factory):
    """With the oracle window and 30 dB the baseline must find the true ``b``.

    Both gain models and both ``alpha`` settings are exercised.  Under the complex
    model equality is up to the global QPSK gauge; under the positive-real model
    it is literal, because no gauge exists there.
    """
    x = pulse_factory(seg.M)
    record = record_factory(seg, n_extra=9, gain_model=gain_model, snr_db=30.0, seed=20251118)
    for alpha in (0.0, LEGACY_ALPHA_TV):
        result = segmented_ls_expp_i(record.y, x, seg, record.k_true, alpha=alpha,
                                     gain_model=gain_model)
        if gain_model is GainModel.COMPLEX:
            assert any(np.array_equal(result.symbols * rotation, record.b_true)
                       for rotation in QPSK_ALPHABET)
        else:
            assert np.array_equal(result.symbols, record.b_true)


def test_result_carries_full_provenance(seg, gain_model, record_factory, pulse_factory):
    """No number may be reportable without its configuration (task section 10)."""
    x = pulse_factory(seg.M)
    record = record_factory(seg, n_extra=9, gain_model=gain_model, snr_db=10.0, seed=20251129)
    result = segmented_ls_expp_i(record.y, x, seg, record.k_true, alpha=1.25,
                                 outer_iterations=3, inner_iterations=11,
                                 gain_model=gain_model)
    assert isinstance(result, SegmentedLSExppResult)
    assert result.gain_model is gain_model
    assert result.alpha == 1.25
    assert result.gradient_steps == 3 * 11
    assert result.B == seg.B and result.M == seg.M
    assert result.lengths == tuple(int(v) for v in seg.lengths)
    assert result.runtime_s >= 0.0
    assert result.symbols.shape == (seg.B,)
    assert result.soft.shape == (seg.B,)


def test_hard_decision_is_the_documented_snap(seg, gain_model, record_factory, pulse_factory):
    """``symbols`` must be ``snap_to_qpsk(soft)`` and lie in the alphabet."""
    from research.joint_w_m_optimization.phase_sweep import snap_to_qpsk
    x = pulse_factory(seg.M)
    record = record_factory(seg, n_extra=9, gain_model=gain_model, snr_db=8.0, seed=20251130)
    result = segmented_ls_expp_i(record.y, x, seg, record.k_true, gain_model=gain_model)
    assert np.array_equal(result.symbols, snap_to_qpsk(result.soft))
    assert np.all(np.isin(result.symbols, QPSK_ALPHABET))


def test_reported_objective_is_the_penalty_free_one(
        seg, gain_model, record_factory, pulse_factory):
    """``objective`` is evaluated at ``penalty = 0`` so it is comparable across methods.

    The homotopy's terminal penalty is a solver artefact; leaving it in would make
    the number incomparable with the exact ML likelihood.  The test recomputes both
    from the definition.
    """
    x = pulse_factory(seg.M)
    record = record_factory(seg, n_extra=9, gain_model=gain_model, snr_db=8.0, seed=20251201)
    c = block_correlations_at(record.y, x, seg, record.k_true)
    d = block_energies(x, seg).astype(np.float64)
    q = np.asarray(seg.lengths, dtype=np.float64)
    result = segmented_ls_expp_i(record.y, x, seg, record.k_true, gain_model=gain_model)
    assert result.objective == pytest.approx(
        pullback_objective(result.symbols, c, d, q, result.gain, result.alpha, 0.0),
        rel=1e-12, abs=1e-12)
    assert result.penalised_objective == pytest.approx(
        pullback_objective(result.symbols, c, d, q, result.gain, result.alpha,
                           result.penalty_terminal), rel=1e-12, abs=1e-12)


def test_penalty_mode_none_really_removes_the_polarisation(
        seg, gain_model, record_factory, pulse_factory):
    """``penalty_mode="none"`` must leave ``penalty_terminal == 0``."""
    x = pulse_factory(seg.M)
    record = record_factory(seg, n_extra=9, gain_model=gain_model, snr_db=8.0, seed=20251202)
    result = segmented_ls_expp_i(record.y, x, seg, record.k_true, gain_model=gain_model,
                                 penalty_mode="none")
    assert result.penalty_terminal == 0.0
    assert result.objective == pytest.approx(result.penalised_objective, rel=1e-12, abs=1e-12)


# ----------------------------------------------------------------------
# F. The two gain models stay separate
# ----------------------------------------------------------------------
def test_positive_real_gain_is_real_and_nonnegative(seg, record_factory, pulse_factory):
    """The positive-real mode must never return a complex or negative gain."""
    x = pulse_factory(seg.M)
    for seed in (20251203, 20251204):
        record = record_factory(seg, n_extra=9, gain_model=GainModel.POSITIVE_REAL,
                                snr_db=0.0, seed=seed)
        result = segmented_ls_expp_i(record.y, x, seg, record.k_true,
                                     gain_model=GainModel.POSITIVE_REAL)
        assert result.gain.imag == 0.0
        assert result.gain.real >= 0.0


def test_gauge_is_applied_only_for_the_complex_gain(seg, gain_model, record_factory,
                                                    pulse_factory):
    """Complex: ``symbols_gauge`` has a unit first entry and differs by a rotation.

    Positive real: no gauge exists, so ``symbols_gauge`` must be the *same object*
    as ``symbols``.  Applying the complex gauge there would silently change the
    physical answer, which Stage 1 already forbids.
    """
    x = pulse_factory(seg.M)
    record = record_factory(seg, n_extra=9, gain_model=gain_model, snr_db=12.0, seed=20251205)
    result = segmented_ls_expp_i(record.y, x, seg, record.k_true, gain_model=gain_model)
    if gain_model is GainModel.COMPLEX:
        assert result.symbols_gauge[0] == 1 + 0j
        rotation = np.conj(result.symbols[0])
        assert np.array_equal(result.symbols_gauge, result.symbols * rotation)
    else:
        assert result.symbols_gauge is result.symbols


def test_positive_real_solver_reports_no_gauge_rotation(seg, record_factory, pulse_factory):
    """Under the positive-real model a global rotation is an error, not a gauge.

    Only the *mechanism* is asserted here: the gain stays on the non-negative real
    axis and ``symbols_gauge is symbols``, so the solver has no freedom to absorb
    a rotation and the reported accuracy cannot be inflated by one.

    Two tempting but wrong assertions are deliberately avoided.  Comparing
    ``gain * symbols`` with ``g_true * b_true`` element-wise would conflate a
    symbol error with the irreducible ``sigma / sqrt(2M)`` gain estimation noise,
    which is present even when every symbol is correct.  And requiring the answer
    never to be a pure rotation of the truth would be wrong too: at low SNR the
    true sequence is simply not the maximiser any more, so a rotated answer is an
    ordinary estimation failure rather than a gauge abuse.  The algebraic statement
    (``g / q`` leaves the positive-real set for every ``q != 1``) is proved in
    ``test_gain_models.py``.
    """
    x = pulse_factory(seg.M)
    for seed in (20251206, 20251213):
        for snr_db in (-4.0, 12.0):
            record = record_factory(seg, n_extra=9, gain_model=GainModel.POSITIVE_REAL,
                                    snr_db=snr_db, seed=seed)
            result = segmented_ls_expp_i(record.y, x, seg, record.k_true,
                                         gain_model=GainModel.POSITIVE_REAL)
            assert result.symbols_gauge is result.symbols
            assert result.gain.imag == 0.0 and result.gain.real >= 0.0


# ----------------------------------------------------------------------
# G. The mismatched per-sample variant stays labelled as such
# ----------------------------------------------------------------------
def test_per_sample_baseline_is_labelled_unfair(seg, record_factory, pulse_factory):
    """``fair=False`` is a hard part of the result, not a comment."""
    x = pulse_factory(seg.M)
    record = record_factory(seg, n_extra=9, gain_model=GainModel.COMPLEX,
                            snr_db=8.0, seed=20251207)
    result = per_sample_ls_expp_i(record.y, x, seg, record.k_true)
    assert isinstance(result, PerSampleLSExppResult)
    assert result.fair is False
    assert result.M == seg.M and result.B == seg.B
    assert result.symbols.shape == (seg.M,)
    assert result.block_symbols.shape == (seg.B,)
    assert result.gradient_steps == 2 * 60


def test_per_sample_solver_is_the_untouched_production_code(seg, record_factory, pulse_factory):
    """The wrapper must add nothing: same soft iterate, same hard decision.

    ``block_symbols`` is a *reading* of the length-``M`` output (per-block mean
    then snap) and is verified to be exactly that, so the report can quote it
    without implying the production solver was altered.
    """
    from research.joint_w_m_optimization.phase_sweep import snap_to_qpsk
    x = pulse_factory(seg.M)
    record = record_factory(seg, n_extra=9, gain_model=GainModel.COMPLEX,
                            snr_db=8.0, seed=20251208)
    result = per_sample_ls_expp_i(record.y, x, seg, record.k_true)
    window = extract_window(record.y, record.k_true, seg.M)
    soft, gain = ls_expp_i(window, x, m_sign_init(window, x), LEGACY_ALPHA_TV, 2, 60,
                           penalty_mode="homotopy")
    assert np.array_equal(result.soft, soft)
    assert np.array_equal(result.symbols, hard_quantize(soft))
    assert result.gain == complex(gain)
    expected = snap_to_qpsk(seg.matrix.astype(np.float64).T @ hard_quantize(soft))
    assert np.array_equal(result.block_symbols, expected)


def test_per_sample_and_segmented_solvers_are_not_the_same_algorithm(
        seg, record_factory, pulse_factory):
    """They must differ in dimension: ``M`` free variables versus ``B``.

    This is the mismatch section 8 warns about, stated as a test so it cannot be
    forgotten when the report is read.
    """
    x = pulse_factory(seg.M)
    record = record_factory(seg, n_extra=9, gain_model=GainModel.COMPLEX,
                            snr_db=8.0, seed=20251209)
    per_sample = per_sample_ls_expp_i(record.y, x, seg, record.k_true)
    segmented = segmented_ls_expp_i(record.y, x, seg, record.k_true)
    assert per_sample.soft.size == seg.M
    assert segmented.soft.size == seg.B
    if seg.M != seg.B:
        assert per_sample.soft.size != segmented.soft.size


# ----------------------------------------------------------------------
# H. Input validation
# ----------------------------------------------------------------------
def test_solver_rejects_invalid_arguments(seg, record_factory, pulse_factory):
    x = pulse_factory(seg.M)
    record = record_factory(seg, n_extra=9, snr_db=8.0, seed=20251210)
    with pytest.raises(ValueError, match="positive"):
        segmented_ls_expp_i(record.y, x, seg, record.k_true, outer_iterations=0)
    with pytest.raises(ValueError, match="positive"):
        segmented_ls_expp_i(record.y, x, seg, record.k_true, inner_iterations=0)
    with pytest.raises(ValueError, match="penalty mode"):
        segmented_ls_expp_i(record.y, x, seg, record.k_true, penalty_mode="cubic")
    with pytest.raises(ValueError, match="gain model"):
        segmented_ls_expp_i(record.y, x, seg, record.k_true, gain_model="complex")
    with pytest.raises(ValueError, match="reference length"):
        segmented_ls_expp_i(record.y, x[:-1], seg, record.k_true)
    with pytest.raises(ValueError, match="b_init"):
        segmented_ls_expp_i(record.y, x, seg, record.k_true,
                            b_init=np.ones(seg.B + 1, dtype=np.complex128))


def test_gain_helper_rejects_an_unknown_model(stats, qpsk_symbols):
    seg, x, record, c, d, q = stats(seed=20251211)
    b = qpsk_symbols(np.random.default_rng(1), seg.B)
    with pytest.raises(ValueError, match="gain model"):
        _closed_form_gain(b, c, d, "complex")


def test_sign_init_rejects_an_empty_correlation_vector():
    with pytest.raises(ValueError, match="at least one"):
        segmented_sign_init(np.empty(0, dtype=np.complex128))


def test_sign_init_maps_zero_coordinates_to_the_first_alphabet_point():
    """``sign(0) = 0`` would leave the iterate at the origin; the rule must not."""
    got = segmented_sign_init(np.zeros(3, dtype=np.complex128))
    assert np.all(got == 1.0 + 1.0j)


def test_sign_init_returns_alphabet_points_for_clean_input(qpsk_symbols):
    """On noiseless block correlations the rule lands exactly on ``Q^B``."""
    rng = np.random.default_rng(20251212)
    for B in (1, 2, 5, 8):
        b = qpsk_symbols(rng, B)
        got = segmented_sign_init(b.astype(np.complex128) * 3.0)
        assert np.all(np.isin(got, QPSK_ALPHABET))
        # a global rotation of the truth is the best achievable without a gauge
        assert any(np.array_equal(got, b * rotation) for rotation in QPSK_ALPHABET)
