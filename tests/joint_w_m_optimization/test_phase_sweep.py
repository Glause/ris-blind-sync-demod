"""Stage 1 section 7.3 -- exact QPSK phase sweep correctness tests.

The sweep claims to solve

    max_{b in Q^B} |b^H c| = max_{phi in [0, pi/2)} psi_c(phi),
    psi_c(phi) = sum_r max(|Re(e^{-j phi} c_r)|, |Im(e^{-j phi} c_r)|)

**exactly**, by enumerating the finite event set at which a component switches
branch, and maximising the resulting piecewise sinusoid ``A cos phi + B sin phi``
on each interval.  The reference used throughout is brute-force enumeration of
all ``4^B`` sequences, which shares no code path with the sweep.

Per the task brief, if the sweep and brute force disagree the *mathematics or the
implementation* is fixed -- the brute-force reference is never adjusted.

Verified relations (all exact to double precision unless stated):
    value                = max_b |b^H c|                       (vs brute force)
    |symbols^H c|        = value                               (attainability)
    |inner|              = value
    Re(e^{-j phi} inner) = psi_c(phi)                           (recovery phase)
    psi_c(arg inner)     = value = max_phi psi_c(phi)           (true maximiser)
    psi_c(phi + pi/2)    = psi_c(phi)                           (four-fold symmetry)
    psi_c|_interval      = A cos phi + B sin phi                 (piecewise sinusoid)

Note ``phi`` is the *recovery* phase and need not equal ``arg(inner)``; see the
``PhaseSweepResult`` docstring.  No test here relies on ``inner = value e^{j phi}``.
"""
from __future__ import annotations

import numpy as np
import pytest

from research.joint_w_m_optimization.model import QPSK_ALPHABET, random_qpsk_symbols
from research.joint_w_m_optimization.phase_sweep import (
    HALF_PI,
    apply_gauge,
    brute_force_max_positive_real,
    brute_force_max_qpsk_magnitude,
    brute_force_optimal_set,
    component_coefficients,
    exact_phase_sweep,
    interval_coefficients,
    max_positive_real,
    objective,
    recover_symbols,
    snap_to_qpsk,
    switch_points,
    switch_points_with_owners,
)

#: Task brief tolerance: |J_sweep - J_brute| < 1e-9, normalised by scale.
TOL = 1e-9


def scale_of(c: np.ndarray) -> float:
    """Normalisation for the absolute tolerance: ``||c||_1`` is the natural scale."""
    return max(1.0, float(np.abs(c).sum()))


# ----------------------------------------------------------------------
# A. The central claim: sweep == brute force over 4^B
# ----------------------------------------------------------------------
def test_sweep_value_matches_brute_force(seg, seed, correlations):
    """``max_b |b^H c|`` for B = 1..8 against exhaustive enumeration."""
    rng = np.random.default_rng(seed)
    c = correlations(rng, seg.B)
    result = exact_phase_sweep(c)
    brute, _ = brute_force_max_qpsk_magnitude(c)
    assert abs(result.value - brute) <= TOL * scale_of(c)
    # The sweep must never over-report: its value comes from a concrete b.
    assert result.value <= brute + TOL * scale_of(c)


def test_recovered_symbols_attain_the_brute_force_value(seg, seed, correlations):
    """The returned ``b*`` is feasible and reaches the optimal objective."""
    rng = np.random.default_rng(seed)
    c = correlations(rng, seg.B)
    result = exact_phase_sweep(c)
    brute, _ = brute_force_max_qpsk_magnitude(c)
    achieved = abs(np.vdot(result.symbols, c))
    assert abs(achieved - brute) <= TOL * scale_of(c)
    assert abs(achieved - result.value) <= TOL * scale_of(c)
    assert abs(result.inner) == pytest.approx(result.value, rel=1e-12, abs=1e-12)
    # Every returned symbol really is in the QPSK alphabet.
    for s in result.symbols:
        assert s in QPSK_ALPHABET


def test_recovered_symbols_are_a_brute_force_optimum(seg, seed, correlations):
    """``b*`` belongs to the exhaustively computed optimal set (ties allowed)."""
    rng = np.random.default_rng(seed)
    c = correlations(rng, seg.B)
    result = exact_phase_sweep(c)
    optima = brute_force_optimal_set(c, tol=1e-9 * scale_of(c))
    assert optima, "brute force found no optimum"
    assert any(np.allclose(b, result.symbols, rtol=0, atol=1e-12) for b in optima)


def test_upper_bound_is_tight(seg, seed, correlations):
    """The piecewise-sinusoid maximum equals the attainable optimum."""
    rng = np.random.default_rng(seed)
    c = correlations(rng, seg.B)
    result = exact_phase_sweep(c)
    assert abs(result.upper_bound - result.value) <= TOL * scale_of(c)
    # upper_bound really is max_phi psi_c(phi), checked on a fine grid.
    grid = np.linspace(0.0, HALF_PI, 20001)
    grid_max = max(objective(c, float(p)) for p in grid)
    assert result.upper_bound >= grid_max - 1e-6 * scale_of(c)


def test_polish_never_hurts_and_both_modes_are_exact(seg, seed, correlations):
    rng = np.random.default_rng(seed)
    c = correlations(rng, seg.B)
    brute, _ = brute_force_max_qpsk_magnitude(c)
    with_polish = exact_phase_sweep(c, polish=True)
    without = exact_phase_sweep(c, polish=False)
    assert with_polish.value + TOL * scale_of(c) >= without.value
    assert abs(with_polish.value - brute) <= TOL * scale_of(c)
    assert abs(without.value - brute) <= 1e-7 * scale_of(c)


# ----------------------------------------------------------------------
# B. Exact algebraic relations of the returned fields
# ----------------------------------------------------------------------
def test_inner_and_phase_relations(seg, seed, correlations):
    rng = np.random.default_rng(seed)
    c = correlations(rng, seg.B)
    r = exact_phase_sweep(c)
    brute, _ = brute_force_max_qpsk_magnitude(c)
    # |inner| = value, and the recovery phase reproduces psi_c exactly.
    assert abs(abs(r.inner) - r.value) <= TOL * scale_of(c)
    assert abs(np.real(np.exp(-1j * r.phi) * r.inner) - objective(c, r.phi)) <= TOL * scale_of(c)
    # arg(inner) is a genuine maximiser of the piecewise sinusoid.
    assert abs(objective(c, float(np.angle(r.inner))) - brute) <= TOL * scale_of(c)
    assert -1e-15 <= r.phi <= HALF_PI + 1e-15


def test_objective_has_period_pi_over_two(seg, seed, correlations):
    """Four-fold rotational symmetry of QPSK makes ``psi_c`` pi/2-periodic."""
    rng = np.random.default_rng(seed)
    c = correlations(rng, seg.B)
    for phi in np.linspace(0.0, 2.0 * np.pi, 25):
        assert abs(objective(c, float(phi) + HALF_PI) - objective(c, float(phi))) \
            <= TOL * scale_of(c)


def test_objective_is_the_branchwise_maximum(seg, seed, correlations):
    """``psi_c(phi) = sum_r max(|Re z_r|, |Im z_r|)`` with ``z = e^{-j phi} c``."""
    rng = np.random.default_rng(seed)
    c = correlations(rng, seg.B)
    for phi in (0.0, 0.137, HALF_PI / 2, HALF_PI - 1e-9):
        z = c * np.exp(-1j * phi)
        manual = float(np.sum(np.maximum(np.abs(z.real), np.abs(z.imag))))
        assert objective(c, phi) == pytest.approx(manual, rel=1e-12, abs=1e-12)


def test_recover_symbols_selects_the_winning_branch(seg, seed, correlations):
    """``recover_symbols`` realises ``psi_c``: ``Re(e^{-j phi} b^H c) = psi_c(phi)``."""
    rng = np.random.default_rng(seed)
    c = correlations(rng, seg.B)
    for phi in (0.0, 0.29, 0.61, HALF_PI / 2, float(HALF_PI)):
        b = recover_symbols(c, phi)
        assert abs(np.real(np.exp(-1j * phi) * np.vdot(b, c)) - objective(c, phi)) \
            <= TOL * scale_of(c)
        for s in b:
            assert s in QPSK_ALPHABET


# ----------------------------------------------------------------------
# C. Piecewise-sinusoid structure and the event set
# ----------------------------------------------------------------------
def test_objective_is_exactly_a_sinusoid_between_events(seg, seed, correlations):
    """On each open interval between events ``psi_c = A cos phi + B sin phi``.

    This is the assertion that would fail if the incremental coefficient update
    skipped a boundary: a single mis-updated component makes the sinusoid wrong
    on *every* later interval.
    """
    rng = np.random.default_rng(seed)
    c = correlations(rng, seg.B)
    events, _ = switch_points_with_owners(c)
    interior = np.unique(events[events > 0.0])
    boundaries = np.concatenate(([0.0], interior, [HALF_PI]))
    checked = 0
    for lo, hi in zip(boundaries[:-1], boundaries[1:]):
        if hi <= lo:
            continue
        a_coef, b_coef = interval_coefficients(c, 0.5 * (lo + hi))
        for phi in np.linspace(lo, hi, 11):
            predicted = a_coef * np.cos(phi) + b_coef * np.sin(phi)
            assert abs(objective(c, float(phi)) - predicted) <= TOL * scale_of(c)
            checked += 1
    assert checked > 0
    # (The stationary point of a given interval is checked separately in
    # test_stationary_point_is_the_interval_maximum, where it is only asserted
    # when atan2(B, A) + 2 pi n actually falls inside that interval.)


def test_interval_coefficients_are_the_sum_of_component_coefficients(seg, seed, correlations):
    rng = np.random.default_rng(seed)
    c = correlations(rng, seg.B)
    events, _ = switch_points_with_owners(c)
    interior = np.unique(events[events > 0.0])
    boundaries = np.concatenate(([0.0], interior, [HALF_PI]))
    for lo, hi in zip(boundaries[:-1], boundaries[1:]):
        if hi <= lo:
            continue
        mid = 0.5 * (lo + hi)
        per_component = component_coefficients(c, mid)
        assert interval_coefficients(c, mid) == pytest.approx(
            (float(per_component[0].sum()), float(per_component[1].sum())), rel=1e-12, abs=1e-12)


def test_stationary_point_is_the_interval_maximum(seg, seed, correlations):
    """``psi_0 = atan2(B, A)`` maximises ``A cos phi + B sin phi`` at ``hypot(A, B)``."""
    rng = np.random.default_rng(seed)
    c = correlations(rng, seg.B)
    events, _ = switch_points_with_owners(c)
    interior = np.unique(events[events > 0.0])
    boundaries = np.concatenate(([0.0], interior, [HALF_PI]))
    for lo, hi in zip(boundaries[:-1], boundaries[1:]):
        if hi <= lo:
            continue
        a_coef, b_coef = interval_coefficients(c, 0.5 * (lo + hi))
        amplitude = float(np.hypot(a_coef, b_coef))
        for shift in (-2.0 * np.pi, 0.0, 2.0 * np.pi):
            psi_0 = float(np.arctan2(b_coef, a_coef)) + shift
            if lo <= psi_0 <= hi:
                assert abs(objective(c, psi_0) - amplitude) <= TOL * scale_of(c)
                # No interior point of the interval beats the stationary value.
                grid = np.linspace(lo, hi, 51)
                assert amplitude + TOL * scale_of(c) >= max(objective(c, float(p)) for p in grid)


def test_switch_points_lie_in_the_principal_interval_and_are_sorted(seg, seed, correlations):
    rng = np.random.default_rng(seed)
    c = correlations(rng, seg.B)
    events = switch_points(c)
    assert np.all(events >= 0.0) and np.all(events < HALF_PI + 1e-15)
    assert np.all(np.diff(events) >= 0.0)
    events2, owners = switch_points_with_owners(c)
    assert np.array_equal(events, events2)
    assert owners.size == int(np.count_nonzero(np.abs(c) > 0.0))
    assert len(set(owners.tolist())) == owners.size, "each component owns one event"


def test_each_nonzero_component_contributes_exactly_one_event(seg, seed, correlations):
    """``phi_r = (alpha_r - pi/4) mod (pi/2)`` -- one branch switch per component."""
    rng = np.random.default_rng(seed)
    c = correlations(rng, seg.B)
    events, owners = switch_points_with_owners(c)
    expected = np.mod(np.angle(c) - 0.25 * np.pi, HALF_PI)
    expected = np.where(expected >= HALF_PI, 0.0, expected)
    order = np.argsort(expected, kind="stable")
    assert np.allclose(events, expected[order], rtol=0, atol=1e-12)
    assert np.array_equal(owners, order)


def test_event_and_interval_counts_are_linear_in_B(seg, seed, correlations):
    """Complexity audit: at most one event per nonzero block, hence O(B log B)."""
    rng = np.random.default_rng(seed)
    c = correlations(rng, seg.B)
    r = exact_phase_sweep(c)
    nonzero = int(np.count_nonzero(np.abs(c) > 0.0))
    assert r.n_zero_components == seg.B - nonzero
    assert r.n_events <= nonzero
    assert r.n_intervals == r.n_events + 1
    assert r.n_intervals <= seg.B + 1


def test_zero_components_are_counted_and_do_not_change_the_optimum(seg, seed, correlations):
    rng = np.random.default_rng(seed)
    c = correlations(rng, seg.B)
    zeroed = c.copy()
    n_zero = max(1, seg.B // 3)
    zeroed[:n_zero] = 0.0
    r_full = exact_phase_sweep(zeroed)
    rest = c[n_zero:]
    # For B = 1 every component is zeroed, so the reduced problem is empty and
    # its optimum is 0 by definition.
    r_reduced_value = 0.0 if rest.size == 0 else exact_phase_sweep(rest).value
    assert r_full.n_zero_components == n_zero
    assert abs(r_full.value - r_reduced_value) <= TOL * scale_of(c)
    if rest.size == 0:
        assert r_full.value == 0.0
    # Zero components contribute nothing to psi_c at any phase.
    for phi in (0.0, 0.3, HALF_PI / 2):
        assert abs(objective(zeroed, phi) - objective(rest, phi)) <= TOL * scale_of(c)


def test_all_zero_correlations_are_handled():
    c = np.zeros(5, dtype=np.complex128)
    r = exact_phase_sweep(c)
    assert r.value == 0.0
    assert r.n_zero_components == 5
    assert r.n_events == 0
    brute, _ = brute_force_max_qpsk_magnitude(c)
    assert brute == 0.0


def test_branch_tie_at_an_event_boundary_is_detected():
    """Two components switching at the same phase: a genuine boundary tie."""
    c = np.array([1.0 + 0.0j, 1j])            # both events land on pi/4
    r = exact_phase_sweep(c)
    brute, _ = brute_force_max_qpsk_magnitude(c)
    assert abs(r.value - brute) <= TOL
    assert brute == pytest.approx(2.0, rel=1e-12)
    events, owners = switch_points_with_owners(c)
    assert owners.size == 2
    assert abs(events[1] - events[0]) <= 1e-15, "events must coincide"
    assert r.n_events == 1, "coincident events collapse to one boundary"
    if abs(r.phi - events[0]) <= 1e-12:
        assert r.n_branch_ties >= 1


# ----------------------------------------------------------------------
# D. Non-unique optima, determinism and symmetry
# ----------------------------------------------------------------------
def test_genuine_non_gauge_tie_is_resolved_deterministically():
    """``c = [1, e^{j pi/4}]`` has two optima that are *not* gauge copies.

    ``(1, 1)`` and ``(1, j)`` both attain ``sqrt(2 + sqrt(2))`` and share the
    first symbol, so they differ by more than the global QPSK phase.  The sweep
    must return one of them and must return the same one every time.
    """
    c = np.array([1.0 + 0.0j, np.exp(1j * np.pi / 4)])
    expected = float(np.sqrt(2.0 + np.sqrt(2.0)))
    brute, _ = brute_force_max_qpsk_magnitude(c)
    assert brute == pytest.approx(expected, rel=1e-12)
    optima = brute_force_optimal_set(c, tol=1e-9)
    assert len(optima) == 8                      # 2 gauge-distinct pairs x 4 rotations
    assert len({complex(b[0]) for b in optima}) > 1, "optima must span more than one gauge"
    first = exact_phase_sweep(c)
    assert first.value == pytest.approx(expected, rel=1e-12)
    assert any(np.allclose(b, first.symbols, rtol=0, atol=0) for b in optima)
    for _ in range(5):
        again = exact_phase_sweep(c)
        assert again.value == first.value
        assert np.array_equal(again.symbols, first.symbols)
        assert again.phi == first.phi
    # The interior stationary point of the first interval is the exact maximiser.
    a_coef, b_coef = interval_coefficients(c, 0.5 * (0.0 + np.pi / 4))
    assert float(np.hypot(a_coef, b_coef)) == pytest.approx(expected, rel=1e-12)
    stationary = float(np.arctan2(b_coef, a_coef))
    assert 0.0 < stationary < np.pi / 4, "the maximiser lies strictly inside the interval"
    assert abs(objective(c, stationary) - expected) <= 1e-9


def test_sweep_is_repeatable_on_identical_input(seg, seed, correlations):
    rng = np.random.default_rng(seed)
    c = correlations(rng, seg.B)
    first = exact_phase_sweep(c)
    for _ in range(3):
        again = exact_phase_sweep(c)
        assert again.value == first.value
        assert again.phi == first.phi
        assert np.array_equal(again.symbols, first.symbols)
        assert again.inner == first.inner


def test_global_qpsk_rotation_of_c_preserves_the_value(seg, seed, correlations):
    """``max_b |b^H (q c)| = max_b |b^H c|`` for every ``q in Q``."""
    rng = np.random.default_rng(seed)
    c = correlations(rng, seg.B)
    base = exact_phase_sweep(c).value
    for q in QPSK_ALPHABET:
        rotated = exact_phase_sweep(q * c)
        assert abs(rotated.value - base) <= TOL * scale_of(c)


def test_conjugation_and_scaling_behave_as_theory_predicts(seg, seed, correlations):
    rng = np.random.default_rng(seed)
    c = correlations(rng, seg.B)
    base = exact_phase_sweep(c).value
    # Q is closed under conjugation, so max_b |b^H conj(c)| = max_b |b^H c|.
    assert abs(exact_phase_sweep(np.conj(c)).value - base) <= TOL * scale_of(c)
    for factor in (0.5, 3.25):
        assert abs(exact_phase_sweep(factor * c).value - factor * base) <= TOL * scale_of(c)


def test_single_block_value_is_the_modulus():
    """For ``B = 1`` every ``b in Q`` gives ``|b^H c| = |c_0|``, so the value is ``|c_0|``.

    The branch maximum ``max(|Re c_0|, |Im c_0|)`` is instead the answer of the
    *positive-real* gain model, which cannot rotate ``c`` -- the two models must
    not be conflated (task brief section 5).
    """
    for c0 in (1 + 0j, 0.3 - 0.7j, -2 + 5j, 1e-8 * np.exp(1j * 1.1)):
        c = np.array([c0])
        r = exact_phase_sweep(c)
        brute, _ = brute_force_max_qpsk_magnitude(c)
        assert abs(r.value - brute) <= TOL * max(1.0, abs(c0))
        assert r.value == pytest.approx(abs(c0), rel=1e-12)
        # Positive-real gain: no rotation available, so only the branch max.
        pr = max_positive_real(c)
        brute_pr, _ = brute_force_max_positive_real(c)
        assert abs(pr.value - brute_pr) <= TOL * max(1.0, abs(c0))
        assert pr.value == pytest.approx(max(abs(c0.real), abs(c0.imag), 0.0), rel=1e-12)
        assert pr.value <= r.value + TOL * max(1.0, abs(c0))


# ----------------------------------------------------------------------
# E. Gauge handling (complex gain only)
# ----------------------------------------------------------------------
def test_gauge_forces_the_first_symbol_to_one(seg, seed, correlations):
    rng = np.random.default_rng(seed)
    c = correlations(rng, seg.B)
    r = exact_phase_sweep(c)
    assert r.symbols_gauge[0] == 1 + 0j
    assert r.gauge_rotation == complex(np.conj(r.symbols[0]))
    assert np.allclose(r.symbols_gauge, r.gauge_rotation * r.symbols, rtol=0, atol=1e-12)
    # Gauging is a pure rotation: the attainable objective is unchanged.
    assert abs(np.vdot(r.symbols_gauge, r.gauge_rotation * c)) == \
        pytest.approx(abs(np.vdot(r.symbols, c)), rel=1e-12)


def test_gauge_preserves_the_gain_times_symbols_product(seg, seed, correlations):
    """``g_gauge * b_gauge == g * b`` elementwise, so ``g A_k b`` is unchanged."""
    rng = np.random.default_rng(seed)
    c = correlations(rng, seg.B)
    e_x = float(seg.M)
    r = exact_phase_sweep(c)
    g = r.gain(e_x)
    g_gauge = r.gauged_gain(e_x)
    left = g_gauge * r.symbols_gauge
    right = g * r.symbols
    assert np.allclose(left, right, rtol=0, atol=1e-12)
    assert g_gauge == pytest.approx(g * complex(r.symbols[0]), rel=1e-12)


def test_apply_gauge_rotates_the_gain_consistently(seg, seed, qpsk_symbols):
    rng = np.random.default_rng(seed)
    b = qpsk_symbols(rng, seg.B)
    g = complex(rng.normal() + 1j * rng.normal())
    b_gauge, g_gauge = apply_gauge(b, g)
    assert b_gauge[0] == 1 + 0j
    assert np.allclose(g_gauge * b_gauge, g * b, rtol=0, atol=1e-12)
    b_only, none_gain = apply_gauge(b, None)
    assert none_gain is None
    assert np.array_equal(b_only, b_gauge)


def test_global_phase_rotation_is_not_counted_as_a_symbol_error(seg, seed, qpsk_symbols):
    """The truth is only defined up to ``b -> q b``; comparison must quotient it out."""
    rng = np.random.default_rng(seed)
    b_true = qpsk_symbols(rng, seg.B)
    # Noiseless matched filter: take c_r = b_r * E_x, so that
    # b_true^H c = E_x * sum_r conj(b_r) b_r = B * E_x, and every maximiser is
    # a global rotation of b_true (all relative phases must align).
    c = b_true * float(seg.M)
    r = exact_phase_sweep(c)
    assert r.value == pytest.approx(float(seg.B * seg.M), rel=1e-12)
    q = complex(np.conj(b_true[0]))
    assert np.allclose(r.symbols_gauge, q * b_true, rtol=0, atol=1e-12)
    # Up to the gauge the recovery is exactly the transmitted sequence.
    assert np.allclose(r.symbols_gauge, apply_gauge(b_true)[0], rtol=0, atol=1e-12)


# ----------------------------------------------------------------------
# F. Numerical robustness
# ----------------------------------------------------------------------
@pytest.mark.parametrize("factor", [1e-8, 1e-4, 1.0, 1e4, 1e8])
def test_extreme_scaling_stays_exact(seg, factor):
    rng = np.random.default_rng(20251120)
    c = factor * (rng.normal(size=seg.B) + 1j * rng.normal(size=seg.B))
    r = exact_phase_sweep(c)
    brute, _ = brute_force_max_qpsk_magnitude(c)
    assert abs(r.value - brute) <= TOL * max(1.0, float(np.abs(c).sum()))


def test_nearly_coincident_events_do_not_break_the_sweep(seg):
    """Events separated by ~1e-13 stress the interval bookkeeping."""
    rng = np.random.default_rng(20251121)
    alpha = rng.uniform(0.0, 2.0 * np.pi, size=seg.B)
    alpha[1:] = alpha[0] + 1e-13 * np.arange(seg.B - 1)
    c = np.exp(1j * alpha)
    r = exact_phase_sweep(c)
    brute, _ = brute_force_max_qpsk_magnitude(c)
    assert abs(r.value - brute) <= TOL * scale_of(c)


def test_identical_components_collapse_to_a_single_event():
    """Maximally degenerate: every component switches at the same phase."""
    c = np.ones(9, dtype=np.complex128)
    r = exact_phase_sweep(c)
    brute, _ = brute_force_max_qpsk_magnitude(c)
    assert brute == pytest.approx(9.0, rel=1e-12)
    assert abs(r.value - brute) <= TOL
    assert r.n_events == 1
    assert r.n_intervals == 2
    assert np.all(r.symbols == r.symbols[0])


def test_widely_spread_magnitudes_are_handled():
    """A dominant block plus near-zero blocks: branch choices must not be lost."""
    c = np.array([1e6, 1e-6 * np.exp(1j * 0.3), 1e-6 * np.exp(1j * 2.0), 1.0 + 1.0j])
    r = exact_phase_sweep(c)
    brute, _ = brute_force_max_qpsk_magnitude(c)
    assert abs(r.value - brute) <= TOL * scale_of(c)


# ----------------------------------------------------------------------
# G. snap_to_qpsk helper
# ----------------------------------------------------------------------
def test_snap_to_qpsk_projects_to_the_nearest_alphabet_point():
    rng = np.random.default_rng(20251122)
    values = (rng.normal(size=64) + 1j * rng.normal(size=64))
    snapped = snap_to_qpsk(values)
    assert all(s in QPSK_ALPHABET for s in snapped)
    distances = np.abs(values[:, None] - QPSK_ALPHABET[None, :])
    assert np.array_equal(snapped, QPSK_ALPHABET[np.argmin(distances, axis=1)])
    # Exact alphabet points are fixed points of the projection.
    assert np.array_equal(snap_to_qpsk(QPSK_ALPHABET), QPSK_ALPHABET)


# ----------------------------------------------------------------------
# H. Positive-real gain (separate model, no gauge)
# ----------------------------------------------------------------------
def test_positive_real_matches_brute_force(seg, seed, correlations):
    rng = np.random.default_rng(seed)
    c = correlations(rng, seg.B)
    got = max_positive_real(c)
    brute, b_brute = brute_force_max_positive_real(c)
    assert abs(got.value - brute) <= TOL * scale_of(c)
    assert np.allclose(got.symbols, b_brute, rtol=0, atol=1e-12)
    assert float(np.real(np.vdot(got.symbols, c))) >= -TOL * scale_of(c)


def test_positive_real_value_is_the_objective_at_zero_phase(seg, seed, correlations):
    """``max_b [Re(b^H c)]_+ = psi_c(0)`` because the real axis needs no rotation."""
    rng = np.random.default_rng(seed)
    c = correlations(rng, seg.B)
    got = max_positive_real(c)
    assert got.value == pytest.approx(objective(c, 0.0), rel=1e-12, abs=1e-12)


def test_positive_real_never_beats_the_complex_gain(seg, seed, correlations):
    rng = np.random.default_rng(seed)
    c = correlations(rng, seg.B)
    assert max_positive_real(c).value <= exact_phase_sweep(c).value + TOL * scale_of(c)


def test_positive_real_is_not_gauged(seg, seed, correlations):
    """The positive-real constraint breaks the gauge freedom: no rotation applied."""
    rng = np.random.default_rng(seed)
    c = correlations(rng, seg.B)
    got = max_positive_real(c)
    # Rotating c by j changes the positive-real optimum, which is exactly why
    # the two gain models must not share a gauge convention.
    rotated = max_positive_real(1j * c)
    assert float(np.real(np.vdot(got.symbols, c))) >= -TOL * scale_of(c)
    assert float(np.real(np.vdot(rotated.symbols, 1j * c))) >= -TOL * scale_of(c)
    assert not hasattr(got, "gauge_rotation")
