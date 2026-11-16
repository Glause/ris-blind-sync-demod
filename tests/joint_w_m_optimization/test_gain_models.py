"""Stage 1 sections 7.5 / 5 / 6 -- gain models, soft window, alpha prior.

Scope is deliberately narrow, exactly as the task brief requires:

* **7.5 soft-window sanity check only.**  ``A(u) = sum_k u_k A_k`` must reduce
  to the hard physical design matrix ``A_k`` at the vertex ``u = e_k``.  No
  W-m majorisation-minimisation is implemented or tested here.
* **5 two gain models, never pooled.**  The complex gain and the positive-real
  gain are different statistical models with different optima, different gauge
  freedom and different estimator variance.  Every assertion below is made per
  model and the model label is carried through the returned dictionaries.
* **6 alpha is a phase-transition prior, not a physical parameter.**  The
  identity ``||D_M S b||^2 = ||D_b b||^2`` is verified for arbitrary (unequal)
  block lengths, the QPSK cost table ``{0, 2, 4}`` and the Gibbs weights
  ``{1, e^{-alpha}, e^{-2 alpha}}`` are checked, ``alpha = 0`` is asserted to be
  the ML main model, and the ``alpha > 0`` grid+DP solver is *measured* to be a
  heuristic rather than trusted because its docstring says so.

Two honesty properties are asserted rather than assumed:

1. ``grid_dp_map`` never reports a value above the exact ``brute_force_map``
   optimum, and the value it reports is attained by the symbols it returns.
2. On a contiguous, unselected seed range ``grid_dp_map`` genuinely falls short
   of the exact MAP optimum, so ``exact=False`` is a true statement and the
   ``alpha > 0`` results must never be presented as globally optimal.
"""
from __future__ import annotations

import inspect
import itertools

import numpy as np
import pytest

from research.joint_w_m_optimization.exact_ml import (
    exact_ml_full_window,
    solve_window,
    window_explained_energy,
)
from research.joint_w_m_optimization.model import (
    GainModel,
    QPSK_ALPHABET,
    embed_window,
    num_legal_windows,
    pulse_design_matrix,
    pulse_energy,
)
from research.joint_w_m_optimization.phase_sweep import (
    brute_force_max_positive_real,
    exact_phase_sweep,
    max_positive_real,
    objective,
    recover_symbols,
)
from research.joint_w_m_optimization.prior_alpha import (
    ALPHA_MAIN_MODEL,
    LEGACY_ALPHA_TV,
    alpha_zero_dp_matches_sweep,
    brute_force_map,
    dp_fixed_phase,
    gibbs_transition_weights,
    grid_dp_map,
    penalised_objective,
    sampled_difference_identity,
    transition_cost,
    transition_cost_table,
    transition_matrix,
)
from research.joint_w_m_optimization.profile_likelihood import explained_energy
from research.joint_w_m_optimization.segmentation import Segmentation
from research.joint_w_m_optimization.validation import (
    check_wirtinger_gradient,
    environment_snapshot,
    explained_energy_matches_dense,
    gauge_invariance_check,
    soft_window_apply,
    soft_window_design,
    soft_window_mapping_check,
    verify_quadratic_form_identity,
)

TOL = 1e-9

#: ``grid_dp_map`` / ``brute_force_map`` cost ``O(4^B)``, so the exhaustive
#: alpha-prior comparisons stay at ``B <= 5``.  Configurations are the same
#: unequal / equal / length-1 families used elsewhere in the suite.
SMALL_CONFIGS: tuple[tuple[int, ...], ...] = (
    (7,),                   # B = 1: no transitions exist at all
    (4, 5),                 # B = 2, unequal
    (3, 3, 3),              # B = 3, equal
    (5, 2, 6, 3),           # B = 4, unequal
    (2, 2, 2, 2, 2),        # B = 5, equal
)

ALPHA_LEVELS: tuple[float, ...] = (0.5, 2.0, LEGACY_ALPHA_TV)
PHI_LEVELS: tuple[float, ...] = (0.0, 0.29, 0.25 * np.pi, 1.1)


@pytest.fixture(params=SMALL_CONFIGS,
                ids=lambda c: f"B{len(c)}_M{sum(c)}_{'eq' if len(set(c)) == 1 else 'uneq'}")
def small_seg(request) -> Segmentation:
    """Block configurations small enough for exhaustive ``4^B`` alpha-prior MAP."""
    return Segmentation.from_lengths(request.param)


def scale_of(c: np.ndarray) -> float:
    """Normalisation for absolute tolerances: ``||c||_1`` is the natural scale."""
    return max(1.0, float(np.abs(c).sum()))


def linearised_reference(c: np.ndarray, phi: float, alpha: float):
    """Exhaustive ``max_b Re(e^{-j phi} b^H c) - (alpha/2)||D_b b||^2``.

    Shares no code path with :func:`dp_fixed_phase`; enumerates all ``4^B``.
    """
    best_value = -np.inf
    best_b = None
    for indices in itertools.product(range(QPSK_ALPHABET.size), repeat=c.size):
        b = QPSK_ALPHABET[list(indices)]
        value = float(np.real(np.exp(-1j * phi) * np.vdot(b, c))) \
            - 0.5 * float(alpha) * transition_cost(b)
        if value > best_value:
            best_value, best_b = value, b
    return best_value, best_b


# ----------------------------------------------------------------------
# A. Section 7.5 -- soft-window mapping sanity check
# ----------------------------------------------------------------------
def test_soft_window_map_recovers_the_hard_design_matrix_bit_exactly(seg, pulse_factory):
    """``A(e_k) == A_k`` for every legal window start, with zero floating error.

    Convolution with a unit vector copies samples without arithmetic, so the
    agreement must be *bit* exact -- anything else would mean the soft-window
    map is not a faithful generalisation of the physical window.
    """
    x = pulse_factory(seg.M)
    n_len = seg.M + 5
    report = soft_window_mapping_check(x, seg, n_len)
    assert report["n_checked"] == num_legal_windows(n_len, seg.M)
    assert report["max_abs_diff"] == 0.0
    assert report["n_bit_exact"] == report["n_checked"]
    assert report["all_exact"] is True

    # Independent re-derivation from the definition A(u) = sum_k u_k A_k.
    n_windows = num_legal_windows(n_len, seg.M)
    for k in (0, n_windows // 2, n_windows - 1):
        u = np.zeros(n_windows, dtype=np.float64)
        u[k] = 1.0
        a_soft = soft_window_design(u, x, seg, n_len)
        a_sum = np.zeros((n_len, seg.B), dtype=np.complex128)
        for j in range(n_windows):
            a_sum += u[j] * pulse_design_matrix(x, seg, n_len, j)
        a_hard = pulse_design_matrix(x, seg, n_len, k)
        assert a_soft.shape == (n_len, seg.B)
        assert np.array_equal(a_soft, a_sum)
        assert np.array_equal(a_soft, a_hard)


def test_soft_window_vertex_reproduces_the_embedded_pulse_exactly(seg, pulse_factory, qpsk_symbols):
    """``A(e_k) b == P_k (x odot S b)`` -- matrix form equals sample embedding."""
    rng = np.random.default_rng(20251114)
    x = pulse_factory(seg.M)
    n_len = seg.M + 4
    b = qpsk_symbols(rng, seg.B)
    n_windows = num_legal_windows(n_len, seg.M)
    for k in range(n_windows):
        u = np.zeros(n_windows, dtype=np.float64)
        u[k] = 1.0
        via_matrix = soft_window_design(u, x, seg, n_len) @ b
        via_embed = embed_window(x * seg.expand(b), n_len, k)
        assert np.array_equal(via_matrix, via_embed)
        assert np.array_equal(pulse_design_matrix(x, seg, n_len, k) @ b, via_embed)


def test_soft_window_map_is_linear_in_u(seg, pulse_factory, seed):
    """``A(u + v) = A(u) + A(v)`` and ``A(lam u) = lam A(u)`` (to round-off)."""
    rng = np.random.default_rng(seed)
    x = pulse_factory(seg.M)
    n_len = seg.M + 6
    n_windows = num_legal_windows(n_len, seg.M)
    u = rng.normal(size=n_windows)
    v = rng.normal(size=n_windows)
    lam = float(rng.normal())
    scale = max(1.0, float(np.max(np.abs(soft_window_design(u, x, seg, n_len)))))
    additive = soft_window_design(u + v, x, seg, n_len) \
        - soft_window_design(u, x, seg, n_len) - soft_window_design(v, x, seg, n_len)
    homogeneous = soft_window_design(lam * u, x, seg, n_len) \
        - lam * soft_window_design(u, x, seg, n_len)
    assert np.max(np.abs(additive)) <= 1e-12 * scale
    assert np.max(np.abs(homogeneous)) <= 1e-12 * scale * max(1.0, abs(lam))


def test_soft_window_apply_has_exactly_n_samples(seg, pulse_factory):
    """``L + M - 1 = N``: the convolution length is the record length, not less."""
    x = pulse_factory(seg.M)
    n_len = seg.M + 7
    n_windows = num_legal_windows(n_len, seg.M)
    u = np.zeros(n_windows)
    u[0] = 1.0
    out = soft_window_apply(u, x, n_len)
    assert out.size == n_len == n_windows + seg.M - 1
    assert np.array_equal(out, embed_window(x, n_len, 0))
    with pytest.raises(ValueError):
        soft_window_apply(u, x, n_len + 1)


def test_soft_window_design_rejects_a_wrong_length_u(seg, pulse_factory):
    x = pulse_factory(seg.M)
    n_len = seg.M + 3
    with pytest.raises(ValueError):
        soft_window_design(np.zeros(num_legal_windows(n_len, seg.M) + 1), x, seg, n_len)


def test_no_soft_window_mm_optimiser_is_implemented():
    """Section 7.5 forbids implementing W-m majorisation-minimisation here.

    Guarded structurally: the research package must expose the mapping and its
    sanity check, and nothing that optimises ``u``.
    """
    import research.joint_w_m_optimization as pkg
    import research.joint_w_m_optimization.validation as validation

    assert hasattr(validation, "soft_window_design")
    assert hasattr(validation, "soft_window_mapping_check")
    exported = set(pkg.__all__) | set(validation.__all__)
    forbidden = {name for name in exported
                 if any(token in name.lower() for token in ("_mm", "majoris", "majoriz",
                                                            "alternating", "optimise_w",
                                                            "optimize_w", "update_u"))}
    assert not forbidden, f"W-m optimisation leaked into Stage 1: {sorted(forbidden)}"


# ----------------------------------------------------------------------
# B. Section 5 -- the two gain models stay separate
# ----------------------------------------------------------------------
def test_positive_real_score_is_the_phi_zero_branch_maximum(seg, seed, correlations):
    """``max_b [Re(b^H c)]_+ = sum_r max(|Re c_r|, |Im c_r|) = psi_c(0)``."""
    rng = np.random.default_rng(seed)
    c = correlations(rng, seg.B)
    got = max_positive_real(c)
    brute, b_brute = brute_force_max_positive_real(c)
    manual = float(np.sum(np.maximum(np.abs(c.real), np.abs(c.imag))))
    assert got.value == pytest.approx(brute, rel=1e-12, abs=1e-12)
    assert got.value == pytest.approx(manual, rel=1e-12, abs=1e-12)
    assert got.value == pytest.approx(objective(c, 0.0), rel=1e-12, abs=1e-12)
    assert abs(np.real(np.vdot(got.symbols, c)) - brute) <= TOL * scale_of(c)
    assert abs(np.real(np.vdot(b_brute, c)) - brute) <= TOL * scale_of(c)
    # The positive-real model has no gauge freedom at all.
    assert not hasattr(got, "gauge_rotation")
    assert not hasattr(got, "phi")


def test_complex_gain_relaxes_the_positive_real_constraint(seg, seed, correlations):
    """``max_b |b^H c| >= max_b [Re(b^H c)]_+``, strictly so for generic ``c``."""
    rng = np.random.default_rng(seed)
    c = correlations(rng, seg.B)
    complex_value = exact_phase_sweep(c).value
    real_value = max_positive_real(c).value
    assert complex_value >= real_value - TOL * scale_of(c)


def test_the_two_gain_models_genuinely_differ_on_generic_data(seed, correlations):
    """Counted over a contiguous seed range, never a hand-picked draw."""
    strict = {GainModel.COMPLEX: 0, GainModel.POSITIVE_REAL: 0}
    n_trials = 20
    seg = Segmentation.from_lengths((5, 2, 6, 3))
    for i in range(n_trials):
        rng = np.random.default_rng(seed + 1000 * i)
        c = correlations(rng, seg.B)
        complex_value = exact_phase_sweep(c).value
        real_value = max_positive_real(c).value
        assert complex_value + TOL * scale_of(c) >= real_value
        strict[GainModel.COMPLEX] += int(complex_value > real_value + TOL * scale_of(c))
    assert strict[GainModel.COMPLEX] >= n_trials - 1, \
        "the complex gain must beat the positive-real one almost surely"


def test_positive_real_gain_never_admits_the_complex_gauge(seg, pulse_factory, qpsk_symbols):
    """Section 5: do not apply the complex-gain gauge to the positive-real model.

    Rotating ``b -> q b`` requires ``g -> g / q`` to leave the reconstruction
    unchanged.  For ``q != 1`` that image is either non-real or negative, i.e.
    outside the positive-real gain set, so the gauge simply does not exist here.
    """
    rng = np.random.default_rng(20251115)
    x = pulse_factory(seg.M)
    n_len = seg.M + 4
    k = min(1, num_legal_windows(n_len, seg.M) - 1)
    b = qpsk_symbols(rng, seg.B)
    g = 2.5                                    # real and strictly positive
    reference = g * embed_window(x * seg.expand(b), n_len, k)
    for q in QPSK_ALPHABET:
        if q == 1 + 0j:
            continue
        rotated_gain = g / q
        assert not (np.isreal(rotated_gain) and rotated_gain.real >= 0.0), \
            f"q={q} maps the positive-real gain back into its own set"
        # Keeping the gain fixed (the only legal positive-real choice) changes
        # the reconstruction, so a phase rotation *is* a symbol error here.
        same_gain = g * embed_window(x * seg.expand(q * b), n_len, k)
        assert not np.allclose(same_gain, reference, rtol=0, atol=1e-12)


def test_explained_energy_is_the_documented_closed_form_per_model(seg, seed, qpsk_symbols):
    """``|b^H c|^2 / E_x`` (complex) vs ``[Re(b^H c)]_+^2 / E_x`` (positive real)."""
    rng = np.random.default_rng(seed)
    x = np.exp(1j * rng.normal(size=seg.M))      # arbitrary unit-modulus pulse
    e_x = pulse_energy(x)
    assert e_x == pytest.approx(float(seg.M), rel=1e-12)
    c = rng.normal(size=seg.B) + 1j * rng.normal(size=seg.B)
    b = qpsk_symbols(rng, seg.B)
    inner = complex(np.vdot(b, c))
    assert explained_energy(b, c, e_x, GainModel.COMPLEX) \
        == pytest.approx(abs(inner) ** 2 / e_x, rel=1e-12)
    assert explained_energy(b, c, e_x, GainModel.POSITIVE_REAL) \
        == pytest.approx(max(inner.real, 0.0) ** 2 / e_x, rel=1e-12)
    with pytest.raises(ValueError):
        explained_energy(b, c, e_x, "not-a-gain-model")


def test_explained_energy_matches_a_dense_recomputation_per_model(seg, gain_model, seed,
                                                                  record_factory):
    """Both models are validated against the dense ``A_k`` path, separately."""
    record = record_factory(seg, n_extra=6, gain_model=gain_model, snr_db=8.0, seed=seed)
    rng = np.random.default_rng(seed + 7)
    b = QPSK_ALPHABET[rng.integers(0, QPSK_ALPHABET.size, size=seg.B)]
    k = record.k_true
    report = explained_energy_matches_dense(record.y, record.x, record.seg, k, b, gain_model)
    assert report["gain_model"] == gain_model.value, "the model label must travel with the number"
    assert report["abs_diff"] <= TOL * max(1.0, abs(report["dense"]))
    assert report["rel_diff"] <= TOL


def test_solve_window_reports_the_model_specific_gain(seg, gain_model, seed, record_factory):
    """Every per-window solution states its model through the gain it returns."""
    record = record_factory(seg, n_extra=5, gain_model=gain_model, snr_db=10.0, seed=seed)
    e_x = pulse_energy(record.x)
    _, ks, solutions = window_explained_energy(
        record.y, record.x, record.seg, gain_model, keep_solutions=True)
    assert solutions is not None and len(solutions) == ks.size
    for i, sol in enumerate(solutions):
        c_k = _c_at(record, int(ks[i]))
        inner = complex(np.vdot(sol.symbols_raw, c_k))
        if gain_model is GainModel.POSITIVE_REAL:
            assert sol.gain.imag == 0.0
            assert sol.gain.real >= 0.0
            assert sol.phi is None
            assert sol.gauge_rotation == 1 + 0j
            assert np.array_equal(sol.symbols, sol.symbols_raw)
            assert sol.gain == pytest.approx(max(inner.real, 0.0) / e_x, rel=1e-12)
            assert sol.explained == pytest.approx(max(inner.real, 0.0) ** 2 / e_x, rel=1e-12)
        else:
            assert sol.phi is not None
            assert sol.gain == pytest.approx(inner / e_x, rel=1e-12)
            assert sol.explained == pytest.approx(abs(inner) ** 2 / e_x, rel=1e-12)
            assert sol.gain_gauged * sol.symbols[0] == pytest.approx(sol.gain * sol.symbols_raw[0],
                                                                    rel=1e-12)
        assert sol.explained >= -TOL * max(1.0, e_x)


def _c_at(record, k: int) -> np.ndarray:
    """Block correlations at window ``k`` (small helper, keeps the test readable)."""
    from research.joint_w_m_optimization.model import block_correlations_at
    return block_correlations_at(record.y, record.x, record.seg, int(k))


def test_exact_ml_result_carries_its_own_gain_model_label(seg, gain_model, seed, record_factory):
    """A result object must never be ambiguous about which model produced it."""
    record = record_factory(seg, n_extra=5, gain_model=gain_model, snr_db=12.0, seed=seed)
    result = exact_ml_full_window(record.y, record.x, record.seg, gain_model, sigma=record.sigma)
    assert result.gain_model is gain_model
    assert result.gain_model.value == gain_model.value
    if gain_model is GainModel.POSITIVE_REAL:
        assert result.gain.imag == 0.0 and result.gain.real >= 0.0
        assert result.gain_gauged == result.gain
        assert result.phi is None
    else:
        assert result.phi is not None
        # The gauge-co-rotated pair reconstructs the same physical signal.
        assert np.allclose(result.gain_gauged * result.symbols,
                           result.gain * result.symbols_raw, rtol=0, atol=1e-12)


# ----------------------------------------------------------------------
# C. Section 4 -- global phase gauge (complex gain only)
# ----------------------------------------------------------------------
def test_global_qpsk_gauge_leaves_the_reconstruction_unchanged(seg, gain_model, seed,
                                                               pulse_factory, qpsk_symbols):
    rng = np.random.default_rng(seed)
    x = pulse_factory(seg.M)
    n_len = seg.M + 4
    k = min(2, num_legal_windows(n_len, seg.M) - 1)
    b = qpsk_symbols(rng, seg.B)
    g = complex(rng.normal() + 1j * rng.normal())
    if gain_model is GainModel.POSITIVE_REAL:
        g = abs(g) + 0.25
    report = gauge_invariance_check(x, seg, n_len, k, b, g)
    tol = 1e-12 * max(1.0, abs(g) * seg.M)
    assert report["max_abs_diff_over_rotations"] <= tol
    assert report["gauge_reconstruction_diff"] <= tol
    assert report["canonical_first_symbol"] == 1 + 0j
    assert report["gauge_rotation"] == complex(np.conj(b[0]))


def test_canonical_gauge_forces_the_first_symbol_to_one(seg, seed, qpsk_symbols):
    """``q = conj(b_0)`` gives ``b_gauge[0] = 1`` and ``g_gauge = g / q = g b_0``."""
    from research.joint_w_m_optimization.phase_sweep import apply_gauge

    rng = np.random.default_rng(seed)
    b = qpsk_symbols(rng, seg.B)
    g = complex(rng.normal() + 1j * rng.normal())
    q = complex(np.conj(b[0]))
    b_gauge, g_gauge = apply_gauge(b, g)
    assert b_gauge[0] == 1 + 0j
    assert np.allclose(b_gauge, q * b, rtol=0, atol=1e-15)
    assert g_gauge == pytest.approx(g / q, rel=1e-12)
    assert g_gauge == pytest.approx(g * b[0], rel=1e-12)
    # The point of co-rotating the gain: the physical product is unchanged.
    assert g_gauge * b_gauge == pytest.approx(g * b, rel=1e-12)
    for s in b_gauge:
        assert s in QPSK_ALPHABET
    # Without a gain argument only the rotated sequence is returned.
    b_only, no_gain = apply_gauge(b)
    assert np.array_equal(b_only, b_gauge)
    assert no_gain is None


# ----------------------------------------------------------------------
# D. Section 3 -- the quadratic-form identity behind the profile likelihood
# ----------------------------------------------------------------------
def test_quadratic_form_identity_holds_for_arbitrary_block_lengths(seg, pulse_factory):
    """``b^H A_k^H A_k b = E_x`` for every unit-modulus ``b``, any block lengths.

    ``A_k^H A_k`` is exactly diagonal with ``d_r = sum_{i in block r} |x_i|^2``;
    the ``d_r`` need **not** be equal when the blocks have different lengths --
    only the unit-modulus weighted sum is fixed, at ``E_x``.
    """
    x = pulse_factory(seg.M)
    n_len = seg.M + 7
    k = min(3, num_legal_windows(n_len, seg.M) - 1)
    report = verify_quadratic_form_identity(x, seg, n_len, k, n_trials=16, seed=20251114)
    assert report["e_x"] == pytest.approx(float(seg.M), rel=1e-12)
    assert report["max_quadratic_form_violation"] <= 1e-12 * report["e_x"]
    assert report["gram_offdiagonal_max"] <= 1e-12
    # |x_i| = 1 for the LFM reference, so the diagonal is exactly the block lengths.
    assert report["gram_diagonal"] == pytest.approx(list(seg.lengths), rel=1e-12, abs=1e-12)
    if len(set(seg.lengths)) > 1:
        assert len(set(round(v, 9) for v in report["gram_diagonal"])) > 1, \
            "unequal blocks must give unequal diagonal entries"


def test_the_gram_matrix_does_not_depend_on_the_window_start(seg, pulse_factory):
    """``P_k^H P_k = I_M`` makes ``A_k^H A_k = S^H X^H X S`` independent of ``k``."""
    x = pulse_factory(seg.M)
    n_len = seg.M + 9
    n_windows = num_legal_windows(n_len, seg.M)
    reference = None
    for k in (0, n_windows // 2, n_windows - 1):
        a_k = pulse_design_matrix(x, seg, n_len, k)
        gram = a_k.conj().T @ a_k
        if reference is None:
            reference = gram
        else:
            assert np.allclose(gram, reference, rtol=0, atol=1e-12)
        # P_k is a partial isometry: A_k^H A_k is unchanged, A_k A_k^H is not.
        assert gram.shape == (seg.B, seg.B)


# ----------------------------------------------------------------------
# E. Section 10 -- conjugation convention and Wirtinger gradients
# ----------------------------------------------------------------------
def test_wirtinger_gradients_match_central_finite_differences(seg, seed, pulse_factory):
    """``df/du_k = 2 Re{r^H g A_k b}`` and ``df/db^* = g^* A(u)^H r``.

    ``f(u, b) = ||y - g A(u) b||^2`` with ``r = g A(u) b - y`` and ``<p, q> = p^H q``.
    ``b`` is an arbitrary complex vector here, not a QPSK point, so every entry
    of the gradient is exercised.
    """
    rng = np.random.default_rng(seed)
    x = pulse_factory(seg.M)
    n_len = seg.M + 5
    n_windows = num_legal_windows(n_len, seg.M)
    u = rng.normal(size=n_windows)
    u /= np.linalg.norm(u)
    b = rng.normal(size=seg.B) + 1j * rng.normal(size=seg.B)
    g = complex(rng.normal() + 1j * rng.normal())
    y = rng.normal(size=n_len) + 1j * rng.normal(size=n_len)

    report = check_wirtinger_gradient(y, x, seg, n_len, u, b, g,
                                      n_directions=6, seed=seed)
    scale = max(1.0, report["grad_u_norm"], report["grad_b_conj_norm"])
    # A wrong gradient would be off by O(scale); 1e-6 * scale is a strict check
    # given that the central-difference round-off floor is ~1e-8 here.
    assert report["max_fd_violation_u"] <= 1e-6 * scale
    assert report["max_fd_violation_b"] <= 1e-6 * scale
    assert report["grad_u_norm"] > 0.0
    assert report["grad_b_conj_norm"] > 0.0


def test_conjugation_convention_is_reproduced_independently(seg, seed, pulse_factory):
    """Re-derive both documented gradients from first principles in the test.

    For a real-valued ``f(b, b^*)`` and a complex direction ``d``,
    ``d/dt f(b + t d)|_0 = 2 Re( (df/db^*)^H d )``; the identity is checked
    against a central difference of ``f`` itself, with ``f`` written out here
    rather than imported.
    """
    rng = np.random.default_rng(seed)
    x = pulse_factory(seg.M)
    n_len = seg.M + 4
    n_windows = num_legal_windows(n_len, seg.M)
    u = rng.normal(size=n_windows)
    b = rng.normal(size=seg.B) + 1j * rng.normal(size=seg.B)
    g = complex(rng.normal() + 1j * rng.normal())
    y = rng.normal(size=n_len) + 1j * rng.normal(size=n_len)

    a_u = soft_window_design(u, x, seg, n_len)

    def f_of(bb: np.ndarray, uu: np.ndarray) -> float:
        a = soft_window_design(uu, x, seg, n_len)
        r = g * (a @ bb) - y
        return float(np.vdot(r, r).real)

    r = g * (a_u @ b) - y
    grad_b_conj = np.conj(g) * (a_u.conj().T @ r)
    grad_u = np.array([2.0 * np.real(np.vdot(
        r, g * (pulse_design_matrix(x, seg, n_len, k) @ b))) for k in range(n_windows)])

    eps = 1e-6
    scale = max(1.0, float(np.linalg.norm(grad_b_conj)), float(np.linalg.norm(grad_u)))
    for _ in range(5):
        d = rng.normal(size=seg.B) + 1j * rng.normal(size=seg.B)
        d /= np.linalg.norm(d)
        fd = (f_of(b + eps * d, u) - f_of(b - eps * d, u)) / (2 * eps)
        assert abs(fd - float(np.real(2.0 * np.vdot(grad_b_conj, d)))) <= 1e-6 * scale

        e = rng.normal(size=n_windows)
        e /= np.linalg.norm(e)
        fd_u = (f_of(b, u + eps * e) - f_of(b, u - eps * e)) / (2 * eps)
        assert abs(fd_u - float(grad_u @ e)) <= 1e-6 * scale


def test_real_coordinate_gradients_follow_from_the_wirtinger_derivative(seg, seed,
                                                                       pulse_factory):
    """``grad_{Re b} f = 2 Re(df/db^*)`` and ``grad_{Im b} f = 2 Im(df/db^*)``."""
    rng = np.random.default_rng(seed)
    x = pulse_factory(seg.M)
    n_len = seg.M + 4
    n_windows = num_legal_windows(n_len, seg.M)
    u = np.zeros(n_windows)
    u[0] = 1.0
    b = rng.normal(size=seg.B) + 1j * rng.normal(size=seg.B)
    g = complex(rng.normal() + 1j * rng.normal())
    y = rng.normal(size=n_len) + 1j * rng.normal(size=n_len)

    a_u = soft_window_design(u, x, seg, n_len)

    def f_of(bb: np.ndarray) -> float:
        r = g * (a_u @ bb) - y
        return float(np.vdot(r, r).real)

    r = g * (a_u @ b) - y
    w = np.conj(g) * (a_u.conj().T @ r)

    eps = 1e-6
    for i in range(seg.B):
        scale = max(1.0, abs(w[i]))
        e_re = np.zeros(seg.B, dtype=np.complex128)
        e_re[i] = 1.0                                    # perturb Re b_i
        fd_real = (f_of(b + eps * e_re) - f_of(b - eps * e_re)) / (2 * eps)
        e_im = np.zeros(seg.B, dtype=np.complex128)
        e_im[i] = 1j                                     # perturb Im b_i
        fd_imag = (f_of(b + eps * e_im) - f_of(b - eps * e_im)) / (2 * eps)
        assert abs(fd_real - 2.0 * w[i].real) <= 1e-6 * scale
        assert abs(fd_imag - 2.0 * w[i].imag) <= 1e-6 * scale


# ----------------------------------------------------------------------
# F. Section 6 -- alpha is a phase-transition prior, not a physical parameter
# ----------------------------------------------------------------------
def test_alpha_policy_constants():
    """The ML main model is ``alpha = 0``; ``6.0`` is a legacy control only."""
    assert ALPHA_MAIN_MODEL == 0.0
    assert LEGACY_ALPHA_TV == 6.0
    assert LEGACY_ALPHA_TV != ALPHA_MAIN_MODEL


def test_the_ml_pipeline_exposes_no_tunable_alpha_knob():
    """Section 6: no result may be improved by adjusting ``alpha``.

    Enforced structurally -- the exact ML path simply has no such parameter.
    """
    from research.joint_w_m_optimization.phase_sweep import exact_phase_sweep as _sweep
    from research.joint_w_m_optimization.phase_sweep import max_positive_real as _pos

    for fn in (exact_ml_full_window, window_explained_energy, solve_window, _sweep, _pos):
        assert "alpha" not in inspect.signature(fn).parameters, \
            f"{fn.__name__} must not accept a tunable alpha: the main model is alpha=0"


def test_sampled_difference_identity_holds_for_arbitrary_block_lengths(seg, qpsk_symbols):
    """``||D_M S b||^2 == ||D_b b||^2`` exactly, for unequal lengths too."""
    rng = np.random.default_rng(20251116)
    b = qpsk_symbols(rng, seg.B)
    report = sampled_difference_identity(seg, b)
    assert report["violation"] == 0.0
    assert report["sampled"] == report["block"]
    assert report["sampled"] == pytest.approx(transition_cost(b), abs=1e-12)
    assert report["lengths"] == list(seg.lengths)
    assert report["M"] == seg.M and report["B"] == seg.B
    # The value is a multiple of 2 and bounded by 4 (B - 1).
    assert report["block"] == pytest.approx(2.0 * round(report["block"] / 2.0), abs=1e-12)
    assert report["block"] <= 4.0 * max(0, seg.B - 1) + 1e-12


def test_transition_penalty_is_independent_of_the_block_lengths(qpsk_symbols):
    """Only the *number* of phase changes matters, never the samples per block."""
    rng = np.random.default_rng(20251117)
    b = qpsk_symbols(rng, 4)
    families = ((3, 3, 3, 3), (5, 2, 6, 3), (1, 8, 2, 5), (7, 7, 7, 7), (12, 1, 1, 4))
    costs = {sampled_difference_identity(Segmentation.from_lengths(fam), b)["sampled"]
             for fam in families}
    assert len(costs) == 1, f"the penalty must not depend on block lengths, got {sorted(costs)}"
    assert costs.pop() == pytest.approx(transition_cost(b), abs=1e-12)


def test_qpsk_transition_cost_table_is_zero_two_four():
    """``|q' - q|^2 = 2 - 2 cos(delta)`` gives 0 / 2 / 4 for 0 / 90 / 180 degrees."""
    table = transition_cost_table()
    assert set(table) == {0, 90, 180, 270}
    assert table[0] == pytest.approx(0.0, abs=1e-12)
    assert table[90] == pytest.approx(2.0, rel=1e-12)
    assert table[180] == pytest.approx(4.0, rel=1e-12)
    assert table[270] == pytest.approx(2.0, rel=1e-12)
    for q in QPSK_ALPHABET:
        for qp in QPSK_ALPHABET:
            delta = int(round(float(np.angle(qp * np.conj(q))) * 180.0 / np.pi)) % 360
            assert table[delta] == pytest.approx(float(abs(qp - q) ** 2), rel=1e-12)


def test_gibbs_transition_weights_are_the_documented_exponentials():
    """``exp(-(alpha/2) * cost)`` yields the Markov weights ``1, e^-a, e^-2a``."""
    for alpha in (0.0, 0.25, 1.0, 2.0, LEGACY_ALPHA_TV):
        weights = gibbs_transition_weights(alpha)
        assert weights[0] == pytest.approx(1.0, rel=1e-12)
        assert weights[90] == pytest.approx(np.exp(-alpha), rel=1e-12)
        assert weights[270] == pytest.approx(weights[90], rel=1e-12)
        assert weights[180] == pytest.approx(np.exp(-2.0 * alpha), rel=1e-12)
        # Monotone in the size of the phase jump.
        if alpha > 0.0:
            assert weights[0] > weights[90] > weights[180]
        else:
            assert weights[0] == weights[90] == weights[180] == 1.0


def test_transition_matrix_is_the_symmetric_pairwise_dp_cost():
    """``T[s', s] = (alpha/2) |Q[s] - Q[s']|^2`` -- circulant, zero diagonal."""
    for alpha in (0.0, 0.5, 2.0, LEGACY_ALPHA_TV):
        table = transition_matrix(alpha)
        assert table.shape == (QPSK_ALPHABET.size, QPSK_ALPHABET.size)
        for i in range(QPSK_ALPHABET.size):
            for j in range(QPSK_ALPHABET.size):
                expected = 0.5 * alpha * float(abs(QPSK_ALPHABET[j] - QPSK_ALPHABET[i]) ** 2)
                assert table[i, j] == pytest.approx(expected, rel=1e-12, abs=1e-15)
        assert np.array_equal(table, table.T)
        assert np.all(np.diag(table) == 0.0)


@pytest.mark.parametrize("dp_seed", (20251114, 20251117))
def test_dp_fixed_phase_is_exact_for_the_linearised_objective(small_seg, dp_seed, correlations):
    """The 4-state chain DP equals exhaustive ``4^B`` enumeration.

    At fixed ``phi`` the data term ``Re(e^{-j phi} b^H c)`` is separable over
    blocks and the prior is pairwise over neighbours, so the DP is *exactly*
    optimal -- this is the one ``alpha > 0`` claim that is proved, as opposed to
    the phase grid on top of it, which is not.  The linearised objective does
    not involve the gain model, so no ``gain_model`` parameter is needed here.
    """
    rng = np.random.default_rng(dp_seed)
    c = correlations(rng, small_seg.B)
    tol = TOL * max(1.0, scale_of(c) ** 2)
    for alpha in (0.0, 0.5, 2.0, LEGACY_ALPHA_TV):
        for phi in PHI_LEVELS:
            value_dp, b_dp = dp_fixed_phase(c, phi, alpha)
            value_ref, _ = linearised_reference(c, phi, alpha)
            assert abs(value_dp - value_ref) <= tol
            attained = float(np.real(np.exp(-1j * phi) * np.vdot(b_dp, c))) \
                - 0.5 * alpha * transition_cost(b_dp)
            assert abs(attained - value_ref) <= tol
            for s in b_dp:
                assert s in QPSK_ALPHABET


def test_dp_fixed_phase_at_alpha_zero_reproduces_the_sweep(seg, seed, correlations):
    """At ``alpha = 0`` the DP collapses to the per-coordinate branch rule.

    Note the deliberate asymmetry: the DP value equals the *linearised*
    objective ``psi_c(phi)``, which can be strictly below the attainable
    ``|b^H c|``.  The symbols, however, are identical and do attain the exact
    optimum -- see the ``PhaseSweepResult.phi`` docstring.
    """
    rng = np.random.default_rng(seed)
    c = correlations(rng, seg.B)
    result = exact_phase_sweep(c)
    value_dp, b_dp = dp_fixed_phase(c, result.phi, 0.0)
    assert abs(value_dp - objective(c, result.phi)) <= TOL * scale_of(c)
    assert np.array_equal(b_dp, result.symbols)
    assert np.array_equal(b_dp, recover_symbols(c, result.phi))
    assert abs(abs(np.vdot(b_dp, c)) - result.value) <= TOL * scale_of(c)
    report = alpha_zero_dp_matches_sweep(c, result.phi)
    assert report["match"] is True
    assert report["max_abs_diff"] == 0.0
    assert report["phi"] == pytest.approx(result.phi, abs=0.0)


def test_dp_fixed_phase_at_alpha_zero_equals_the_branchwise_maximum(seg, seed, correlations):
    """``max_s Re(e^{-j phi} conj(Q[s]) z_r) = max(|Re z_r|, |Im z_r|)`` summed."""
    rng = np.random.default_rng(seed)
    c = correlations(rng, seg.B)
    for phi in PHI_LEVELS:
        value_dp, b_dp = dp_fixed_phase(c, phi, 0.0)
        assert abs(value_dp - objective(c, phi)) <= TOL * scale_of(c)
        assert np.array_equal(b_dp, recover_symbols(c, phi))


def test_a_strong_prior_freezes_the_chain(seg, correlations):
    """``alpha >> ||c||_1`` makes every transition unaffordable: ``b`` is constant."""
    rng = np.random.default_rng(20251118)
    c = correlations(rng, seg.B)
    alpha = 1000.0 * (scale_of(c) + 1.0)
    for phi in PHI_LEVELS:
        _, b = dp_fixed_phase(c, phi, alpha)
        assert transition_cost(b) == 0.0
        assert len(set(b.tolist())) == 1, f"expected a constant sequence, got {b}"


def test_dp_fixed_phase_rejects_an_empty_correlation_vector():
    with pytest.raises(ValueError):
        dp_fixed_phase(np.zeros(0, dtype=np.complex128), 0.0, 0.0)


def test_grid_dp_map_refuses_the_main_model_and_a_degenerate_grid(seg, correlations):
    """``alpha = 0`` must go through the exact sweep, not the heuristic."""
    rng = np.random.default_rng(20251119)
    c = correlations(rng, seg.B)
    with pytest.raises(ValueError):
        grid_dp_map(c, float(seg.M), 0.0, GainModel.COMPLEX)
    with pytest.raises(ValueError):
        grid_dp_map(c, float(seg.M), 1.0, GainModel.COMPLEX, n_phi=1)


def test_grid_dp_map_never_over_claims_and_reports_an_attainable_value(
        small_seg, gain_model, all_seeds, correlations):
    """The heuristic value is always feasible and never above the exact MAP value."""
    e_x = float(small_seg.M)
    for alpha in ALPHA_LEVELS:
        for seed in all_seeds[:6]:
            rng = np.random.default_rng(seed)
            c = correlations(rng, small_seg.B)
            exact = brute_force_map(c, e_x, alpha, gain_model)
            heuristic = grid_dp_map(c, e_x, alpha, gain_model, n_phi=180)
            tol = TOL * max(1.0, scale_of(c) ** 2 / e_x)
            assert exact["exact"] is True
            assert heuristic["exact"] is False, "the label must never claim global optimality"
            assert exact["n_enumerated"] == QPSK_ALPHABET.size ** small_seg.B
            assert heuristic["n_phi"] == 180
            assert heuristic["n_candidates"] == 181     # grid + the alpha=0 solution
            assert heuristic["gain_model"] == gain_model.value
            assert heuristic["alpha"] == alpha
            # Never above the exact optimum ...
            assert heuristic["value"] <= exact["value"] + tol
            # ... and the reported value really is attained by the returned symbols.
            attained = penalised_objective(heuristic["symbols"], c, e_x, alpha, gain_model)
            assert abs(attained - heuristic["value"]) <= tol
            for s in heuristic["symbols"]:
                assert s in QPSK_ALPHABET


def test_grid_dp_map_is_genuinely_suboptimal_for_some_draws(gain_model, all_seeds, correlations):
    """Measured, not asserted from the docstring: the ``alpha > 0`` gap is real.

    Over a contiguous, unselected seed range the heuristic falls strictly short
    of the exact MAP optimum on several draws.  This is why ``alpha > 0``
    results must always be reported as a heuristic extension and never as a
    globally optimal solver.
    """
    seg = Segmentation.from_lengths((5, 2, 6, 3))       # B = 4, unequal
    alpha = 0.5
    e_x = float(seg.M)
    gaps = 0
    n_trials = 12
    for seed in all_seeds[:n_trials]:
        rng = np.random.default_rng(seed)
        c = correlations(rng, seg.B)
        exact = brute_force_map(c, e_x, alpha, gain_model)
        heuristic = grid_dp_map(c, e_x, alpha, gain_model, n_phi=180)
        tol = TOL * max(1.0, scale_of(c) ** 2 / e_x)
        assert heuristic["value"] <= exact["value"] + tol
        gaps += int(heuristic["value"] < exact["value"] - tol)
    assert gaps > 0, \
        "expected a strict heuristic gap at alpha=0.5; the label exact=False would be vacuous"


def test_a_finer_phase_grid_never_worsens_the_heuristic(small_seg, gain_model, correlations):
    """More candidates cannot hurt: the heuristic is monotone in ``n_phi``.

    ``grid_dp_map`` samples ``phi`` on ``linspace(0, pi/2, n_phi, endpoint=False)``,
    i.e. at multiples of ``pi / (2 n_phi)``.  ``720 / 45 = 16`` is an integer, so
    the fine grid is a strict superset of the coarse one and the candidate set
    can only grow -- monotonicity is a structural consequence, not a hope.
    """
    rng = np.random.default_rng(20251120)
    c = correlations(rng, small_seg.B)
    e_x = float(small_seg.M)
    alpha = 1.0
    coarse = grid_dp_map(c, e_x, alpha, gain_model, n_phi=45)
    fine = grid_dp_map(c, e_x, alpha, gain_model, n_phi=720)
    tol = TOL * max(1.0, scale_of(c) ** 2 / e_x)
    assert fine["value"] >= coarse["value"] - tol
    assert fine["n_candidates"] > coarse["n_candidates"]


def test_the_unpenalised_solution_is_among_the_heuristic_candidates(
        small_seg, gain_model, correlations):
    """``include_unpenalised=False`` can only lose candidates, never gain value."""
    rng = np.random.default_rng(20251121)
    c = correlations(rng, small_seg.B)
    e_x = float(small_seg.M)
    alpha = 2.0
    with_ml = grid_dp_map(c, e_x, alpha, gain_model, n_phi=90, include_unpenalised=True)
    without = grid_dp_map(c, e_x, alpha, gain_model, n_phi=90, include_unpenalised=False)
    tol = TOL * max(1.0, scale_of(c) ** 2 / e_x)
    assert with_ml["n_candidates"] == without["n_candidates"] + 1
    assert with_ml["value"] >= without["value"] - tol


def test_alpha_zero_is_recovered_as_the_penalty_vanishes(small_seg, gain_model, correlations):
    """As ``alpha -> 0`` the penalised objective tends to the plain explained energy."""
    rng = np.random.default_rng(20251122)
    c = correlations(rng, small_seg.B)
    e_x = float(small_seg.M)
    exact_ml = brute_force_map(c, e_x, 0.0, gain_model)
    if gain_model is GainModel.COMPLEX:
        unpenalised = exact_phase_sweep(c).value ** 2 / e_x
    else:
        unpenalised = max_positive_real(c).value ** 2 / e_x
    assert exact_ml["value"] == pytest.approx(unpenalised, rel=1e-9, abs=1e-12)
    for alpha in (1e-6, 1e-4):
        small = brute_force_map(c, e_x, alpha, gain_model)
        assert small["value"] <= exact_ml["value"] + 1e-9
        assert small["value"] >= exact_ml["value"] - alpha * 2.0 * small_seg.B


def test_legacy_alpha_is_a_control_and_not_a_tuned_value(small_seg, gain_model, correlations):
    """``LEGACY_ALPHA_TV`` is compared, never optimised over.

    The exact MAP value at the legacy weight is recorded alongside the main
    model's, per gain model, so the two are never collapsed into one number.
    """
    rng = np.random.default_rng(20251123)
    c = correlations(rng, small_seg.B)
    e_x = float(small_seg.M)
    main = brute_force_map(c, e_x, ALPHA_MAIN_MODEL, gain_model)
    legacy = brute_force_map(c, e_x, LEGACY_ALPHA_TV, gain_model)
    assert main["alpha"] == 0.0 and legacy["alpha"] == LEGACY_ALPHA_TV
    assert main["gain_model"] == legacy["gain_model"] == gain_model.value
    # A positive prior can only subtract from the explained energy.
    assert legacy["value"] <= main["value"] + 1e-9
    # And it must buy a genuinely smoother sequence: were
    # ``cost(legacy) > cost(main)``, optimality of ``legacy`` would give
    # ``explained(legacy) > explained(main)``, contradicting the maximality of
    # the alpha = 0 solution.
    assert transition_cost(legacy["symbols"]) <= transition_cost(main["symbols"]) + 1e-12


# ----------------------------------------------------------------------
# G. Provenance
# ----------------------------------------------------------------------
def test_environment_snapshot_records_the_runtime_and_every_seed(all_seeds):
    import sys

    snapshot = environment_snapshot(all_seeds)
    assert snapshot["seeds"] == [int(s) for s in all_seeds]
    assert snapshot["numpy"] == np.__version__
    assert snapshot["python"].startswith(f"{sys.version_info.major}.{sys.version_info.minor}")
    assert isinstance(snapshot["platform"], str) and snapshot["platform"]
    assert isinstance(snapshot["machine"], str) and snapshot["machine"]
    assert environment_snapshot()["seeds"] == []
