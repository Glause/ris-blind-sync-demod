"""Stage 3A multi-hypothesis search: proven bounds, exactness and recall.

Three things are asserted here, in the order the task brief demands them.

*Section 5* requires that any quantity called an upper bound actually **is**
one, with a proof.  The proofs live in the module docstring of
:mod:`research.joint_w_m_optimization.multihypothesis`; these tests are the
executable half -- the bounds are checked against the exact score at *every*
window of *every* legal geometry, for both gain models, and the tempting but
invalid ``sqrt(|R^c|) * ||y_k||`` remainder is shown to be genuinely violated so
that it can never be reintroduced by accident.

*Section 3* requires the final ranking to use the full-record profile
likelihood.  The tests assert that a candidate-restricted search with
``K = L`` reproduces the unrestricted exact scan bit for bit, and that no
strategy ever returns a window outside its own candidate set.

*Section 5.1* requires Candidate Recall@K.  The tests assert the structural
property that makes recall meaningful: the top-``K`` candidate sets are nested in
``K``, so recall is monotone non-decreasing, and the reported recall flags agree
with the actual candidate arrays.
"""
from __future__ import annotations

import numpy as np
import pytest

from research.joint_w_m_optimization import fast_scan as fs
from research.joint_w_m_optimization import multihypothesis as mh
from research.joint_w_m_optimization.exact_ml import solve_window
from research.joint_w_m_optimization.model import (
    GainModel,
    lfm_reference,
    num_legal_windows,
    pulse_energy,
    simulate_record,
)
from research.joint_w_m_optimization.segmentation import Segmentation
from research.joint_w_m_optimization.stage3a_configs import RadarConfig

#: ``M = 80``, ``N = 400``, ``L = 321`` -- small enough for exhaustive reference
#: loops, large enough for the window search to be non-trivial.  A 10 us PRT only
#: makes 1500 m unambiguous, so the target band is scaled down with it.
SMALL_CONFIGS = (
    RadarConfig(name="m_small", pulse_duration_s=2e-6, bandwidth_hz=10e6,
                prt_s=10e-6, fs_hz=40e6, segment_duration_s=0.25e-6,
                range_min_m=50.0, range_max_m=100.0),
    RadarConfig(name="m_mixed", pulse_duration_s=2e-6, bandwidth_hz=10e6,
                prt_s=10e-6, fs_hz=40e6, segment_duration_s=0.25e-6,
                range_min_m=50.0, range_max_m=100.0,
                block_lengths=(9, 4, 11, 6, 3, 12, 5, 30)),
)

GAIN_MODELS = (GainModel.COMPLEX, GainModel.POSITIVE_REAL)
SNRS = (-4.0, 0.0, 8.0)


def _record(cfg: RadarConfig, gain_model: GainModel, snr_db: float, seed: int):
    return simulate_record(seg=cfg.segmentation, n_len=cfg.N, x=cfg.reference(),
                           gain_model=gain_model, snr_db=snr_db, seed=seed)


@pytest.fixture(params=SMALL_CONFIGS, ids=lambda c: c.name)
def cfg(request) -> RadarConfig:
    request.param.check()
    return request.param


def _load_production_stci():
    """The frozen production coarse delay rule, imported read-only."""
    try:
        from ris_blind_sync.solver.core import build_sliding_matrix, stci_coarse
    except ImportError as exc:  # pragma: no cover - depends on sys.path
        pytest.skip(f"production solver not importable: {exc}")
    return stci_coarse, build_sliding_matrix


# ----------------------------------------------------------------------
# Candidate-set semantics
# ----------------------------------------------------------------------
def test_candidate_set_returns_the_top_K_in_ascending_window_order():
    scores = np.array([0.1, 9.0, 3.0, 7.0, 0.2, 5.0])
    picked = mh.candidate_set(scores, 3)
    assert list(picked) == [1, 3, 5]
    assert list(picked) == sorted(picked.tolist())


def test_candidate_set_resolves_ties_to_the_smaller_window():
    """Matches the smallest-``k`` convention used by every exact scan here."""
    scores = np.array([1.0, 5.0, 5.0, 5.0, 2.0])
    assert list(mh.candidate_set(scores, 2)) == [1, 2]
    assert list(mh.candidate_set(scores, 3)) == [1, 2, 3]


def test_candidate_set_clamps_to_L_and_rejects_K_below_one():
    scores = np.arange(5, dtype=float)
    assert list(mh.candidate_set(scores, 99)) == [0, 1, 2, 3, 4]
    with pytest.raises(ValueError):
        mh.candidate_set(scores, 0)


def test_candidate_sets_are_nested_in_K():
    """Nesting is what makes Candidate Recall@K monotone, and hence reportable."""
    rng = np.random.default_rng(3)
    scores = rng.normal(size=200) ** 2
    previous = None
    for K in (1, 2, 4, 8, 16, 32, 64):
        picked = set(int(v) for v in mh.candidate_set(scores, K))
        assert len(picked) == K
        if previous is not None:
            assert previous <= picked, f"top-{K} is not a superset of the previous set"
        previous = picked


# ----------------------------------------------------------------------
# Coarse scores are candidate generators, never the final likelihood
# ----------------------------------------------------------------------
@pytest.mark.parametrize("mode", list(mh.CoarseScore))
def test_coarse_scores_have_the_right_shape_and_sign(cfg, mode):
    rec = _record(cfg, GainModel.COMPLEX, 4.0, 11)
    scores = mh.coarse_scores(rec.y, rec.x, rec.seg, mode)
    assert scores.shape == (cfg.L,)
    assert np.all(np.isfinite(scores))
    assert np.all(scores >= 0.0), "a score used for ranking must be non-negative"


def test_coarse_scores_reject_an_unknown_mode(cfg):
    rec = _record(cfg, GainModel.COMPLEX, 4.0, 11)
    with pytest.raises(ValueError):
        mh.coarse_scores(rec.y, rec.x, rec.seg, "not_a_score")


def test_stci_integration_length_reproduces_the_production_rule():
    """``max(1, fix(M/50))`` -- the frozen production choice, not a tuned one."""
    assert mh._stci_integration_length(320) == 6
    assert mh._stci_integration_length(640) == 12
    assert mh._stci_integration_length(30) == 1
    assert mh._stci_integration_length(50) == 1


def test_stci_statistic_matches_the_production_coarse_delay():
    """The research re-implementation must agree with the frozen solver."""
    stci_coarse, build_sliding_matrix = _load_production_stci()
    cfg = RadarConfig.production(name="stci_check")
    rec = _record(cfg, GainModel.COMPLEX, 4.0, 11)
    mine = mh.stci_statistic(rec.y, rec.x)
    windows = build_sliding_matrix(rec.y, cfg.M)
    production_delay, production_stat = stci_coarse(windows, rec.x, return_statistic=True)
    assert mine.shape == (cfg.L,)
    assert int(np.argmax(mine)) == int(production_delay)
    scale = float(np.max(production_stat))
    assert float(np.max(np.abs(mine - production_stat))) <= 1e-9 * scale


def test_stci_statistic_rejects_an_illegal_integration_length(cfg):
    rec = _record(cfg, GainModel.COMPLEX, 4.0, 11)
    with pytest.raises(ValueError):
        mh.stci_statistic(rec.y, rec.x, integration_length=0)
    with pytest.raises(ValueError):
        mh.stci_statistic(rec.y, rec.x, integration_length=cfg.M + 1)


def test_block_energy_is_the_bound_aligned_stci(cfg):
    """``sum_r |c_kr|^2 == U2_k * E_x / B``: the (B2) bound up to a constant.

    This is why ``block_energy`` is a *principled* coarse score rather than a
    heuristic: it ranks windows exactly as the Cauchy-Schwarz bound does.
    """
    rec = _record(cfg, GainModel.COMPLEX, 4.0, 12)
    e_x = pulse_energy(rec.x)
    all_c = fs.fast_block_correlations(rec.y, rec.x, rec.seg)
    energy = mh.coarse_scores(rec.y, rec.x, rec.seg, mh.CoarseScore.BLOCK_ENERGY)
    u2 = mh.bound_cauchy_schwarz(all_c, e_x)
    assert np.allclose(energy, np.sum(np.abs(all_c) ** 2, axis=1), rtol=1e-12)
    assert np.allclose(u2, cfg.B * energy / e_x, rtol=1e-12)
    assert np.array_equal(np.argsort(-energy), np.argsort(-u2))


# ----------------------------------------------------------------------
# Proven upper bounds (section 5: "must give a mathematical proof")
# ----------------------------------------------------------------------
@pytest.mark.parametrize("gain_model", GAIN_MODELS)
@pytest.mark.parametrize("snr_db", SNRS)
def test_all_bounds_dominate_the_exact_score_at_every_window(cfg, gain_model, snr_db):
    """``J_k <= U1_k``, ``J_k <= U2_k`` and ``J_k <= U3_k(R)`` for every ``k``."""
    rec = _record(cfg, gain_model, snr_db, 11)
    e_x = pulse_energy(rec.x)
    all_c = fs.fast_block_correlations(rec.y, rec.x, rec.seg)
    exact = fs.explained_energy(all_c, e_x, gain_model)
    tolerance = 1e-9 * max(1.0, float(exact.max()))

    u1 = mh.bound_triangle(all_c, e_x)
    u2 = mh.bound_cauchy_schwarz(all_c, e_x)
    for subset in ([0], list(range(0, cfg.B, 2)), list(range(cfg.B))):
        u3 = mh.bound_subset(rec.y, rec.x, rec.seg, subset, e_x)
        assert np.all(u3 >= exact - tolerance), (snr_db, subset)
    assert np.all(u1 >= exact - tolerance)
    assert np.all(u2 >= exact - tolerance)


def test_triangle_bound_dominates_cauchy_schwarz_pointwise(cfg):
    """``sum_r |c_r| <= sqrt(B) ||c||`` gives ``U1 <= U2`` everywhere."""
    rec = _record(cfg, GainModel.COMPLEX, 4.0, 11)
    e_x = pulse_energy(rec.x)
    all_c = fs.fast_block_correlations(rec.y, rec.x, rec.seg)
    u1 = mh.bound_triangle(all_c, e_x)
    u2 = mh.bound_cauchy_schwarz(all_c, e_x)
    assert np.all(u1 <= u2 + 1e-12 * np.maximum(1.0, u2))


def test_subset_bound_with_every_block_equals_the_triangle_bound(cfg):
    """With ``R = {0..B-1}`` the remainder vanishes, so ``U3`` collapses to ``U1``."""
    rec = _record(cfg, GainModel.COMPLEX, 4.0, 13)
    e_x = pulse_energy(rec.x)
    all_c = fs.fast_block_correlations(rec.y, rec.x, rec.seg)
    u1 = mh.bound_triangle(all_c, e_x)
    u3_full = mh.bound_subset(rec.y, rec.x, rec.seg, list(range(cfg.B)), e_x)
    assert np.allclose(u1, u3_full, rtol=1e-12, atol=1e-12)


def test_every_prefix_subset_bound_is_valid_and_the_chain_ends_at_U1(cfg):
    """(B3) is asserted only where it is *proved*.

    Adding a block to ``R`` trades ``|c_t|`` against the shrinkage of the
    remainder term::

        dU3 ~ |c_t| - ||y_k|| q_t / (2 sqrt(M - m_R))

    whose sign is indefinite -- a block whose correlation nearly cancels makes the
    bound *looser*, so monotone tightening is **not** claimed here (section 5
    forbids presenting an unproved property as a bound).  What is proved, and
    what pruning actually needs, is that every prefix bound dominates the exact
    score at every window, and that the full prefix recovers (B1) exactly.
    """
    rec = _record(cfg, GainModel.COMPLEX, 4.0, 11)
    e_x = pulse_energy(rec.x)
    all_c = fs.fast_block_correlations(rec.y, rec.x, rec.seg)
    exact = fs.explained_energy(all_c, e_x, GainModel.COMPLEX)
    u1 = mh.bound_triangle(all_c, e_x)
    previous = None
    for t in range(1, cfg.B + 1):
        u3 = mh.bound_subset(rec.y, rec.x, rec.seg, list(range(t)), e_x)
        assert np.all(u3 >= exact - 1e-9 * max(1.0, float(exact.max()))), t
        previous = u3
    assert np.allclose(previous, u1, rtol=1e-12, atol=1e-12)


def test_the_invalid_sqrt_complement_remainder_is_actually_violated(cfg):
    """Regression guard for the bound that must never be reintroduced.

    ``S`` has *orthogonal but not orthonormal* columns (``S^H S = diag(q_r)``),
    so ``||S^H v|| <= ||v||`` is false and ``||c_k|| <= ||y_k||`` does not hold.
    Replacing ``sqrt(M - m_R)`` by ``sqrt(|R^c|)`` therefore produces something
    that is *not* an upper bound.  Calling it one would violate section 5's rule
    against passing a heuristic off as a bound, so the failure is asserted here.
    """
    rec = _record(cfg, GainModel.COMPLEX, 4.0, 11)
    e_x = pulse_energy(rec.x)
    all_c = fs.fast_block_correlations(rec.y, rec.x, rec.seg)
    exact = fs.explained_energy(all_c, e_x, GainModel.COMPLEX)
    subset = list(range(0, cfg.B, 2))
    complement = [b for b in range(cfg.B) if b not in subset]
    partial = np.abs(all_c[:, subset]).sum(axis=1)
    window_norm = np.sqrt(fs.sliding_window_energy(rec.y, cfg.M))
    invalid = (partial + np.sqrt(len(complement)) * window_norm) ** 2 / e_x
    assert np.any(invalid < exact - 1e-12), (
        "the invalid remainder was not violated here; keep the test geometry "
        "that exposes it, because the bound is provably false in general")


def test_bound_subset_rejects_an_illegal_block_subset(cfg):
    rec = _record(cfg, GainModel.COMPLEX, 4.0, 11)
    e_x = pulse_energy(rec.x)
    with pytest.raises(ValueError):
        mh.bound_subset(rec.y, rec.x, rec.seg, [], e_x)
    with pytest.raises(ValueError):
        mh.bound_subset(rec.y, rec.x, rec.seg, [cfg.B], e_x)


def test_bound_subset_stages_reports_every_stage_and_ends_at_U1(cfg):
    """Section 5 asks whether partial-block correlation can prune; this measures it."""
    rec = _record(cfg, GainModel.COMPLEX, 4.0, 11)
    e_x = pulse_energy(rec.x)
    all_c = fs.fast_block_correlations(rec.y, rec.x, rec.seg)
    exact = fs.explained_energy(all_c, e_x, GainModel.COMPLEX)
    incumbent = float(exact.max())
    stages = mh.bound_subset_stages(rec.y, rec.x, rec.seg, e_x, incumbent)
    assert len(stages) == cfg.B
    assert [s["stage"] for s in stages] == list(range(1, cfg.B + 1))
    assert stages[0]["blocks_used"] == 1 and stages[-1]["blocks_used"] == cfg.B
    assert stages[-1]["remainder_samples"] == 0
    assert stages[-1]["samples_used"] == cfg.M
    for stage in stages:
        assert 0 <= stage["survivors"] <= cfg.L
        assert stage["survivors"] + stage["pruned"] == cfg.L
        assert stage["survivors"] >= 1, "the incumbent window always survives"
        assert 0.0 <= stage["sample_fraction"] <= 1.0


# ----------------------------------------------------------------------
# In-window branch and bound (B4)
# ----------------------------------------------------------------------
@pytest.mark.parametrize("gain_model", GAIN_MODELS)
def test_branch_and_bound_window_is_exact(cfg, gain_model):
    """DFS with the (B4) prefix bound must equal the exact phase-sweep value."""
    rec = _record(cfg, gain_model, 4.0, 11)
    e_x = pulse_energy(rec.x)
    all_c = fs.fast_block_correlations(rec.y, rec.x, rec.seg)
    worst = 0.0
    for k in range(0, cfg.L, max(1, cfg.L // 5)):
        value, symbols, nodes = mh.branch_and_bound_window(all_c[k], e_x, gain_model)
        reference = solve_window(all_c[k], e_x, gain_model)
        worst = max(worst, abs(value - reference.explained))
        assert symbols.shape == (cfg.B,)
        assert np.all(np.isin(symbols, [1 + 0j, 1j, -1 + 0j, -1j]))
        assert 1 <= nodes <= 4 ** cfg.B
    assert worst <= 1e-9 * max(1.0, float(np.max(fs.explained_energy(all_c, e_x, gain_model))))


def test_branch_and_bound_prunes_far_below_the_exhaustive_count(cfg):
    """The point of (B4): far fewer nodes than ``4^B`` leaves."""
    rec = _record(cfg, GainModel.COMPLEX, 8.0, 12)
    e_x = pulse_energy(rec.x)
    all_c = fs.fast_block_correlations(rec.y, rec.x, rec.seg)
    _, _, nodes = mh.branch_and_bound_window(all_c[rec.k_true], e_x, GainModel.COMPLEX)
    assert nodes < 4 ** cfg.B


def test_branch_and_bound_aborts_when_the_node_budget_is_exhausted(cfg):
    """The guard is part of the honest finding, not a silent wrong answer."""
    rec = _record(cfg, GainModel.COMPLEX, -4.0, 11)
    e_x = pulse_energy(rec.x)
    all_c = fs.fast_block_correlations(rec.y, rec.x, rec.seg)
    with pytest.raises(RuntimeError, match="branch and bound exceeded"):
        mh.branch_and_bound_window(all_c[0], e_x, GainModel.COMPLEX, max_nodes=2)


def test_branch_and_bound_rejects_degenerate_inputs():
    with pytest.raises(ValueError):
        mh.branch_and_bound_window(np.empty(0, dtype=complex), 1.0, GainModel.COMPLEX)
    with pytest.raises(ValueError):
        mh.branch_and_bound_window(np.array([1 + 0j]), 0.0, GainModel.COMPLEX)


# ----------------------------------------------------------------------
# Strategies: the final ranking is always the full-record likelihood
# ----------------------------------------------------------------------
@pytest.mark.parametrize("gain_model", GAIN_MODELS)
def test_strategy_a_with_K_equal_to_L_reproduces_the_exact_scan(cfg, gain_model):
    """A candidate-restricted search over *all* windows is the exact search."""
    rec = _record(cfg, gain_model, 4.0, 11)
    reference = fs.exact_ml_scan(rec.y, rec.x, rec.seg, gain_model)
    for mode in mh.CoarseScore:
        result = mh.strategy_a_coarse_rerank(rec.y, rec.x, rec.seg, gain_model,
                                             cfg.L, mode, k_global=reference.k,
                                             k_true=rec.k_true)
        assert result.k == reference.k
        assert result.explained == pytest.approx(reference.explained, rel=1e-10)
        assert result.n_windows_evaluated == cfg.L
        assert result.recalled_global_optimum is True


@pytest.mark.parametrize("mode", list(mh.CoarseScore))
def test_strategy_a_selects_from_its_own_candidates_and_uses_exact_scores(cfg, mode):
    rec = _record(cfg, GainModel.COMPLEX, 4.0, 12)
    e_x = pulse_energy(rec.x)
    reference = fs.exact_ml_scan(rec.y, rec.x, rec.seg, GainModel.COMPLEX)
    for K in (1, 4):
        result = mh.strategy_a_coarse_rerank(rec.y, rec.x, rec.seg,
                                             GainModel.COMPLEX, K, mode,
                                             k_global=reference.k, k_true=rec.k_true)
        assert result.K == K
        assert result.n_windows_evaluated == min(K, cfg.L)
        assert int(result.k) in set(int(v) for v in result.candidates)
        # The reported score is the exact full-record explained energy at that k.
        c_k = fs.block_correlations_subset(rec.y, rec.x, rec.seg, [result.k])[0]
        assert result.explained == pytest.approx(
            solve_window(c_k, e_x, GainModel.COMPLEX).explained, rel=1e-10)
        # Recall flags must agree with the candidate array itself.
        assert result.recalled_global_optimum == bool(
            reference.k in set(int(v) for v in result.candidates))
        assert result.recalled_true_delay == bool(
            rec.k_true in set(int(v) for v in result.candidates))
        assert result.strategy == "A_coarse_rerank" and result.coarse_mode == mode.value


@pytest.mark.parametrize("mode", [mh.CoarseScore.STCI, mh.CoarseScore.BLOCK_ENERGY])
def test_candidate_recall_is_monotone_in_K(cfg, mode):
    """Section 5.1: Recall@K is only a meaningful curve if it cannot decrease."""
    recalled = []
    for K in (1, 2, 4, 8, 16, 32):
        if K > cfg.L:
            break
        rec = _record(cfg, GainModel.COMPLEX, 0.0, 11)
        reference = fs.exact_ml_scan(rec.y, rec.x, rec.seg, GainModel.COMPLEX)
        result = mh.strategy_a_coarse_rerank(rec.y, rec.x, rec.seg,
                                             GainModel.COMPLEX, K, mode,
                                             k_global=reference.k)
        recalled.append(bool(result.recalled_global_optimum))
    assert recalled == sorted(recalled), recalled


def test_strategy_b_pruning_is_lossless_at_K_equal_to_L(cfg):
    rec = _record(cfg, GainModel.COMPLEX, 4.0, 13)
    reference = fs.exact_ml_scan(rec.y, rec.x, rec.seg, GainModel.COMPLEX)
    result = mh.strategy_b_bound_pruning(rec.y, rec.x, rec.seg, GainModel.COMPLEX,
                                         cfg.L, k_global=reference.k,
                                         k_true=rec.k_true)
    assert result.k == reference.k
    assert result.explained == pytest.approx(reference.explained, rel=1e-10)
    assert result.strategy == "B_bound_pruning"
    assert result.extra["n_subset_blocks"] <= cfg.B
    # Every window whose bound is below the winner is provably not the winner.
    assert 0 <= result.extra["n_prunable"] <= cfg.L


@pytest.mark.parametrize("gain_model", GAIN_MODELS)
def test_bound_driven_full_prune_is_exact_but_solves_few_windows(cfg, gain_model):
    """(B1)-ordered branch and bound: same answer as the full scan, less work."""
    rec = _record(cfg, gain_model, 4.0, 11)
    reference = fs.exact_ml_scan(rec.y, rec.x, rec.seg, gain_model)
    result = mh.bound_driven_full_prune(rec.y, rec.x, rec.seg, gain_model,
                                        k_global=reference.k, k_true=rec.k_true)
    assert result.k == reference.k
    assert result.explained == pytest.approx(reference.explained, rel=1e-10)
    assert 1 <= result.n_windows_exact_solved <= cfg.L
    assert result.extra["n_windows_bound_ordered"] == cfg.L
    assert 0.0 < result.extra["pruning_ratio"] <= 1.0
    assert result.recalled_global_optimum is True


@pytest.mark.parametrize("score_mode", [mh.CoarseScore.STCI, mh.CoarseScore.MATCHED_FILTER])
def test_strategy_c_keeps_only_legal_distinct_integer_windows(cfg, score_mode):
    """Section 5: hypotheses are never averaged and never leave the legal range."""
    rec = _record(cfg, GainModel.COMPLEX, 4.0, 12)
    reference = fs.exact_ml_scan(rec.y, rec.x, rec.seg, GainModel.COMPLEX)
    K = 4
    result = mh.strategy_c_sequential(rec.y, rec.x, rec.seg, GainModel.COMPLEX, K,
                                      score_mode=score_mode, refine_radius=2,
                                      min_separation=3, n_rounds=2,
                                      k_global=reference.k, k_true=rec.k_true)
    windows = [h.k for h in result.hypotheses]
    assert len(windows) == len(set(windows)), "hypotheses must be distinct windows"
    assert all(isinstance(k, int) and 0 <= k <= cfg.L - 1 for k in windows)
    assert len(windows) <= K
    # The winner is one of the retained hypotheses, scored by the exact likelihood.
    assert int(result.k) in windows
    assert result.k == windows[int(np.argmax([h.explained for h in result.hypotheses]))]
    # Nothing was averaged: the reported symbols/gain come from that single window.
    e_x = pulse_energy(rec.x)
    c_k = fs.block_correlations_subset(rec.y, rec.x, rec.seg, [result.k])[0]
    assert result.explained == pytest.approx(
        solve_window(c_k, e_x, GainModel.COMPLEX).explained, rel=1e-10)
    assert result.strategy == "C_sequential"
    assert result.extra["final_hypothesis_windows"] == windows


def test_strategy_c_with_a_full_radius_and_all_windows_is_exact(cfg):
    """Given the whole search space, sequential refinement cannot lose the optimum."""
    rec = _record(cfg, GainModel.COMPLEX, 0.0, 11)
    reference = fs.exact_ml_scan(rec.y, rec.x, rec.seg, GainModel.COMPLEX)
    result = mh.strategy_c_sequential(rec.y, rec.x, rec.seg, GainModel.COMPLEX, cfg.L,
                                      score_mode=mh.CoarseScore.STCI,
                                      refine_radius=cfg.L, min_separation=1,
                                      n_rounds=1, k_global=reference.k)
    assert result.k == reference.k
    assert result.explained == pytest.approx(reference.explained, rel=1e-10)


def test_strategy_c_with_zero_rounds_is_pure_seeding(cfg):
    rec = _record(cfg, GainModel.COMPLEX, 4.0, 11)
    seeded = mh.strategy_c_sequential(rec.y, rec.x, rec.seg, GainModel.COMPLEX, 4,
                                      refine_radius=3, n_rounds=0)
    assert seeded.extra["n_rounds"] == 0
    assert len(seeded.extra["seed_windows"]) <= 4
    assert seeded.n_windows_exact_solved == len(seeded.extra["seed_windows"])


# ----------------------------------------------------------------------
# Result bookkeeping required by sections 4.2 and 7
# ----------------------------------------------------------------------
@pytest.mark.parametrize("gain_model", GAIN_MODELS)
def test_result_carries_the_full_record_likelihood_decomposition(cfg, gain_model):
    """``residual = ||y||^2 - J`` and ``profile_likelihood = -residual``."""
    rec = _record(cfg, gain_model, 4.0, 11)
    result = mh.strategy_a_coarse_rerank(rec.y, rec.x, rec.seg, gain_model, 8,
                                         mh.CoarseScore.STCI, sigma=rec.sigma)
    y_norm2 = float(np.vdot(rec.y, rec.y).real)
    assert result.y_norm2 == pytest.approx(y_norm2, rel=1e-12)
    assert result.residual == pytest.approx(y_norm2 - result.explained, rel=1e-10)
    assert result.profile_likelihood == pytest.approx(-result.residual, rel=1e-12)
    assert result.profile_nll == pytest.approx(result.residual / rec.sigma ** 2, rel=1e-12)
    assert result.e_x == pytest.approx(pulse_energy(rec.x), rel=1e-12)
    assert result.residual >= -1e-9
    assert result.gain_model is gain_model


def test_result_symbols_and_gain_are_a_consistent_gauge_pair(cfg):
    """The gauge-invariant product must be identical for raw and gauged pairs."""
    rec = _record(cfg, GainModel.COMPLEX, 8.0, 12)
    result = mh.strategy_a_coarse_rerank(rec.y, rec.x, rec.seg, GainModel.COMPLEX, 4,
                                         mh.CoarseScore.BLOCK_ENERGY)
    assert np.allclose(result.gain_gauged * result.symbols,
                       result.gain * result.symbols_raw, rtol=1e-12, atol=1e-12)
    assert result.symbols[0] == pytest.approx(1.0)


def test_positive_real_results_are_never_gauge_rotated(cfg):
    """Section 4.2: the positive-real model pins the phase, so raw == gauged."""
    rec = _record(cfg, GainModel.POSITIVE_REAL, 8.0, 13)
    result = mh.strategy_a_coarse_rerank(rec.y, rec.x, rec.seg,
                                         GainModel.POSITIVE_REAL, 4,
                                         mh.CoarseScore.STCI)
    assert np.array_equal(result.symbols, result.symbols_raw)
    assert result.gain_gauged == pytest.approx(result.gain, rel=1e-12)
    assert result.gain.real >= 0.0 and abs(result.gain.imag) <= 1e-12


def test_recall_flags_are_none_when_no_reference_is_supplied(cfg):
    rec = _record(cfg, GainModel.COMPLEX, 4.0, 11)
    result = mh.strategy_a_coarse_rerank(rec.y, rec.x, rec.seg, GainModel.COMPLEX, 4,
                                         mh.CoarseScore.STCI)
    assert result.recalled_global_optimum is None
    assert result.recalled_true_delay is None


def test_window_counts_distinguish_scoring_from_exact_solving(cfg):
    """Section 7 requires the two to be reported separately, not conflated.

    Branch and bound cheaply *scores* every one of the ``L`` windows with the
    bound (B1) but only *exactly solves* those that survive, so the two counters
    must differ -- and both sides of the saving are reported explicitly rather
    than through one ambiguous ratio.
    """
    rec = _record(cfg, GainModel.COMPLEX, 4.0, 11)
    reference = fs.exact_ml_scan(rec.y, rec.x, rec.seg, GainModel.COMPLEX)
    result = mh.bound_driven_full_prune(rec.y, rec.x, rec.seg, GainModel.COMPLEX,
                                        k_global=reference.k)
    # Cheap scoring really did cover every window.
    assert result.extra["n_windows_scored"] == cfg.L
    assert result.extra["n_windows_bound_ordered"] == cfg.L
    # Exact solving covered only the survivors, and the result carries exactly
    # those windows.
    assert result.n_windows_evaluated == result.candidates.size
    assert result.n_windows_exact_solved == result.n_windows_evaluated
    assert result.n_windows_exact_solved == result.extra["n_windows_exact_solved"]
    assert 1 <= result.n_windows_exact_solved <= cfg.L
    assert result.n_windows_exact_solved < cfg.L, "a valid bound must prune something"
    solved = result.n_windows_exact_solved / cfg.L
    assert result.extra["exact_solve_fraction"] == pytest.approx(solved, rel=1e-12)
    assert result.extra["pruning_ratio"] == pytest.approx(1.0 - solved, rel=1e-12)
    assert result.elapsed_s >= 0.0


def test_every_strategy_reports_a_non_empty_candidate_array(cfg):
    rec = _record(cfg, GainModel.COMPLEX, 4.0, 11)
    results = [
        mh.strategy_a_coarse_rerank(rec.y, rec.x, rec.seg, GainModel.COMPLEX, 4,
                                    mh.CoarseScore.STCI),
        mh.strategy_b_bound_pruning(rec.y, rec.x, rec.seg, GainModel.COMPLEX, 4),
        mh.bound_driven_full_prune(rec.y, rec.x, rec.seg, GainModel.COMPLEX),
        mh.strategy_c_sequential(rec.y, rec.x, rec.seg, GainModel.COMPLEX, 4),
    ]
    for result in results:
        assert result.candidates.size >= 1
        assert np.all((result.candidates >= 0) & (result.candidates <= cfg.L - 1))
        assert result.n_windows_evaluated == result.candidates.size
        assert num_legal_windows(rec.y.size, rec.seg.M) == cfg.L


def test_hypothesis_dataclass_holds_a_single_window():
    h = mh.Hypothesis(k=5, explained=1.0, symbols=np.ones(2, dtype=complex),
                      gain=1 + 0j, bound=2.0, coarse_score=3.0)
    assert isinstance(h.k, int) and h.k == 5
    assert h.bound == 2.0 and h.coarse_score == 3.0


def test_segmentation_of_a_single_block_is_handled():
    """``B = 1`` has no transitions at all; bounds and search must still hold."""
    seg = Segmentation.from_lengths((7,))
    # A 7-sample LFM: ``lfm_reference`` builds the phase from ``arange(m_len)``,
    # so this is exactly the head of any longer chirp with the same mu.
    x = lfm_reference(7, 2e-6, 10e6)
    rec = simulate_record(seg=seg, n_len=40, x=x, gain_model=GainModel.COMPLEX,
                          snr_db=6.0, seed=5)
    e_x = pulse_energy(x)
    all_c = fs.fast_block_correlations(rec.y, x, seg)
    exact = fs.explained_energy(all_c, e_x, GainModel.COMPLEX)
    assert np.all(mh.bound_triangle(all_c, e_x) >= exact - 1e-12)
    result = mh.strategy_a_coarse_rerank(rec.y, x, seg, GainModel.COMPLEX, 3,
                                         mh.CoarseScore.BLOCK_ENERGY)
    assert 0 <= result.k < rec.y.size - seg.M + 1
