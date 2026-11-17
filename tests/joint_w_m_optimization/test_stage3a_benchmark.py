"""Stage 3A benchmark: fair baseline adapters, metrics and the paired protocol.

Task section 4.1 requires that Direct Correlation Search, 1D-EXPP, Top-K
Candidate Search and the exact full-window profile ML all be run on *the same
received record*, with the same reference, gain assumption, noise realisation and
segmentation, and scored by *one* consistent set of metrics -- and that a
baseline which cannot express a gain model be reported as mismatched rather than
silently re-assumed.

Section 4.2 fixes the metric list, section 6 fixes the paired/reproducible
protocol, and section 7 requires cheap scoring and exact solving to be counted
separately.  The tests below assert each of those requirements directly.
"""
from __future__ import annotations

import json

import numpy as np
import pytest

from research.joint_w_m_optimization import stage3a_baselines as bl
from research.joint_w_m_optimization import stage3a_benchmark as bm
from research.joint_w_m_optimization.exact_ml import solve_window
from research.joint_w_m_optimization.model import (
    GainModel,
    expand_symbols,
    pulse_energy,
    simulate_record,
)
from research.joint_w_m_optimization.multihypothesis import CoarseScore
from research.joint_w_m_optimization.segmentation import Segmentation
from research.joint_w_m_optimization.stage3a_configs import (
    STAGE3A_PROTOCOL,
    RadarConfig,
    config_by_name,
)

#: Small geometry for the metric tests: real physics, cheap enough to loop over.
#: A 10 us PRT only makes 1500 m unambiguous, so the target band has to shrink
#: with it -- otherwise ``check()`` would (correctly) reject the configuration.
TINY = RadarConfig(name="b_tiny", pulse_duration_s=2e-6, bandwidth_hz=10e6,
                   prt_s=10e-6, fs_hz=40e6, segment_duration_s=0.25e-6,
                   range_min_m=50.0, range_max_m=100.0)

MANDATED_K = tuple(STAGE3A_PROTOCOL["candidate_K"])


@pytest.fixture(scope="module")
def tiny_cfg() -> RadarConfig:
    TINY.check()
    return TINY


def _record(cfg: RadarConfig, gain_model: GainModel, snr_db: float, seed: int):
    return simulate_record(seg=cfg.segmentation, n_len=cfg.N, x=cfg.reference(),
                           gain_model=gain_model, snr_db=snr_db, seed=seed)


# ----------------------------------------------------------------------
# Method set (section 4.1)
# ----------------------------------------------------------------------
def test_the_four_required_competitors_are_all_present():
    assert set(bl.PRIMARY_METHODS) == {
        "direct_search",          # existing Direct Correlation Search
        "expp_1d",                # existing 1D-EXPP
        "topk_candidate_search",  # existing Top-K Candidate Search
        "exact_ml_full_window",   # full-window exact profile ML
    }
    assert bl.ALL_METHODS == bl.PRIMARY_METHODS + bl.AUXILIARY_METHODS


def test_every_method_is_callable_and_returns_a_method_output(tiny_cfg):
    rec = _record(tiny_cfg, GainModel.COMPLEX, 8.0, 11)
    outputs = bl.run_all_methods(rec)
    assert set(outputs) == set(bl.ALL_METHODS)
    for name, out in outputs.items():
        assert out.method == name
        assert 0 <= out.k <= tiny_cfg.L - 1
        assert out.block_symbols.shape == (tiny_cfg.B,)
        assert out.runtime_s >= 0.0
        assert out.n_windows_exact_solved <= out.n_windows_scored


def test_all_methods_see_the_identical_record(tiny_cfg):
    """Fairness of inputs: one record object, handed unchanged to every method."""
    rec = _record(tiny_cfg, GainModel.COMPLEX, 4.0, 12)
    outputs = bl.run_all_methods(rec)
    for name, out in outputs.items():
        # ``expp_1d`` legitimately scores every window twice (coarse pass plus
        # gated refinement); that documented 2L budget is the ceiling.
        assert out.n_windows_scored <= 2 * tiny_cfg.L, name
    # The record itself must be untouched by any method.
    fresh = _record(tiny_cfg, GainModel.COMPLEX, 4.0, 12)
    assert np.array_equal(rec.y, fresh.y)
    assert np.array_equal(rec.b_true, fresh.b_true)
    assert rec.k_true == fresh.k_true


def test_shared_precompute_changes_only_timing_never_the_answer(tiny_cfg):
    """``share_precompute`` is a timing device; the estimates must be identical."""
    rec = _record(tiny_cfg, GainModel.COMPLEX, 8.0, 13)
    standalone = bl.run_all_methods(rec, share_precompute=False)
    shared = bl.run_all_methods(rec, share_precompute=True)
    assert set(standalone) == set(shared)
    for name in standalone:
        assert standalone[name].k == shared[name].k, name
        assert np.array_equal(standalone[name].block_symbols, shared[name].block_symbols), name


def test_shared_precompute_cost_is_measured_rather_than_hidden(tiny_cfg):
    """Reused intermediates must be quantified, never silently free.

    No wall-clock ordering between the two modes is asserted: at the
    sub-millisecond scale of this geometry that ordering is measurement noise
    (cache warmth, allocator state), and a test that asserted it would be flaky
    rather than informative.  What section 4.2 actually requires is that the
    shared work is reported separately, so a reader can add it back to any
    method that would otherwise appear cheaper than it is.
    """
    rec = _record(tiny_cfg, GainModel.COMPLEX, 8.0, 14)
    standalone = bl.run_all_methods(rec, share_precompute=False)
    shared = bl.run_all_methods(rec, share_precompute=True)
    for name in standalone:
        assert standalone[name].runtime_s > 0.0, name
        assert shared[name].runtime_s > 0.0, name
    overhead = bl.measure_shared_overhead(rec)
    assert overhead["build_sliding_matrix_s"] >= 0.0
    assert overhead["stci_coarse_s"] >= 0.0
    assert 0 <= overhead["stci_coarse_delay"] <= tiny_cfg.L - 1
    assert tuple(overhead["windows_shape"]) == (tiny_cfg.M, tiny_cfg.L)
    assert overhead["windows_bytes"] == tiny_cfg.M * tiny_cfg.L * np.dtype(
        np.complex128).itemsize
    # The breakdown is reported, never subtracted from a method's runtime.
    assert standalone["stci_direct"].runtime_s > 0.0


# ----------------------------------------------------------------------
# Exact ML is the global reference (sections 2 and 3)
# ----------------------------------------------------------------------
@pytest.mark.parametrize("gain_model", [GainModel.COMPLEX, GainModel.POSITIVE_REAL])
def test_exact_ml_attains_the_largest_full_record_likelihood(tiny_cfg, gain_model):
    """No baseline may exceed the exact scan on ``J_k`` -- it is the global optimum."""
    rec = _record(tiny_cfg, gain_model, 4.0, 11)
    rows = bl.run_all_methods(rec)
    scored = {name: bl.evaluate_method(out, rec) for name, out in rows.items()}
    best = scored["exact_ml_full_window"]["explained"]
    for name, row in scored.items():
        assert row["explained"] <= best + 1e-9, (name, row["explained"], best)
    # And the exact scan really did look at every window.
    assert rows["exact_ml_full_window"].n_windows_exact_solved == tiny_cfg.L


def test_exact_ml_recovers_the_true_window_at_high_snr(tiny_cfg):
    rec = _record(tiny_cfg, GainModel.COMPLEX, 20.0, 15)
    row = bl.evaluate_method(bl.run_all_methods(rec)["exact_ml_full_window"], rec)
    assert row["delay_hit"] is True
    assert row["ser"] == 0.0
    assert row["joint_success"] is True


# ----------------------------------------------------------------------
# Gain-model mismatch is reported, never repaired (section 4.1)
# ----------------------------------------------------------------------
def test_production_baselines_are_flagged_mismatched_under_positive_real_gain(tiny_cfg):
    rec = _record(tiny_cfg, GainModel.POSITIVE_REAL, 8.0, 16)
    outputs = bl.run_all_methods(rec)
    for name in ("direct_search", "expp_1d", "topk_candidate_search",
                 "stci_direct", "stci_ls_expp"):
        assert outputs[name].supports_positive_real is False, name
        row = bl.evaluate_method(outputs[name], rec)
        assert row["model_mismatch"], f"{name} must report the mismatch explicitly"
        assert row["supports_positive_real"] is False
    # The exact ML handles both models natively, so it reports no mismatch.
    exact = outputs["exact_ml_full_window"]
    assert exact.supports_positive_real is True
    assert bl.evaluate_method(exact, rec)["model_mismatch"] == ""


def test_no_baselines_are_flagged_mismatched_under_complex_gain(tiny_cfg):
    rec = _record(tiny_cfg, GainModel.COMPLEX, 8.0, 17)
    for name, out in bl.run_all_methods(rec).items():
        assert bl.evaluate_method(out, rec)["model_mismatch"] == "", name


# ----------------------------------------------------------------------
# Metrics (section 4.2)
# ----------------------------------------------------------------------
REQUIRED_METRICS = (
    "delay_hit", "delay_abs_error", "ser", "frame_correct", "joint_success",
    "gain_nmse", "explained", "profile_likelihood", "runtime_s",
    "n_windows_scored", "n_windows_exact_solved",
)


def test_evaluate_method_reports_every_required_metric(tiny_cfg):
    rec = _record(tiny_cfg, GainModel.COMPLEX, 4.0, 18)
    for name, out in bl.run_all_methods(rec).items():
        row = bl.evaluate_method(out, rec)
        for metric in REQUIRED_METRICS:
            assert metric in row, f"{name} is missing {metric}"
        assert row["joint_success"] == bool(row["delay_hit"] and row["frame_correct"])
        assert row["delay_abs_error"] == abs(row["delay_error"])
        assert 0.0 <= row["ser"] <= 1.0
        assert row["explained"] >= 0.0
        assert np.isfinite(row["gain_nmse"]) and row["gain_nmse"] >= 0.0


def test_profile_likelihood_is_the_full_record_residual(tiny_cfg):
    """``profile_likelihood = -||y - g P_k X S b||^2`` over the *whole* record."""
    rec = _record(tiny_cfg, GainModel.COMPLEX, 4.0, 19)
    row = bl.evaluate_method(bl.run_all_methods(rec)["exact_ml_full_window"], rec)
    y_norm2 = float(np.vdot(rec.y, rec.y).real)
    assert row["y_norm2"] == pytest.approx(y_norm2, rel=1e-12)
    assert row["profile_likelihood"] == pytest.approx(-(y_norm2 - row["explained"]),
                                                      rel=1e-12)
    # The residual against the method's *own* gain agrees with the profiled one.
    assert row["residual_own_gain"] == pytest.approx(y_norm2 - row["explained"],
                                                     rel=1e-6, abs=1e-6)


def test_explained_energy_equals_the_exact_window_score(tiny_cfg):
    rec = _record(tiny_cfg, GainModel.COMPLEX, 4.0, 20)
    out = bl.run_all_methods(rec)["exact_ml_full_window"]
    row = bl.evaluate_method(out, rec)
    from research.joint_w_m_optimization.fast_scan import block_correlations_subset
    c_k = block_correlations_subset(rec.y, rec.x, rec.seg, [row["k_est"]])[0]
    reference = solve_window(c_k, pulse_energy(rec.x), GainModel.COMPLEX)
    assert row["explained"] == pytest.approx(reference.explained, rel=1e-10)


def test_gain_nmse_is_at_the_noise_floor_when_the_answer_is_correct(tiny_cfg):
    """Regression guard for the symbols/gain gauge pairing.

    ``WindowSolution.gain`` belongs with ``symbols_raw`` and ``gain_gauged`` with
    ``symbols``.  Pairing gauged symbols with the raw gain inflates the gain NMSE
    to about ``E|1 - b_true[0]|^2 = 2`` even when the delay *and* every symbol are
    correct, which is a convention error rather than a property of the algorithm.
    The theoretical floor is ``sigma^2 / (E_x |g|^2)``.
    """
    for gain_model in (GainModel.COMPLEX, GainModel.POSITIVE_REAL):
        rec = _record(tiny_cfg, gain_model, 20.0, 21)
        row = bl.evaluate_method(bl.run_all_methods(rec)["exact_ml_full_window"], rec)
        assert row["delay_hit"] is True and row["ser"] == 0.0
        floor = rec.sigma ** 2 / (pulse_energy(rec.x) * abs(rec.g_true) ** 2)
        assert row["gain_nmse"] < 50.0 * floor, (row["gain_nmse"], floor)
        assert row["gain_nmse"] < 0.05, row["gain_nmse"]
        assert row["gain_nmse_product"] < 0.05


def test_gain_nmse_is_large_when_the_window_is_wrong(tiny_cfg):
    """The metric must still discriminate: a wrong window cannot look good.

    The wrong answer has to be *re-derived* at the wrong window.  Editing only
    ``k`` on an otherwise correct output would leave the symbol/gain pair -- the
    thing ``gain_nmse`` actually compares -- untouched.
    """
    from research.joint_w_m_optimization.fast_scan import block_correlations_subset
    rec = _record(tiny_cfg, GainModel.COMPLEX, 20.0, 22)
    exact = bl.run_all_methods(rec)["exact_ml_full_window"]
    assert bl.evaluate_method(exact, rec)["gain_nmse"] < 0.05
    wrong_k = (int(exact.k) + tiny_cfg.L // 2) % tiny_cfg.L
    c_wrong = block_correlations_subset(rec.y, rec.x, rec.seg, [wrong_k])[0]
    sol = solve_window(c_wrong, pulse_energy(rec.x), GainModel.COMPLEX)
    broken = bl.MethodOutput(**{**exact.__dict__, "k": wrong_k,
                                "block_symbols": sol.symbols_raw,
                                "gain_own": complex(sol.gain)})
    row = bl.evaluate_method(broken, rec)
    assert row["delay_hit"] is False
    assert row["gain_nmse"] > 0.1


@pytest.mark.parametrize("gain_model", [GainModel.COMPLEX, GainModel.POSITIVE_REAL])
def test_gauge_is_resolved_only_under_the_complex_gain_model(tiny_cfg, gain_model):
    """Section 4.2: complex resolves the global QPSK gauge; positive-real must not."""
    rec = _record(tiny_cfg, gain_model, 20.0, 23)
    row = bl.evaluate_method(bl.run_all_methods(rec)["exact_ml_full_window"], rec)
    assert row["ser_uses_gauge"] is (gain_model is GainModel.COMPLEX)
    assert row["ser"] == pytest.approx(
        row["ser_gauge_resolved"] if gain_model is GainModel.COMPLEX else row["ser_raw"])
    # Both readings are always present, so nothing hides behind the convention.
    assert row["ser_raw"] >= row["ser_gauge_resolved"] - 1e-12
    if gain_model is GainModel.POSITIVE_REAL:
        assert row["gauge_rotation"] is None
    else:
        assert row["gauge_rotation"] is not None


def test_a_gauge_rotated_answer_scores_perfectly_under_complex_but_not_positive_real():
    """The physical meaning of the gauge, checked without any solver involved."""
    seg = Segmentation.from_lengths((3, 4, 5))
    x = RadarConfig.production(name="g").reference()[:seg.M]
    rec = simulate_record(seg=seg, n_len=seg.M + 9, x=x,
                          gain_model=GainModel.COMPLEX, snr_db=30.0, seed=3,
                          k_true=2)
    rotated = 1j * rec.b_true
    out = bl.MethodOutput(method="synthetic", k=int(rec.k_true),
                          block_symbols=rotated, per_sample_symbols=None,
                          gain_own=rec.g_true / 1j, runtime_s=0.0,
                          n_windows_scored=1, n_windows_demodulated=1,
                          n_windows_exact_solved=1, supports_positive_real=False,
                          model_mismatch="")
    row = bl.evaluate_method(out, rec, include_per_sample=False)
    assert row["ser_raw"] == 1.0, "without gauge resolution the rotation looks wrong"
    assert row["ser_gauge_resolved"] == 0.0
    assert row["ser"] == 0.0 and row["joint_success"] is True


def test_least_squares_gain_is_the_exact_projection_coefficient(tiny_cfg):
    """``g = <x m_hat, y_k> / E_x`` must reproduce a known gain on clean data."""
    seg = tiny_cfg.segmentation
    x = tiny_cfg.reference()
    b = np.ones(seg.B, dtype=complex)
    b[1] = 1j
    k = 5
    g = 2.5 - 1.25j
    y = np.zeros(tiny_cfg.N, dtype=complex)
    y[k:k + seg.M] = g * x * expand_symbols(seg, b)
    assert bl.least_squares_gain(y, x, seg, k, b) == pytest.approx(g, rel=1e-12)


def test_per_sample_to_block_symbols_is_the_identity_on_piecewise_constant_input(tiny_cfg):
    seg = tiny_cfg.segmentation
    b = np.array([1 + 0j, 1j, -1 + 0j, -1j] * (seg.B // 4) + [1 + 0j] * (seg.B % 4))
    m = expand_symbols(seg, b)
    assert np.allclose(bl.per_sample_to_block_symbols(seg, m), b)
    with pytest.raises(ValueError):
        bl.per_sample_to_block_symbols(seg, m[:-1])


def test_direct_search_uses_the_fourth_power_phase_trick(tiny_cfg):
    """``direct_slice`` dechirps, removes the global QPSK phase by ``angle(sum z^4)/4``."""
    seg = tiny_cfg.segmentation
    x = tiny_cfg.reference()
    b = np.ones(seg.B, dtype=complex)
    k = 3
    g = 1.7 + 0.3j
    y = np.zeros(tiny_cfg.N, dtype=complex)
    y[k:k + seg.M] = g * x * expand_symbols(seg, b)
    prod = bl._load_production()
    recovered = prod["direct_slice"](y, x, k)
    # ``direct_slice`` returns a *per-sample* modulation of length M -- the caller
    # block-averages it with ``per_sample_to_block_symbols``.  On noiseless data
    # with a constant block vector it is recovered up to the single global QPSK
    # rotation that a fourth-power phase estimate cannot identify.
    truth = expand_symbols(seg, b)
    assert recovered.shape == truth.shape
    assert any(np.allclose(recovered, q * truth) for q in (1, 1j, -1, -1j))
    assert np.allclose(bl.per_sample_to_block_symbols(seg, recovered), b)


# ----------------------------------------------------------------------
# Paired protocol, seeds and reproducibility (section 6)
# ----------------------------------------------------------------------
def test_cell_key_and_seed_are_deterministic_and_order_independent():
    key = bm.cell_key("production", "range", "complex", 4.0)
    assert key == "production|range|complex|4"
    first = bm.cell_seed_base(key, 20261117)
    assert first == bm.cell_seed_base(key, 20261117)
    other = bm.cell_seed_base(bm.cell_key("long_pulse", "range", "complex", 4.0), 20261117)
    assert first != other, "distinct cells must not share a seed stream"


def test_make_record_is_reproducible_and_uses_the_configured_delay_mode():
    cfg = config_by_name("nyquist_fs")
    a = bm.make_record(cfg, "range", GainModel.COMPLEX, 4.0, 999)
    b = bm.make_record(cfg, "range", GainModel.COMPLEX, 4.0, 999)
    assert np.array_equal(a.y, b.y) and a.k_true == b.k_true
    assert np.array_equal(a.b_true, b.b_true) and a.g_true == b.g_true
    n_min, n_max = cfg.delay_bounds()
    assert n_min <= a.k_true <= n_max
    different = bm.make_record(cfg, "range", GainModel.COMPLEX, 4.0, 1000)
    assert not np.array_equal(a.y, different.y)


def test_one_record_is_generated_once_and_shared_by_every_method(tiny_cfg):
    """The pairing that makes the bootstrap differences in section 6 legitimate."""
    rec = _record(tiny_cfg, GainModel.COMPLEX, 4.0, 24)
    rows = bm.run_cell_stage3a1(rec, bl.ALL_METHODS)
    assert len(rows) == len(bl.ALL_METHODS)
    assert {row["method"] for row in rows} == set(bl.ALL_METHODS)
    assert all(row["k_est"] - row["delay_error"] == rec.k_true for row in rows)
    assert all(row["y_norm2"] == pytest.approx(rows[0]["y_norm2"], rel=1e-12)
               for row in rows), "every method must be scored on the same record"


# ----------------------------------------------------------------------
# Aggregation, uncertainty and bookkeeping (sections 4.2, 6, 7)
# ----------------------------------------------------------------------
def test_bootstrap_ci_brackets_the_mean_and_degenerates_correctly():
    values = [1.0, 2.0, 3.0, 4.0, 5.0]
    stat = bm.bootstrap_mean_ci(values, n_boot=500, seed=1729, confidence=0.95)
    assert stat["mean"] == pytest.approx(3.0)
    assert stat["ci_lo"] <= stat["mean"] <= stat["ci_hi"]
    assert stat["n"] == 5

    constant = bm.bootstrap_mean_ci([2.0] * 7, n_boot=500, seed=1729, confidence=0.95)
    assert constant["ci_lo"] == constant["ci_hi"] == constant["mean"] == pytest.approx(2.0)

    single = bm.bootstrap_mean_ci([4.0], n_boot=500, seed=1729, confidence=0.95)
    assert single["n"] == 1 and single["ci_lo"] == single["ci_hi"] == 4.0

    assert bm.bootstrap_mean_ci([], n_boot=10, seed=1, confidence=0.95) is None
    assert bm.bootstrap_mean_ci([np.nan], n_boot=10, seed=1, confidence=0.95) is None


def test_bootstrap_percentiles_are_ordered_and_include_the_p50_p95_pair():
    """Section 4.2 explicitly requires P50 and P95 runtimes."""
    rng = np.random.default_rng(5)
    values = rng.gamma(2.0, size=400)
    stat = bm.bootstrap_mean_ci(values, n_boot=300, seed=1729, confidence=0.95,
                                percentiles=True)
    assert stat["min"] <= stat["p50"] <= stat["p95"] <= stat["max"]
    assert stat["sd"] > 0.0
    for key in ("p50", "p95", "min", "max", "sd"):
        assert key in stat


def test_aggregate_rows_covers_the_required_metric_set(tiny_cfg):
    rec = _record(tiny_cfg, GainModel.COMPLEX, 4.0, 25)
    rows = bm.run_cell_stage3a1(rec, bl.ALL_METHODS)
    boot = {"n_boot": 200, "seed": 1729, "confidence": 0.95}
    agg = bm.aggregate_rows(rows, boot)
    assert agg["n_records"] == len(rows)
    for metric in ("delay_hit", "delay_abs_error", "ser", "frame_correct",
                   "joint_success", "gain_nmse", "explained", "profile_likelihood",
                   "runtime_s"):
        assert metric in agg, metric
        assert {"mean", "ci_lo", "ci_hi", "n"} <= set(agg[metric])
    for metric in ("runtime_s", "delay_abs_error", "gain_nmse", "explained",
                   "profile_likelihood"):
        assert {"p50", "p95"} <= set(agg[metric]), f"{metric} needs percentiles"
    for counter in ("n_windows_scored", "n_windows_demodulated", "n_windows_exact_solved"):
        assert {"mean", "min", "max"} <= set(agg[counter]), counter
    # Delay error *distribution*, not just its mean.
    assert "delay_error_histogram" in agg
    assert sum(agg["delay_error_histogram"].values()) == len(rows)
    assert 0.0 <= agg["delay_error_within_1"] <= 1.0
    assert 0.0 <= agg["delay_error_within_2"] <= 1.0
    assert isinstance(agg["delay_error_mode"], int)


def test_aggregated_metric_lists_partition_exactly():
    """Every aggregated metric must be intervalled, mean-only, or a counter."""
    assert set(bm.AGGREGATED_METRICS) == (set(bm.CI_METRICS) | set(bm.MEAN_ONLY_METRICS)
                                          | set(bm.COUNTER_METRICS))
    assert not (set(bm.CI_METRICS) & set(bm.MEAN_ONLY_METRICS))
    assert not (set(bm.CI_METRICS) & set(bm.COUNTER_METRICS))
    assert not (set(bm.MEAN_ONLY_METRICS) & set(bm.COUNTER_METRICS))
    # Section 4.2's runtime requirement, with its percentiles.
    assert "runtime_s" in bm.CI_METRICS and "runtime_s" in bm.PERCENTILE_METRICS


def test_multihypothesis_variants_cover_every_mandated_K_and_all_strategies():
    """Section 5.1: ``K in {1, 2, 4, 8, 16, 32, 64}`` and at least three strategies."""
    labels = [label for label, _ in bm.multihypothesis_variants(MANDATED_K)]
    assert len(labels) == len(set(labels))
    for K in MANDATED_K:
        assert any(label.endswith(f"_K{K}") for label in labels), K
    for strategy in ("mh_A_", "mh_B_subset_bound_", "mh_B1_", "mh_C_"):
        assert any(label.startswith(strategy) for label in labels), strategy
    for mode in CoarseScore:
        assert any(f"mh_A_{mode.value}_" in label for label in labels), mode


def test_complexity_family_maps_every_variant_label():
    for label, _ in bm.multihypothesis_variants(MANDATED_K):
        family = bm.complexity_family(label)
        assert family in bm.ASYMPTOTIC_COMPLEXITY, (label, family)
    for name in bl.ALL_METHODS:
        assert bm.complexity_family(name) in bm.ASYMPTOTIC_COMPLEXITY, name


def test_asymptotic_complexity_documents_every_method_family():
    """Section 7: every reported method has a time, memory and window-budget cost."""
    for name in bl.ALL_METHODS:
        assert bm.complexity_family(name) in bm.ASYMPTOTIC_COMPLEXITY
    families = bm.ASYMPTOTIC_COMPLEXITY
    assert len(families) >= 6
    for family, entry in families.items():
        assert isinstance(entry, dict) and entry, family
        assert {"time", "memory", "depends_on",
                "windows_scored", "windows_exact_solved"} <= set(entry), family
        assert set(entry["depends_on"]) == {"L", "M", "B", "K"}, family
        assert all(isinstance(v, int) and v >= 0 for v in entry["depends_on"].values())


def test_peak_memory_probe_reports_a_source_and_a_positive_number():
    value, source = bm.peak_memory_bytes()
    assert isinstance(source, str) and source
    assert value is None or int(value) > 0


# ----------------------------------------------------------------------
# End-to-end orchestration on the smallest shipped configuration
# ----------------------------------------------------------------------
def test_run_stage3a_end_to_end_on_a_tiny_slice(tmp_path):
    """The runner must produce a self-describing, JSON-serialisable result."""
    results_path = tmp_path / "results.json"
    records_path = tmp_path / "records.jsonl.gz"
    args = bm.build_parser().parse_args([
        "--configs", "nyquist_fs", "--snr", "4.0", "--gain-models", "complex",
        "--delay-modes", "range", "--methods", "direct_search,exact_ml_full_window",
        "--candidate-k", "1,4", "--mh-configs", "nyquist_fs",
        "--n-records", "1", "--n-boot", "20", "--skip-memory-probe",
        "--results", str(results_path), "--records", str(records_path),
    ])
    results = bm.run_stage3a(args)

    assert results["schema_version"] == "stage3a-1.0"
    assert results_path.is_file() and records_path.is_file()
    assert len(results["cells"]) == 1
    cell = results["cells"][0]
    assert cell["config"] == "nyquist_fs" and cell["n_records"] == 1
    assert set(cell["baselines"]) == {"direct_search", "exact_ml_full_window"}
    assert cell["multihypothesis"], "Stage 3A-2 variants were requested"
    assert cell["L"] == 1441 and cell["M"] == 160 and cell["B"] == 16
    assert results["n_records_total"] == 1
    assert results["n_record_rows"] > 0

    # Provenance and protocol must make the run reproducible from the file alone.
    protocol = results["protocol"]
    assert protocol["n_records_actual"] == 1
    assert protocol["candidate_K_actual"] == [1, 4]
    assert protocol["no_hyperparameter_tuning_on_reported_cells"] is True
    assert results["provenance"]["git"]["branch"]
    assert results["provenance"]["source_files_sha256"]["stage3a_configs.py"]
    assert "nyquist_fs" in results["configs"]
    assert results["configs"]["nyquist_fs"]["consistency"]["all_checks_passed"] is True

    # The streaming per-record audit trail must match the aggregate counts.
    import gzip
    with gzip.open(records_path, "rt", encoding="utf-8") as stream:
        rows = [json.loads(line) for line in stream]
    assert len(rows) == results["n_record_rows"]
    assert results["records_sha256"] and len(results["records_sha256"]) == 64
    # Round-tripping through JSON must not lose anything.
    assert json.loads(json.dumps(results, default=str))["schema_version"] == "stage3a-1.0"
    # The exact scan must again dominate the paired comparison.
    paired = cell["paired_vs_exact_ml"]
    assert "direct_search" in paired
    assert paired["direct_search"]["joint_success"]["mean_difference"] <= 0.0 + 1e-12


def test_checkpoint_files_are_removed_once_the_run_completes(tmp_path):
    results_path = tmp_path / "results.json"
    args = bm.build_parser().parse_args([
        "--configs", "nyquist_fs", "--snr", "4.0", "--gain-models", "complex",
        "--delay-modes", "range", "--methods", "exact_ml_full_window",
        "--candidate-k", "1", "--mh-configs", "", "--n-records", "1",
        "--n-boot", "10", "--skip-multihypothesis", "--skip-memory-probe",
        "--results", str(results_path), "--records", str(tmp_path / "r.jsonl.gz"),
    ])
    bm.run_stage3a(args)
    assert results_path.is_file()
    assert not bm._checkpoint_path(results_path).exists(), (
        "a completed run must not leave a truncated partial artefact behind")
