"""Stage 3A configuration suite: physical consistency and coverage.

Task section 4 requires the benchmark to run at *real* radar dimensions, to
reproduce the frozen production configuration first, and to then vary the
physical modulation-segment duration and the sampling rate.  It also requires
every configuration to be checked for physical consistency before use, and
section 2 forbids the algorithms from fixing ``B = 16``, ``q = 20`` or any fixed
``B``-to-``M`` ratio.

These tests therefore assert three separate things:

1. every shipped configuration is physically consistent (Nyquist, pulse fits the
   record, segments are sampled, unambiguous range, feasible delays);
2. the geometry is *derived* from the physical inputs, and the production
   configuration reproduces the frozen generator's block boundaries exactly;
3. the suite covers the required diversity -- several ``B``, uniform and
   non-uniform blocks, a shorter final block, several segment durations and
   several sampling rates -- and no *algorithm* module contains 16 or 20 as a
   literal.
"""
from __future__ import annotations

import ast
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from research.joint_w_m_optimization.segmentation import Segmentation
from research.joint_w_m_optimization.stage3a_configs import (
    SPEED_OF_LIGHT_M_S,
    STAGE3A_CONFIGS,
    STAGE3A_PROTOCOL,
    DelayMode,
    RadarConfig,
    config_by_name,
    default_delay_from_range,
)

RESEARCH_DIR = Path(__file__).resolve().parents[2] / "research" / "joint_w_m_optimization"

#: Modules that implement *algorithms*.  Section 2's prohibition on fixing
#: ``B = 16`` or ``q = 20`` applies to these: an algorithm must work for any
#: legal segmentation, so neither number may appear as a literal.
STAGE3A_ALGORITHM_MODULES = (
    "fast_scan.py",
    "multihypothesis.py",
    "stage3a_baselines.py",
    "stage3a_benchmark.py",
)

#: ``stage3a_configs.py`` is not an algorithm module: it *instantiates* physical
#: configurations, one of which is deliberately the production geometry.  The
#: only 16/20 literal permitted there is the candidate-set size list, which
#: section 5.1 mandates verbatim as ``K in {1, 2, 4, 8, 16, 32, 64}``.
MANDATED_K_VALUES = (1, 2, 4, 8, 16, 32, 64)

CONFIG_NAMES = tuple(cfg.name for cfg in STAGE3A_CONFIGS)


@pytest.fixture(params=CONFIG_NAMES)
def cfg(request) -> RadarConfig:
    return config_by_name(request.param)


def _int_literals(path: Path) -> list[tuple[int, int]]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    return [(node.lineno, node.value) for node in ast.walk(tree)
            if isinstance(node, ast.Constant) and isinstance(node.value, int)
            and not isinstance(node.value, bool) and node.value in (16, 20)]


# ----------------------------------------------------------------------
# 1. Physical consistency (section 4: "must first check consistency")
# ----------------------------------------------------------------------
def test_every_configuration_passes_every_hard_check(cfg):
    """``check()`` raises on any violation, so passing it is the assertion."""
    report = cfg.check()
    assert report["all_checks_passed"] is True
    assert all(report["checks"].values()), report["checks"]
    assert len(report["checks"]) >= 10, "expected the full constraint set"


def test_nyquist_is_satisfied(cfg):
    """A real radar cannot sample below the Nyquist rate of its own bandwidth."""
    assert cfg.fs_hz >= 2.0 * cfg.bandwidth_hz
    assert cfg.consistency_report()["fs_over_2bandwidth"] >= 1.0


def test_critical_sampling_is_warned_not_silently_accepted():
    """``F_s == 2 B_w`` is legal but borderline, and must be flagged."""
    critical = config_by_name("nyquist_fs")
    assert critical.fs_hz == pytest.approx(2.0 * critical.bandwidth_hz)
    warnings = critical.consistency_report()["warnings"]
    assert any("critical sampling" in w for w in warnings), warnings
    # A strictly oversampled configuration carries no such warning.
    assert config_by_name("production").consistency_report()["warnings"] == []


def test_pulse_fits_inside_the_record(cfg):
    """``PRT > T_p`` so that at least two legal window positions exist."""
    assert cfg.prt_s > cfg.pulse_duration_s
    assert cfg.N > cfg.M
    assert cfg.L == cfg.N - cfg.M + 1
    assert cfg.L >= 2


def test_time_bandwidth_product_makes_pulse_compression_meaningful(cfg):
    assert cfg.time_bandwidth_product >= 1.0
    assert cfg.time_bandwidth_product == pytest.approx(cfg.pulse_duration_s * cfg.bandwidth_hz)
    assert cfg.chirp_rate == pytest.approx(cfg.bandwidth_hz / cfg.pulse_duration_s)


def test_unambiguous_range_covers_the_target_band(cfg):
    """The echo of interest must return before the next pulse is transmitted."""
    assert cfg.range_max_m < cfg.unambiguous_range_m
    assert cfg.unambiguous_range_m == pytest.approx(SPEED_OF_LIGHT_M_S * cfg.prt_s / 2.0)


def test_range_resolution_and_samples_per_range_cell(cfg):
    assert cfg.range_resolution_m == pytest.approx(SPEED_OF_LIGHT_M_S / (2.0 * cfg.bandwidth_hz))
    # samples per range cell == Fs / (2 Bw), the oversampling factor
    assert cfg.samples_per_range_cell == pytest.approx(cfg.fs_hz / (2.0 * cfg.bandwidth_hz))


def test_delay_band_is_feasible_for_every_configuration(cfg):
    """Every delay implied by the range gate keeps the pulse inside the record."""
    n_min, n_max = cfg.delay_bounds()
    assert 0 <= n_min <= n_max <= cfg.L - 1
    assert n_min == default_delay_from_range(cfg.range_min_m, cfg.fs_hz)
    assert n_max == default_delay_from_range(cfg.range_max_m, cfg.fs_hz)


def test_block_lengths_sum_exactly_to_M(cfg):
    lengths = cfg.segmentation.lengths
    assert sum(lengths) == cfg.M
    assert min(lengths) >= 1, "a block of zero samples carries no modulation"
    assert cfg.segmentation.boundaries[0] == 0
    assert cfg.segmentation.boundaries[-1] == cfg.M


def test_reference_waveform_is_unit_magnitude_with_E_x_equal_to_M(cfg):
    x = cfg.reference()
    assert x.shape == (cfg.M,)
    assert np.allclose(np.abs(x), 1.0)
    assert float(np.vdot(x, x).real) == pytest.approx(float(cfg.M))


def test_draw_delay_returns_legal_windows_for_both_modes(cfg):
    rng = np.random.default_rng(20261117)
    for mode in DelayMode.ALL:
        draws = [cfg.draw_delay(rng, mode) for _ in range(50)]
        assert all(0 <= k <= cfg.L - 1 for k in draws)
        assert all(isinstance(k, int) for k in draws)
    with pytest.raises(ValueError):
        cfg.draw_delay(rng, "not_a_mode")


def test_range_mode_delays_lie_in_the_physical_band(cfg):
    """``RANGE`` reproduces the production range gate; ``UNIFORM`` does not."""
    rng = np.random.default_rng(7)
    n_min, n_max = cfg.delay_bounds()
    for _ in range(200):
        assert n_min <= cfg.draw_delay(rng, DelayMode.RANGE) <= n_max
    uniform = {cfg.draw_delay(rng, DelayMode.UNIFORM) for _ in range(4000)}
    assert min(uniform) <= n_min, "uniform mode must explore delays outside the range band"
    assert max(uniform) >= n_max


def test_default_delay_from_range_rejects_negative_range():
    with pytest.raises(ValueError):
        default_delay_from_range(-1.0, 40e6)


# ----------------------------------------------------------------------
# 2. Geometry is derived from physics, never asserted
# ----------------------------------------------------------------------
def test_geometry_is_derived_from_physical_timing(cfg):
    """``M``, ``N``, ``L`` and ``q`` follow from the inputs by the frozen rules."""
    assert cfg.M == int(np.fix(cfg.pulse_duration_s * cfg.fs_hz))
    assert cfg.N == int(np.fix(cfg.prt_s * cfg.fs_hz))
    assert cfg.L == int(cfg.N - cfg.M + 1)
    assert cfg.ts_s == pytest.approx(1.0 / cfg.fs_hz)
    if cfg.block_lengths is None:
        assert cfg.nominal_samples_per_segment == int(np.fix(cfg.segment_duration_s * cfg.fs_hz))
        assert cfg.segment_duration_s <= cfg.pulse_duration_s


def test_block_count_is_an_output_not_an_input(cfg):
    """``B`` is whatever the physical timing implies; it is never prescribed."""
    seg = cfg.segmentation
    assert cfg.B == seg.B == len(seg.lengths)
    if cfg.block_lengths is None:
        # from_timing derives B from Tp/Ts, so B must equal the implied count
        implied = int(np.fix(cfg.pulse_duration_s / cfg.segment_duration_s))
        assert abs(seg.B - implied) <= 1, (seg.B, implied)


def test_production_reproduces_the_frozen_generator_geometry():
    """Section 4: reproduce the current standard radar configuration."""
    prod = config_by_name("production")
    # src/ris_blind_sync/simulation.py defaults: fs = 4*Bw, M = fix(Tp*fs),
    # N = fix(PRT*fs), n_split = int(2*Tp*f_mod), n_meta = M // n_split.
    fs = 4 * 10e6
    assert prod.fs_hz == pytest.approx(fs)
    assert prod.M == int(np.fix(8e-6 * fs)) == 320
    assert prod.N == int(np.fix(80e-6 * fs)) == 3200
    assert prod.L == 3200 - 320 + 1
    n_split = int(2 * 8e-6 * 1e6)
    n_meta = prod.M // n_split
    assert prod.segmentation.lengths == tuple([n_meta] * n_split)


def test_production_block_boundaries_match_the_legacy_simulator_path():
    """``from_timing`` and ``from_legacy_simulator`` must agree exactly.

    This is what proves the "16 blocks of 20 samples" geometry is a property of
    the production *parameters* rather than of the research code: the physical
    segment duration ``T_s = 1/(2 f_mod) = 0.5 us`` regenerates it.
    """
    prod = config_by_name("production")
    from_timing = Segmentation.from_timing(prod.pulse_duration_s,
                                           prod.segment_duration_s, prod.fs_hz)
    from_legacy = Segmentation.from_legacy_simulator(prod.M, prod.pulse_duration_s, 1e6)
    assert tuple(from_timing.lengths) == tuple(from_legacy.lengths)
    assert tuple(from_timing.boundaries) == tuple(from_legacy.boundaries)


def test_static_constructor_matches_the_shipped_production_entry():
    assert RadarConfig.production() == config_by_name("production")
    varied = RadarConfig.production(name="varied", fs_hz=20e6)
    assert varied.name == "varied" and varied.fs_hz == 20e6
    assert varied.M == 160 and varied.N == 1600


# ----------------------------------------------------------------------
# 3. Required coverage (section 4) and the hard-coding prohibition (section 2)
# ----------------------------------------------------------------------
def test_suite_covers_several_block_counts():
    """Different ``B`` -- and no single ``B``-to-``M`` ratio."""
    counts = sorted({cfg.B for cfg in STAGE3A_CONFIGS})
    assert len(counts) >= 4, counts
    ratios = {round(cfg.M / cfg.B, 6) for cfg in STAGE3A_CONFIGS}
    assert len(ratios) >= 3, "the suite must not imply a fixed M/B ratio"


def test_suite_covers_uniform_and_non_uniform_blocks():
    uniform = [cfg.name for cfg in STAGE3A_CONFIGS if cfg.segmentation.is_uniform]
    non_uniform = [cfg.name for cfg in STAGE3A_CONFIGS if not cfg.segmentation.is_uniform]
    assert uniform and non_uniform, (uniform, non_uniform)
    for name in non_uniform:
        lengths = config_by_name(name).segmentation.lengths
        assert len(set(lengths)) > 1


def test_suite_covers_a_shorter_final_block():
    """A short tail is the awkward case for any fixed-length block assumption."""
    tails = [cfg.name for cfg in STAGE3A_CONFIGS
             if cfg.segmentation.lengths[-1] < max(cfg.segmentation.lengths)]
    assert len(tails) >= 2, tails
    for name in tails:
        assert config_by_name(name).describe()["derived"]["last_block_is_short_tail"]


def test_suite_covers_several_segment_durations_and_sampling_rates():
    durations = {cfg.segment_duration_s for cfg in STAGE3A_CONFIGS}
    rates = {cfg.fs_hz for cfg in STAGE3A_CONFIGS}
    pulse_widths = {cfg.pulse_duration_s for cfg in STAGE3A_CONFIGS}
    assert len(durations) >= 3, durations
    assert len(rates) >= 2, rates
    assert len(pulse_widths) >= 2, pulse_widths


def test_suite_runs_at_realistic_dimensions():
    """Stage 2 stopped at ``M <= 27``; Stage 3A must be far larger."""
    assert max(cfg.M for cfg in STAGE3A_CONFIGS) >= 320
    assert max(cfg.L for cfg in STAGE3A_CONFIGS) >= 1000
    assert max(cfg.B for cfg in STAGE3A_CONFIGS) >= 32


def test_mixed_lengths_override_is_honoured_and_sum_consistent():
    cfg = config_by_name("mixed_lengths")
    assert cfg.block_lengths is not None
    assert tuple(cfg.segmentation.lengths) == tuple(cfg.block_lengths)
    assert sum(cfg.block_lengths) == cfg.M
    assert len(set(cfg.block_lengths)) == len(cfg.block_lengths), "twelve distinct lengths"
    # The override replaces the single physical segment duration entirely.
    assert cfg.segmentation.lengths != tuple(
        [cfg.nominal_samples_per_segment] * len(cfg.block_lengths))


def test_algorithm_modules_contain_no_hard_coded_16_or_20():
    """Section 2: no algorithm may fix ``B = 16`` or ``q = 20``.

    Mirrors ``test_segmentation.py``'s existing guard for the Stage 1 modules and
    extends it to the Stage 3A algorithm modules.  Comments and docstrings are
    ``str`` constants and are therefore not flagged.
    """
    offenders = []
    for name in STAGE3A_ALGORITHM_MODULES:
        path = RESEARCH_DIR / name
        assert path.is_file(), f"missing Stage 3A algorithm module {name}"
        offenders += [f"{name}:{line}={value}" for line, value in _int_literals(path)]
    assert not offenders, f"hard-coded 16/20 in algorithm code: {offenders}"


def test_config_module_literals_are_only_the_mandated_candidate_K():
    """The single 16/20 literal allowed in the config module is section 5.1's K list."""
    hits = _int_literals(RESEARCH_DIR / "stage3a_configs.py")
    assert hits, "expected exactly the mandated candidate_K literal"
    source = (RESEARCH_DIR / "stage3a_configs.py").read_text(encoding="utf-8").splitlines()
    for line_no, value in hits:
        text = source[line_no - 1]
        assert "candidate_K" in text, (
            f"line {line_no} holds the literal {value} outside candidate_K: {text!r}")
        assert value in MANDATED_K_VALUES


def test_protocol_lists_the_mandated_candidate_K_values():
    assert tuple(STAGE3A_PROTOCOL["candidate_K"]) == MANDATED_K_VALUES


def test_protocol_specifies_a_paired_reproducible_design():
    """Section 6: fixed seeds, several SNRs, both gain models, bootstrap intervals."""
    assert STAGE3A_PROTOCOL["n_records"] >= 100
    assert len(STAGE3A_PROTOCOL["snr_db"]) >= 3
    assert sorted(STAGE3A_PROTOCOL["snr_db"]) == STAGE3A_PROTOCOL["snr_db"]
    assert set(STAGE3A_PROTOCOL["gain_models"]) == {"complex", "positive_real"}
    assert set(STAGE3A_PROTOCOL["delay_modes"]) == set(DelayMode.ALL)
    boot = STAGE3A_PROTOCOL["bootstrap"]
    assert boot["n_boot"] >= 1000 and 0.0 < boot["confidence"] < 1.0
    assert isinstance(boot["seed"], int)


def test_describe_is_json_serialisable_and_self_contained(cfg):
    """The results file must be readable without this source file."""
    described = json.loads(json.dumps(cfg.describe()))
    assert described["consistency"]["all_checks_passed"] is True
    derived = described["derived"]
    assert derived["M"] == cfg.M and derived["N"] == cfg.N and derived["L"] == cfg.L
    assert derived["B"] == cfg.B
    assert derived["block_lengths"] == list(cfg.segmentation.lengths)
    assert derived["pulse_energy_E_x"] == pytest.approx(float(cfg.M))
    for key in ("pulse_duration_s", "bandwidth_hz", "prt_s", "fs_hz",
                "segment_duration_s"):
        assert described["inputs"][key] == getattr(cfg, key)


# ----------------------------------------------------------------------
# Rejected configurations must be *detected*, not merely absent
# ----------------------------------------------------------------------
@pytest.mark.parametrize("overrides,expected", [
    ({"fs_hz": 15e6}, "nyquist"),
    ({"prt_s": 5e-6}, "pulse_fits_record"),
    ({"segment_duration_s": 20e-6}, "segment_within_pulse"),
    ({"range_max_m": 5e7}, "unambiguous_range"),
    ({"bandwidth_hz": 1e2}, "time_bandwidth_product"),
])
def test_check_rejects_physically_inconsistent_configurations(overrides, expected):
    broken = replace(RadarConfig.production(name="broken"), **overrides)
    report = broken.consistency_report()
    assert report["checks"][expected] is False
    assert report["all_checks_passed"] is False
    with pytest.raises(ValueError, match="physically inconsistent"):
        broken.check()


def test_consistency_report_never_raises_even_for_impossible_geometries():
    """The report exists so a *rejected* configuration can be explained.

    ``L`` is derived through ``num_legal_windows``, which refuses ``N < M``; a
    configuration whose pulse does not fit its own record is precisely the case
    that must still produce a readable report instead of an exception.
    """
    base = RadarConfig.production(name="broken")
    for overrides in ({"prt_s": 5e-6}, {"prt_s": 8e-6},
                      {"segment_duration_s": 1e-3}, {"block_lengths": (1, 2, 3)}):
        report = replace(base, **overrides).consistency_report()
        assert report["all_checks_passed"] is False, overrides
        assert not all(report["checks"].values()), overrides
        assert isinstance(report["warnings"], list)


def test_block_lengths_that_do_not_sum_to_M_are_rejected():
    broken = replace(RadarConfig.production(name="broken"),
                     block_lengths=(100, 100, 100))
    assert broken.consistency_report()["checks"]["block_lengths_sum_to_M"] is False
    with pytest.raises(ValueError):
        broken.check()


def test_config_by_name_rejects_unknown_names():
    with pytest.raises(KeyError):
        config_by_name("does_not_exist")
