"""Stage 1 section 7.1 -- general piecewise-constant segmentation tests.

The task brief forbids fixing the modulation block count at 16 or the samples
per block at 20.  These tests therefore

* exercise ``B = 1..8`` with equal, unequal, length-one and short-final blocks;
* assert the structural invariants of ``S`` directly from the matrix
  (``S 1_B = 1_M``, contiguous column supports, ``sum_b q_b = M``);
* rebuild ``M`` and ``S`` from physical timing at several sampling rates, so a
  change of ``F_s`` is shown to change the discretisation but not the physics;
* reproduce the *actual* block structure implied by the frozen generator, and
  demonstrate that the familiar ``16 x 20`` grid is an accident of the default
  parameters rather than a model assumption;
* scan the algorithm sources with ``ast`` for hard-coded ``16``/``20`` integer
  literals (comments and docstrings are excluded by construction).
"""
from __future__ import annotations

import ast
from pathlib import Path

import numpy as np
import pytest

from research.joint_w_m_optimization.model import legacy_default_geometry, random_qpsk_symbols
from research.joint_w_m_optimization.segmentation import (
    Segmentation,
    block_difference_operator,
    difference_operator,
    expand_symbols,
    validate_segmentation,
)

RESEARCH_DIR = Path(__file__).resolve().parents[2] / "research" / "joint_w_m_optimization"

#: Modules whose *algorithm* must stay free of a fixed 16 x 20 block grid.
ALGORITHM_MODULES = (
    "segmentation.py",
    "model.py",
    "profile_likelihood.py",
    "phase_sweep.py",
    "exact_ml.py",
    "prior_alpha.py",
)


# ----------------------------------------------------------------------
# Structural invariants of S
# ----------------------------------------------------------------------
def test_structural_invariants_hold_for_every_configuration(seg):
    """``S 1 = 1``, contiguous supports, ``sum q_b = M``, binary entries."""
    report = validate_segmentation(seg)
    assert report["valid"]
    assert report["sum_lengths_equals_M"]
    assert report["row_sums_all_one"]
    assert report["column_sums_match_lengths"]
    assert report["columns_contiguous"]
    assert report["S_binary"]
    assert report["min_block_length_ok"]

    matrix = seg.matrix
    assert matrix.shape == (seg.M, seg.B)
    # S 1_B == 1_M, checked from the matrix itself rather than from the report.
    assert np.array_equal(matrix @ np.ones(seg.B), np.ones(seg.M))
    # Each column support is one contiguous integer interval of length q_b.
    for b, q in enumerate(seg.lengths):
        support = np.flatnonzero(matrix[:, b])
        assert support.size == q
        assert np.array_equal(support, np.arange(support[0], support[0] + q))
    # Supports are pairwise disjoint and cover the whole pulse.
    assert sorted(int(i) for b in range(seg.B) for i in np.flatnonzero(matrix[:, b])) == \
        list(range(seg.M))


def test_boundaries_are_strictly_increasing_and_span_the_pulse(seg):
    bounds = seg.boundaries
    assert bounds[0] == 0
    assert bounds[-1] == seg.M
    assert len(bounds) == seg.B + 1
    assert all(bounds[i + 1] > bounds[i] for i in range(len(bounds) - 1))
    assert tuple(np.diff(np.asarray(bounds))) == seg.lengths


def test_block_count_and_pulse_length_are_not_coupled(seg):
    """No fixed integer ratio between ``B``, ``M`` and the ``q_b`` is assumed."""
    assert seg.B == len(seg.lengths)
    assert seg.M == sum(seg.lengths)
    # The configuration set deliberately mixes divisible and non-divisible cases.
    if not seg.is_uniform:
        assert len(set(seg.lengths)) > 1


def test_expanded_modulation_is_piecewise_constant(seg):
    rng = np.random.default_rng(20251114)
    b = random_qpsk_symbols(rng, seg.B)
    m = expand_symbols(seg, b)
    assert m.shape == (seg.M,)
    offset = 0
    for r, q in enumerate(seg.lengths):
        assert np.all(m[offset:offset + q] == b[r]), f"block {r} is not constant"
        offset += q
    assert offset == seg.M
    assert np.array_equal(m, seg.matrix.astype(complex) @ b)


def test_block_of_agrees_with_the_matrix(seg):
    for i in range(seg.M):
        assert seg.block_of(i) == int(np.flatnonzero(seg.matrix[i])[0])
    with pytest.raises(IndexError):
        seg.block_of(seg.M)
    with pytest.raises(IndexError):
        seg.block_of(-1)


def test_equal_and_unequal_lengths_are_both_supported():
    equal = Segmentation.from_lengths([7, 7, 7])
    assert equal.is_uniform
    assert equal.lengths == (7, 7, 7)
    unequal = Segmentation.from_lengths([4, 9, 2, 6])
    assert not unequal.is_uniform
    validate_segmentation(unequal)
    assert unequal.M == 21 and unequal.B == 4


@pytest.mark.parametrize("m_len,n_blocks", [
    (1, 1), (5, 5), (23, 4), (23, 7), (37, 3), (100, 13), (17, 6), (64, 9),
])
def test_from_uniform_handles_any_ratio_exactly(m_len, n_blocks):
    """``sum q_b == M`` and ``max q - min q <= 1`` for *any* ``(M, B)`` pair."""
    seg = Segmentation.from_uniform(m_len, n_blocks)
    assert seg.M == m_len and seg.B == n_blocks
    assert sum(seg.lengths) == m_len
    assert max(seg.lengths) - min(seg.lengths) <= 1
    assert seg.is_uniform or m_len % n_blocks != 0
    validate_segmentation(seg)


def test_invalid_segmentations_are_rejected():
    with pytest.raises(ValueError):
        Segmentation.from_lengths([])
    with pytest.raises(ValueError):
        Segmentation.from_lengths([3, 0, 2])       # empty block
    with pytest.raises(ValueError):
        Segmentation((5, 9))                       # first boundary must be 0
    with pytest.raises(ValueError):
        Segmentation((0, 4, 3))                    # decreasing boundaries
    with pytest.raises(ValueError):
        Segmentation((0,))                         # fewer than two boundaries
    with pytest.raises(ValueError):
        Segmentation((0, 0))                       # M must be >= 1
    with pytest.raises(ValueError):
        Segmentation.from_uniform(4, 5)            # B > M


def test_zero_length_block_cannot_be_constructed_from_lengths():
    with pytest.raises(ValueError):
        Segmentation.from_lengths([2, 0, 3])


# ----------------------------------------------------------------------
# Sampling-rate dependence: M and S must be rebuilt when F_s changes
# ----------------------------------------------------------------------
@pytest.mark.parametrize("fs_hz", [1e6, 2.5e6, 4e6, 10e6, 40e6, 137e6])
def test_from_timing_rebuilds_M_and_S_for_each_sampling_rate(fs_hz):
    pulse_s, segment_s = 8e-6, 0.5e-6
    seg = Segmentation.from_timing(pulse_s, segment_s, fs_hz)
    assert seg.M == int(np.fix(pulse_s * fs_hz))
    validate_segmentation(seg)
    nominal = max(1, int(np.fix(segment_s * fs_hz)))
    assert all(q <= nominal for q in seg.lengths)
    # Every interior boundary sits on a multiple of the nominal block length,
    # i.e. the physical block duration is preserved while the grid changes.
    assert all(b % nominal == 0 for b in seg.boundaries[1:-1])


def test_changing_the_sampling_rate_changes_the_discretisation():
    """Same physics, different ``F_s`` -> different ``M`` and different ``q_b``."""
    seg_lo = Segmentation.from_timing(8e-6, 0.5e-6, 4e6)
    seg_hi = Segmentation.from_timing(8e-6, 0.5e-6, 40e6)
    assert seg_lo.M == 32 and seg_hi.M == 320
    assert seg_lo.M != seg_hi.M
    assert seg_lo.lengths != seg_hi.lengths
    validate_segmentation(seg_lo)
    validate_segmentation(seg_hi)


def test_trailing_partial_block_is_kept_as_a_shorter_last_block():
    """``M = 23``, nominal block ``5`` -> ``(5, 5, 5, 5, 3)``; samples are not dropped."""
    seg = Segmentation.from_timing(pulse_duration_s=23e-6, segment_duration_s=5e-6, fs_hz=1e6)
    assert seg.M == 23
    assert seg.lengths == (5, 5, 5, 5, 3)
    assert seg.lengths[-1] < seg.lengths[0]
    assert sum(seg.lengths) == seg.M
    validate_segmentation(seg)


def test_exact_division_produces_no_empty_trailing_block():
    seg = Segmentation.from_timing(pulse_duration_s=25e-6, segment_duration_s=5e-6, fs_hz=1e6)
    assert seg.M == 25
    assert seg.lengths == (5, 5, 5, 5, 5)
    assert all(q >= 1 for q in seg.lengths)
    validate_segmentation(seg)


# ----------------------------------------------------------------------
# Cross-check against the frozen generator (read-only reproduction)
# ----------------------------------------------------------------------
def test_default_generator_grid_is_reproduced_but_is_only_a_special_case():
    """The familiar uniform grid comes out of the *default parameters* only."""
    pulse_s, f_mod = 8e-6, 1e6
    geom = legacy_default_geometry(pulse_s, 10e6, 80e-6)
    n_split = max(1, int(2 * pulse_s * f_mod))          # computed, not hard-coded
    n_meta = max(1, geom["M"] // n_split)

    seg = Segmentation.from_legacy_simulator(geom["M"], pulse_s, f_mod)
    assert seg.M == geom["M"]
    assert seg.B == n_split
    assert seg.is_uniform and seg.lengths == (n_meta,) * n_split
    validate_segmentation(seg)

    # With a pulse length that n_meta does not divide, the generator's *real*
    # block count is ceil(M / n_meta) and the final block is shorter: the
    # research model must handle this, the frozen generator is not modified.
    m_len = geom["M"] + 1
    seg2 = Segmentation.from_legacy_simulator(m_len, pulse_s, f_mod)
    n_meta2 = max(1, m_len // n_split)
    expected_blocks = -(-m_len // n_meta2)              # ceil division
    assert seg2.M == m_len
    assert seg2.B == expected_blocks
    assert not seg2.is_uniform
    assert seg2.lengths[-1] < n_meta2
    assert sum(seg2.lengths) == m_len
    validate_segmentation(seg2)


# ----------------------------------------------------------------------
# Difference operators (used by the alpha prior)
# ----------------------------------------------------------------------
def test_difference_operator_is_unnormalised_first_difference():
    d = difference_operator(5)
    assert d.shape == (4, 5)
    v = np.arange(5.0)
    assert np.allclose(d @ v, np.ones(4))
    # No division by the sampling interval: scaling F_s must not rescale D.
    assert np.allclose(difference_operator(3), np.array([[-1.0, 1.0, 0.0], [0.0, -1.0, 1.0]]))
    assert difference_operator(1).shape == (0, 1)


def test_block_difference_operator_matches_the_symbol_difference(seg):
    rng = np.random.default_rng(20251115)
    b = random_qpsk_symbols(rng, seg.B)
    d_b = block_difference_operator(seg.B)
    assert d_b.shape == (max(0, seg.B - 1), seg.B)
    if seg.B > 1:
        assert np.allclose(d_b @ b, np.diff(b))
    else:
        assert (d_b @ b).size == 0


# ----------------------------------------------------------------------
# Hard-coding ban
# ----------------------------------------------------------------------
def test_algorithm_sources_contain_no_hard_coded_16_or_20():
    """AST scan: no integer literal 16 or 20 in any algorithm module.

    ``ast`` ignores comments entirely and a docstring is a ``str`` constant, so
    explanatory prose such as "the default generator happens to use 16 x 20"
    cannot produce a false positive -- only real code can.
    """
    offenders = []
    for name in ALGORITHM_MODULES:
        path = RESEARCH_DIR / name
        assert path.is_file(), f"missing algorithm module {name}"
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if not isinstance(node, ast.Constant):
                continue
            value = node.value
            if isinstance(value, bool) or not isinstance(value, int):
                continue
            if value in (16, 20):
                offenders.append(f"{name}:{node.lineno}={value}")
    assert not offenders, f"hard-coded 16/20 found in algorithm code: {offenders}"


def test_matrix_cache_is_shared_and_read_only():
    """``S`` is cached per boundary tuple and must not be mutable by callers."""
    a = Segmentation.from_lengths([3, 4]).matrix
    b = Segmentation.from_lengths([3, 4]).matrix
    assert a is b
    with pytest.raises((ValueError, TypeError)):
        a[0, 0] = 5.0
