"""Stage 5A tests: mathematical-equivalence of the accelerated sweep, admissibility and
monotonicity of the tighter bounds, and the triangle-modulus tightening.

These are independent mathematical checks (small-scale, M<=8), not a re-run of any formal
experiment.  They guard the two exact rewrites (incremental interval coefficients, inner
Cauchy-Schwarz prune) and the groupwise relaxation bound against future regression.
"""
from __future__ import annotations

from fractions import Fraction

import numpy as np
import pytest

from research.joint_w_m_optimization.model import QPSK_ALPHABET
from research.joint_w_m_optimization.stage3b_r1_2.exact_phase_sweep import (
    exact_complex_window_optimum_sweep,
)
from research.joint_w_m_optimization.stage3b_r1_2.exact_rational import (
    exact_complex_window_optimum,
)
from research.joint_w_m_optimization.stage5_complexity import bounds_lab as BL
from research.joint_w_m_optimization.stage5_complexity.sweep_accel import (
    exact_sweep_accelerated,
)


def _rows(rng, M):
    rows = []
    for _ in range(6):
        re = rng.integers(-64, 65, M) / 64
        im = rng.integers(-64, 65, M) / 64
        rows.append([complex(a, b) for a, b in zip(re, im)])
    for _ in range(3):
        amps = rng.integers(1, 65, M) / 64
        m = rng.choice(QPSK_ALPHABET, M)
        rows.append([complex(a * q) for a, q in zip(amps, m)])
    rows.append([complex(0, 0)] * M)
    rows.append([complex(1, 1)] * M)
    rows.append([complex(float(i + 1), 0) for i in range(M)])
    rows.append([complex(3, 4)] + [complex(0, 0)] * (M - 1))
    return rows


@pytest.mark.parametrize("M", [1, 2, 3, 4, 5, 6, 7, 8])
def test_accelerated_equals_reference(M):
    rng = np.random.default_rng(100 + M)
    for row in _rows(rng, M):
        e_x = Fraction(sum(abs(complex(p)) ** 2 for p in row)) or Fraction(1)
        rj, rs, rt, _ = exact_complex_window_optimum_sweep(row, e_x)
        aj, as_, at, _ = exact_sweep_accelerated(row, e_x)
        assert aj == rj
        assert at == rt
        assert np.array_equal(as_, rs)


@pytest.mark.parametrize("M", [1, 2, 3, 4, 5])
def test_accelerated_equals_enumeration(M):
    rng = np.random.default_rng(200 + M)
    for row in _rows(rng, M)[:6]:
        e_x = Fraction(sum(abs(complex(p)) ** 2 for p in row)) or Fraction(1)
        oj = exact_complex_window_optimum(row, e_x).j_star
        aj, _, _, _ = exact_sweep_accelerated(row, e_x)
        assert aj == oj


def test_incremental_alone_equals_reference():
    # inner_prune=False isolates the incremental-coefficient rewrite
    rng = np.random.default_rng(7)
    for M in (2, 4, 6, 8):
        for row in _rows(rng, M):
            e_x = Fraction(sum(abs(complex(p)) ** 2 for p in row)) or Fraction(1)
            rj, _, _, _ = exact_complex_window_optimum_sweep(row, e_x)
            aj, _, _, _ = exact_sweep_accelerated(row, e_x, inner_prune=False)
            assert aj == rj


@pytest.mark.parametrize("M", [1, 2, 3, 4, 5, 6, 7, 8])
def test_bounds_admissible(M):
    rng = np.random.default_rng(300 + M)
    for row in _rows(rng, M):
        e_x = Fraction(sum(abs(complex(p)) ** 2 for p in row)) or Fraction(1)
        j = BL.exact_jstar(row, e_x)
        assert BL.bound_sum_moduli(row, e_x) >= j
        for G in (1, min(2, M), min(4, M), M):
            assert BL.bound_groupwise(row, e_x, G) >= j


def test_groupwise_monotone_and_endpoints():
    rng = np.random.default_rng(11)
    M = 8
    for row in _rows(rng, M):
        e_x = Fraction(sum(abs(complex(p)) ** 2 for p in row)) or Fraction(1)
        j = BL.exact_jstar(row, e_x)
        u1 = BL.bound_groupwise(row, e_x, 1)
        u2 = BL.bound_groupwise(row, e_x, 2)
        u4 = BL.bound_groupwise(row, e_x, 4)
        uM = BL.bound_groupwise(row, e_x, M)
        us = BL.bound_sum_moduli(row, e_x)
        # G=1 is the exact optimum; G=M equals the sum-of-moduli bound
        assert u1 == j
        assert abs(float(uM) - float(us)) <= 1e-9 * max(1.0, float(us))
        # coarser partition (smaller G) is tighter (ulp tolerance for float outward lift)
        eps = 1e-9 * max(1.0, float(uM))
        assert u1 <= u2 + eps and u2 <= u4 + eps and u4 <= uM + eps


def test_group_partition():
    assert BL.group_partition(8, 8) == [(i, i + 1) for i in range(8)]
    assert BL.group_partition(8, 1) == [(0, 8)]
    g = BL.group_partition(7, 3)
    assert g[0][0] == 0 and g[-1][1] == 7
    assert all(b - a >= 1 for a, b in g)
    with pytest.raises(ValueError):
        BL.group_partition(4, 5)


def test_triangle_le_component():
    rng = np.random.default_rng(5)
    c = np.array([complex(a, b) for a, b in
                  zip(rng.normal(size=64), rng.normal(size=64))], dtype=np.complex128)
    err = np.full(64, 1e-9)
    comp = BL.bound_component(c, err, 1.0)
    tri = BL.bound_triangle(c, err, 1.0)
    assert np.all(tri <= comp + 1e-15)


def test_zero_row_all_bounds_zero():
    row = [complex(0, 0)] * 4
    e_x = Fraction(1)
    assert BL.exact_jstar(row, e_x) == 0
    assert BL.bound_sum_moduli(row, e_x) == 0
    assert BL.bound_groupwise(row, e_x, 2) == 0