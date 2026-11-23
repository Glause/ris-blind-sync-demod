"""Stage 5A-R1 tests: P1-01 (true O(B log B) event map + profiling + keep_candidates
semantics) and P1-02 (strict rational upward envelopes, rational-domain admissibility).

Independent of the production solver; small-scale only.  Guards against regressing to the
O(B^2) per-event full-block scan or to single-ULP float "certificates".
"""
from __future__ import annotations

from collections import Counter
from decimal import Decimal, getcontext
from fractions import Fraction

import numpy as np
import pytest

from research.joint_w_m_optimization.stage3b_r1_2.exact_phase_sweep import (
    exact_complex_window_optimum_sweep,
)
from research.joint_w_m_optimization.stage5_complexity import bounds_lab as BL
from research.joint_w_m_optimization.stage5_complexity.sweep_accel import (
    block_positive_event,
    exact_sweep_accelerated,
)


def _rayleigh(rng, M):
    w = (rng.normal(size=M) + 1j * rng.normal(size=M)) / np.sqrt(2)
    return [complex(z) for z in w]


# ----------------------------------------------------------------------
# P1-01: event map, profiling counters, complexity scaling
# ----------------------------------------------------------------------
def test_block_positive_event_degenerate():
    assert block_positive_event(Fraction(0), Fraction(0)) is None   # zero block
    assert block_positive_event(Fraction(1), Fraction(1)) is None   # a=b -> t=0 only
    assert block_positive_event(Fraction(1), Fraction(-1)) is None  # a=-b -> t=0 only
    assert block_positive_event(Fraction(1), Fraction(2)) == Fraction(1, 3)


def test_shared_event_all_blocks_processed():
    # every block identical -> a single shared positive event; all M blocks must flip there
    M = 12
    row = [complex(1, 2)] * M
    e_x = Fraction(1)
    st = {}
    aj, _, _, _ = exact_sweep_accelerated(row, e_x, stats=st)
    rj, _, _, _ = exact_complex_window_optimum_sweep(row, e_x)
    assert aj == rj
    assert st["n_events"] == 1
    assert st["n_block_visits"] == M          # all blocks visited at the one event
    assert st["n_block_visits"] <= st["n_blocks"]


def test_zero_blocks_no_spurious_events():
    row = [complex(0, 0)] * 4 + [complex(1, 2), complex(3, 4)]
    st = {}
    aj, _, _, _ = exact_sweep_accelerated(row, Fraction(1), stats=st)
    rj, _, _, _ = exact_complex_window_optimum_sweep(row, Fraction(1))
    assert aj == rj
    assert st["n_events"] == 2                # only the two nonzero blocks contribute
    assert st["n_block_visits"] == 2


def test_block_visits_linear_not_quadratic():
    rng = np.random.default_rng(3)
    visits = {}
    for B in (16, 64, 256):
        st = {}
        exact_sweep_accelerated(_rayleigh(rng, B), Fraction(1), stats=st)
        visits[B] = st["n_block_visits"]
        assert st["n_block_visits"] <= B
        assert st["n_events"] <= B
    # linear scaling: visits(256)/visits(16) ~ 16, NOT ~256 (which a full scan would give)
    ratio = visits[256] / visits[16]
    assert 8 <= ratio <= 32
    assert visits[64] / visits[16] <= 8


def test_equivalence_with_stats_on_degenerate_and_tie_rows():
    rows = [
        [complex(1, 1)] * 6,                       # a=b ties
        [complex(1, -1)] * 6,                      # a=-b
        [complex(1, 0), complex(-1, 0)] + [complex(0, 0)] * 4,   # cancelling
        [complex(3, 4)] + [complex(0, 0)] * 5,     # single nonzero
        [complex(1, 2)] * 6,                       # shared event
    ]
    for row in rows:
        e_x = Fraction(sum(abs(complex(p)) ** 2 for p in row)) or Fraction(1)
        rj, rs, rt, _ = exact_complex_window_optimum_sweep(row, e_x)
        aj, as_, at, _ = exact_sweep_accelerated(row, e_x, stats={})
        assert (aj, at) == (rj, rt)
        assert np.array_equal(as_, rs)


# ----------------------------------------------------------------------
# P1-01: keep_candidates semantics
# ----------------------------------------------------------------------
def test_keep_candidates_full_trail_matches_reference_when_no_prune():
    rng = np.random.default_rng(9)
    for M in (3, 5, 7):
        row = _rayleigh(rng, M)
        e_x = Fraction(1)
        _, _, _, rc = exact_complex_window_optimum_sweep(row, e_x, keep_candidates=True)
        _, _, _, ac = exact_sweep_accelerated(row, e_x, keep_candidates=True, inner_prune=False)
        ref = sorted((c.t, c.value_sq) for c in rc)
        acc = sorted((t, v) for t, v, _, _ in ac)
        assert ref == acc


def test_keep_candidates_pruned_is_subset_of_reference():
    rng = np.random.default_rng(10)
    for M in (4, 6, 8):
        row = _rayleigh(rng, M)
        e_x = Fraction(1)
        _, _, _, rc = exact_complex_window_optimum_sweep(row, e_x, keep_candidates=True)
        _, _, _, ac = exact_sweep_accelerated(row, e_x, keep_candidates=True, inner_prune=True)
        ref = Counter((c.t, c.value_sq) for c in rc)
        acc = Counter((t, v) for t, v, _, _ in ac)
        assert all(acc[k] <= ref[k] for k in acc)     # subset, never superset


# ----------------------------------------------------------------------
# P1-02: strict rational sqrt envelope
# ----------------------------------------------------------------------
def test_sqrt_upper_square_dominates_exact():
    getcontext().prec = 60
    rng = np.random.default_rng(5)
    vals = [Fraction(0), Fraction(1), Fraction(1, 3), Fraction(2),
            Fraction(10 ** 40, 7), Fraction(7, 10 ** 40),
            Fraction(12345678901234567890, 9876543210987654321)]
    for _ in range(80):
        vals.append(Fraction(int(rng.integers(1, 10 ** 15)), int(rng.integers(1, 10 ** 15))))
    for x in vals:
        env = BL.sqrt_upper(x)
        assert env * env >= x                      # exact rational inequality
        assert env >= 0
    assert BL.sqrt_upper(Fraction(0)) == 0


def test_sqrt_upper_close_to_high_precision_reference():
    getcontext().prec = 60
    for x in (Fraction(2), Fraction(1, 3), Fraction(10 ** 20, 7), Fraction(5, 10 ** 8)):
        env = BL.sqrt_upper(x)
        ref = (Decimal(x.numerator) / Decimal(x.denominator)).sqrt()
        got = Decimal(env.numerator) / Decimal(env.denominator)
        assert got >= ref
        assert (got - ref) / ref < Decimal("1e-4")


def test_sum_moduli_admissible_extreme_magnitudes():
    # many tiny terms; mixed huge+tiny; near-zero; all in strict rational domain
    cases = [
        [complex(1e-8, 1e-8)] * 40,
        [complex(1e8, 1e8), complex(1e-8, 1e-8)] * 10,
        [complex(1e-12, 0)] * 20,
        [complex(0, 0)] * 8,
    ]
    for row in cases:
        e_x = Fraction(sum(abs(complex(p)) ** 2 for p in row)) or Fraction(1)
        j = BL.exact_jstar(row, e_x)
        assert BL.bound_sum_moduli(row, e_x) >= j
        for G in (1, 2, 4, len(row)):
            assert BL.bound_groupwise(row, e_x, G) >= j


def test_groupwise_big_fraction_and_multigroup_admissible():
    rng = np.random.default_rng(21)
    row = [complex(Fraction(int(rng.integers(1, 10 ** 9)), int(rng.integers(1, 10 ** 9))),
                   Fraction(int(rng.integers(1, 10 ** 9)), int(rng.integers(1, 10 ** 9))))
           for _ in range(12)]
    e_x = Fraction(sum(abs(complex(p)) ** 2 for p in row)) or Fraction(1)
    j = BL.exact_jstar(row, e_x)
    for G in (1, 2, 3, 4, 6, 12):
        u = BL.bound_groupwise(row, e_x, G)
        assert isinstance(u, Fraction)
        assert u >= j


def test_certified_modulus_bounds_rational_and_ordered():
    rng = np.random.default_rng(2)
    c = np.array(_rayleigh(rng, 32), dtype=np.complex128)
    err = np.full(32, 1e-9)
    tc = BL.bound_triangle_certified(c, err)
    cc = BL.bound_component_certified(c, err)
    for t, k, z in zip(tc, cc, c):
        assert isinstance(t, Fraction) and isinstance(k, Fraction)
        assert t <= k                              # exact rational
        # certified triangle >= |c_float| (exact dyadic modulus lower side)
        re, im = Fraction(float(z.real)), Fraction(float(z.imag))
        assert t * t >= re * re + im * im