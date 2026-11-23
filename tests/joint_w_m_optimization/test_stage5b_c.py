"""Stage 5B-C tests: production accelerated sweep equivalence, selector default, version
recording, profiling counters, and reference-implementation independence.

Small-scale only; no formal experiment, no M=320 profiling in the test suite.
"""
from __future__ import annotations

from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest

from research.joint_w_m_optimization.model import QPSK_ALPHABET, GainModel
from research.joint_w_m_optimization.segmentation import Segmentation
from research.joint_w_m_optimization.stage3b_r1_2.exact_phase_sweep import (
    exact_complex_window_optimum_sweep,
)
from research.joint_w_m_optimization.stage3b_r1_2.exact_phase_sweep_accel import (
    exact_complex_window_optimum_sweep_accel,
)
from research.joint_w_m_optimization.stage3b_r1_2.exact_rational import (
    exact_complex_window_optimum,
)
from research.joint_w_m_optimization.stage3b_r1_3.certified_bnb import certified_bnb_r1_3
from research.joint_w_m_optimization.stage5b_c.equivalence import phase3_bnb_equivalence


def _rows(rng, M):
    rows = []
    for _ in range(4):
        re = rng.integers(-64, 65, M) / 64
        im = rng.integers(-64, 65, M) / 64
        rows.append([complex(a, b) for a, b in zip(re, im)])
    rows.append([complex(0, 0)] * M)
    rows.append([complex(1, 1)] * M)
    rows.append([complex(1, -1)] * M)
    rows.append([complex(1, 2)] * M)
    rows.append([complex(3, 4)] + [complex(0, 0)] * (M - 1))
    rows.append([complex(2.0 ** -40, 2.0 ** -40)] * M)
    return rows


@pytest.mark.parametrize("M", [1, 2, 3, 4, 5, 6, 7, 8])
def test_production_accel_equals_reference(M):
    rng = np.random.default_rng(500 + M)
    for row in _rows(rng, M):
        e_x = Fraction(sum(abs(complex(p)) ** 2 for p in row)) or Fraction(1)
        rj, rs, rt, _ = exact_complex_window_optimum_sweep(row, e_x)
        aj, as_, at, _ = exact_complex_window_optimum_sweep_accel(row, e_x)
        assert aj == rj
        assert at == rt
        assert np.array_equal(as_, rs)


@pytest.mark.parametrize("M", [1, 2, 3, 4, 5])
def test_production_accel_equals_enumeration(M):
    rng = np.random.default_rng(600 + M)
    for row in _rows(rng, M)[:4]:
        e_x = Fraction(sum(abs(complex(p)) ** 2 for p in row)) or Fraction(1)
        oj = exact_complex_window_optimum(row, e_x).j_star
        aj, _, _, _ = exact_complex_window_optimum_sweep_accel(row, e_x)
        assert aj == oj


def test_keep_candidates_full_and_subset():
    rng = np.random.default_rng(9)
    row = [complex(z) for z in (rng.normal(size=6) + 1j * rng.normal(size=6))]
    e_x = Fraction(1)
    _, _, _, rc = exact_complex_window_optimum_sweep(row, e_x, keep_candidates=True)
    _, _, _, full = exact_complex_window_optimum_sweep_accel(
        row, e_x, keep_candidates=True, inner_prune=False)
    assert sorted((c.t, c.value_sq) for c in rc) == sorted((c.t, c.value_sq) for c in full)
    _, _, _, pruned = exact_complex_window_optimum_sweep_accel(
        row, e_x, keep_candidates=True, inner_prune=True)
    from collections import Counter
    refc = Counter((c.t, c.value_sq) for c in rc)
    prc = Counter((c.t, c.value_sq) for c in pruned)
    assert all(prc[k] <= refc[k] for k in prc)


def test_counters_linear_and_present():
    rng = np.random.default_rng(3)
    for B in (16, 64):
        row = [complex(z) for z in (rng.normal(size=B) + 1j * rng.normal(size=B))]
        st = {}
        exact_complex_window_optimum_sweep_accel(row, Fraction(1), stats=st)
        assert st["n_block_visits"] <= B
        assert st["n_events"] <= B
        for k in ("n_events", "n_intervals", "n_block_visits", "n_intervals_skipped",
                  "n_candidates_evaluated", "n_fraction_comparisons"):
            assert k in st


def test_default_selector_is_reference():
    rng = np.random.default_rng(1)
    M, N = 16, 48
    y = (rng.normal(size=N) + 1j * rng.normal(size=N)) / np.sqrt(2)
    x = np.exp(1j * np.pi * (np.arange(M) ** 2) / M)
    seg = Segmentation.from_lengths([1] * M)
    r = certified_bnb_r1_3(y, x, seg, GainModel.COMPLEX,
                           allow_exact_enumeration=False, max_exact_B=0)
    assert r.sweep_impl == "reference"
    assert r.sweep_counters == {}
    assert all(w.inner_method == "exact_rational_phase_sweep" for w in r.solved_windows)


def test_accelerated_selector_records_version_and_matches():
    rng = np.random.default_rng(2)
    M, N = 16, 48
    y = (rng.normal(size=N) + 1j * rng.normal(size=N)) / np.sqrt(2)
    x = np.exp(1j * np.pi * (np.arange(M) ** 2) / M)
    seg = Segmentation.from_lengths([1] * M)
    kw = dict(allow_exact_enumeration=False, max_exact_B=0)
    ref = certified_bnb_r1_3(y, x, seg, GainModel.COMPLEX, sweep_impl="reference", **kw)
    acc = certified_bnb_r1_3(y, x, seg, GainModel.COMPLEX, sweep_impl="accelerated", **kw)
    assert acc.sweep_impl == "accelerated"
    assert acc.sweep_counters.get("n_blocks", 0) > 0
    assert acc.explained_exact == ref.explained_exact
    assert acc.k == ref.k
    assert acc.status == ref.status
    assert np.array_equal(acc.symbols, ref.symbols)


def test_bnb_full_path_equivalence():
    rng = np.random.default_rng(7)
    for M in (8, 16):
        N = 3 * M
        y = (rng.normal(size=N) + 1j * rng.normal(size=N)) / np.sqrt(2)
        x = np.exp(1j * np.pi * (np.arange(M) ** 2) / M)
        r = phase3_bnb_equivalence(y, x, M)
        assert r["equal"], r["diffs"]


def test_reference_does_not_import_accelerated():
    src = (Path(__file__).resolve().parents[2] / "research" / "joint_w_m_optimization"
           / "stage3b_r1_2" / "exact_phase_sweep.py").read_text(encoding="utf-8")
    assert "exact_phase_sweep_accel" not in src
    assert "sweep_accel" not in src