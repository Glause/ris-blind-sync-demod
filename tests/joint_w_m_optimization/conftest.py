"""Shared fixtures for the Stage 1 joint W-m correctness suite.

The research package lives at the repository root (``research/``) rather than
under ``src/``, and the root ``tests/conftest.py`` only puts ``src`` on
``sys.path``.  The repository root is therefore inserted explicitly so this
suite also passes when pytest is started in a way that does not add the current
working directory (for example a bare ``pytest`` console entry point).

Reproducibility
---------------
Every random draw in the suite is driven by a seed taken from :data:`SEEDS`,
which is reported verbatim in ``STAGE1_REPORT.md``.  No seed is ever selected
after looking at a result.

Block configurations
--------------------
:data:`BLOCK_CONFIGS` spans ``B = 1..8`` with equal lengths, unequal lengths,
length-one blocks and a short final block.  The task brief forbids fixing the
segment count at 16 or the samples-per-segment at 20, so no configuration here
uses those numbers, and ``test_segmentation.py`` asserts that no algorithm
module contains them as literals.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from research.joint_w_m_optimization.model import (  # noqa: E402
    GainModel,
    lfm_reference,
    random_qpsk_symbols,
    simulate_record,
)
from research.joint_w_m_optimization.segmentation import Segmentation  # noqa: E402

#: All seeds used by this suite, listed so any failure can be reproduced exactly.
SEEDS: tuple[int, ...] = tuple(20251114 + i for i in range(24))

#: Block lengths covering B = 1..8, equal / unequal / length-1 / short-last.
BLOCK_CONFIGS: tuple[tuple[int, ...], ...] = (
    (7,),                       # B = 1: a single block, no transitions at all
    (4, 5),                     # B = 2, unequal
    (3, 3, 3),                  # B = 3, equal
    (5, 2, 6, 3),               # B = 4, unequal
    (2, 2, 2, 2, 2),            # B = 5, equal
    (6, 1, 4, 2, 5, 3),         # B = 6, unequal, contains a length-1 block
    (3, 3, 3, 3, 3, 3, 3),      # B = 7, equal
    (4, 2, 5, 1, 3, 6, 2, 4),   # B = 8, unequal, length-1 and short final block
)

GAIN_MODELS: tuple[GainModel, ...] = (GainModel.COMPLEX, GainModel.POSITIVE_REAL)

#: Frozen production pulse parameters, used only to build an LFM reference of a
#: requested length; the research model itself treats M/N/fs as free.
PULSE_DURATION_S = 8e-6
BANDWIDTH_HZ = 10e6


def make_pulse(m_len: int) -> np.ndarray:
    """Unit-magnitude LFM reference of length ``M`` (so ``E_x = M``)."""
    return lfm_reference(int(m_len), PULSE_DURATION_S, BANDWIDTH_HZ)


def make_record(seg: Segmentation, *, n_extra: int = 9,
                gain_model: GainModel = GainModel.COMPLEX, snr_db: float = 6.0,
                seed: int = 0, sigma: float = 1.0,
                k_true: int | None = None,
                b_true: np.ndarray | None = None):
    """Simulate a full record with ``N = M + n_extra`` (hence ``L = n_extra + 1``)."""
    return simulate_record(
        seg=seg,
        n_len=seg.M + int(n_extra),
        x=make_pulse(seg.M),
        gain_model=gain_model,
        snr_db=snr_db,
        seed=int(seed),
        sigma=sigma,
        k_true=k_true,
        b_true=b_true,
    )


def random_correlations(rng: np.random.Generator, n_blocks: int) -> np.ndarray:
    """A generic complex correlation vector ``c`` (continuous, no ties)."""
    return rng.normal(size=n_blocks) + 1j * rng.normal(size=n_blocks)


@pytest.fixture(params=BLOCK_CONFIGS,
                ids=lambda c: f"B{len(c)}_M{sum(c)}_{'eq' if len(set(c)) == 1 else 'uneq'}")
def seg(request) -> Segmentation:
    """A general piecewise-constant segmentation (never a hard-coded 16 x 20)."""
    return Segmentation.from_lengths(request.param)


@pytest.fixture(params=GAIN_MODELS, ids=lambda g: g.value)
def gain_model(request) -> GainModel:
    """Both gain models are always exercised, and always reported separately."""
    return request.param


@pytest.fixture(params=SEEDS[:8], ids=lambda s: f"seed{s}")
def seed(request) -> int:
    return int(request.param)


@pytest.fixture
def qpsk_symbols():
    """Draw an i.i.d. uniform QPSK block vector -- the alpha = 0 main model."""
    def _draw(rng: np.random.Generator, n_blocks: int) -> np.ndarray:
        return random_qpsk_symbols(rng, int(n_blocks))
    return _draw


# The helpers above are also exposed as fixtures so that test modules never need
# to ``import conftest`` (which is not a supported import target).
@pytest.fixture
def pulse_factory():
    """``pulse_factory(M) -> x`` unit-magnitude LFM reference of length ``M``."""
    return make_pulse


@pytest.fixture
def record_factory():
    """``record_factory(seg, **kw) -> SimulationRecord`` (see :func:`make_record`)."""
    return make_record


@pytest.fixture
def correlations():
    """``correlations(rng, B) -> c`` a generic tie-free complex correlation vector."""
    return random_correlations


@pytest.fixture
def all_seeds() -> tuple[int, ...]:
    """The complete seed list, so tests can iterate it explicitly."""
    return SEEDS
